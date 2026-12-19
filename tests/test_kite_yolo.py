"""Tests of scripts/kite_yolo.py (KITE: committee Knowledge Into a Tiny dEtector).

The loss parts against hand values and against Ultralytics' own code (box decoding, GIoU, the score-weighted feature
loss); the committee wrapper on small random YOLO26n / YOLO11n models (loss vector, gradients, EMA stripping, saving
and loading, grid checks); the session-limit stop; the launcher's handling of the worker's result. A full training,
stop and resume on CPU is run by the notebook simulation (kaggle/make_notebook_kite.py)."""
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ultralytics")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import kite_yolo as ky  # noqa: E402
import yolo_compare as yc  # noqa: E402


# ----------------------------------------------------------------------------------------------- the losses
def test_kd_cfg_fills_and_checks():
    c = ky.kd_cfg({"teachers": [Path("a.pt")], "cls": 2})
    assert c["teachers"] == ["a.pt"] and c["cls"] == 2.0 and c["box"] == ky.KD_DEFAULTS["box"]
    with pytest.raises(ValueError):
        ky.kd_cfg({"mode": "other"})
    with pytest.raises(ValueError):
        ky.kd_cfg({"alpha": -1})


def test_committee_targets_mean_probability_and_confidence_weighted_box():
    # 1 image, 2 classes, 2 anchors; teacher A sure at anchor 0, teacher B unsure
    pa = torch.tensor([[[0.8, 0.0], [0.1, 0.0]]])
    pb = torch.tensor([[[0.2, 0.0], [0.1, 0.0]]])
    ba = torch.tensor([[[0.0, 0, 10, 10], [0, 0, 1, 1]]])
    bb = torch.tensor([[[10.0, 10, 20, 20], [0, 0, 1, 1]]])
    p, box = ky.committee_targets([ba, bb], [pa, pb])
    assert torch.allclose(p, (pa + pb) / 2)
    # weights 0.8 and 0.2 at anchor 0
    assert torch.allclose(box[0, 0], torch.tensor([2.0, 2.0, 12.0, 12.0]))
    # no teacher sees anything at anchor 1: no division by zero
    assert torch.isfinite(box).all()


def test_anchor_weights_mark_small_seen_boxes():
    box = torch.tensor([[[0.0, 0, 5, 5], [0, 0, 50, 50], [0, 0, 5, 5]]])   # 25 px2, 2500 px2, 25 px2
    pmax = torch.tensor([[0.5, 0.5, 0.01]])
    w = ky.anchor_weights(box, pmax, img_area=100 * 100, alpha=2.0, small_frac=0.01, small_conf=0.05)
    assert w.tolist() == [[3.0, 1.0, 1.0]]   # small and seen; large; small but unseen
    assert ky.anchor_weights(box, pmax, 100 * 100, alpha=0.0).eq(1).all()


def test_bernoulli_kl_is_zero_at_the_target_and_has_the_bce_gradient():
    p = torch.tensor([[0.1, 0.5, 0.9, 0.0]])
    s = torch.logit(p.clamp(1e-6, 1 - 1e-6)).requires_grad_(True)
    assert ky.bernoulli_kl(s, p).max() < 1e-4
    s2 = torch.tensor([[0.0, 1.0, -1.0, 2.0]], requires_grad=True)
    ky.bernoulli_kl(s2, p).sum().backward()
    assert torch.allclose(s2.grad, torch.sigmoid(s2.detach()) - p, atol=1e-5)
    assert (ky.bernoulli_kl(s2.detach(), p) >= 0).all()


def test_score_kd_normalised_by_committee_confidence():
    logits = torch.zeros(1, 2, 3)
    p = torch.tensor([[[0.5, 0.5, 0.0], [0.5, 0.5, 0.0]]])
    w = torch.ones(1, 3)
    pmax = p.max(1).values
    v = ky.score_kd(logits, p, w, pmax)
    kl0 = float(ky.bernoulli_kl(torch.zeros(1), torch.zeros(1)))   # p = 0 against sigmoid(0) = 0.5
    assert abs(float(v) - (2 * kl0) / 1.0) < 1e-4   # only the third anchor differs; sum(w * pmax) = 1
    # weights count in both the sum and the normaliser
    w2 = torch.tensor([[1.0, 1.0, 3.0]])
    assert float(ky.score_kd(logits, p, w2, pmax)) == pytest.approx(3 * 2 * kl0, rel=1e-4)


def test_giou_matches_ultralytics():
    from ultralytics.utils.metrics import bbox_iou
    torch.manual_seed(0)
    a = torch.rand(50, 4) * 50
    a[:, 2:] += a[:, :2]
    b = torch.rand(50, 4) * 50
    b[:, 2:] += b[:, :2]
    ref = bbox_iou(a, b, xywh=False, GIoU=True).squeeze(-1)
    assert torch.allclose(ky.giou(a, b), ref, atol=1e-5)


def test_box_kd_uses_confident_anchors_only():
    t = torch.tensor([[[0.0, 0, 10, 10], [0, 0, 10, 10]]])
    s = torch.tensor([[[0.0, 0, 10, 10], [50, 50, 60, 60]]], requires_grad=True)
    w = torch.ones(1, 2)
    v = ky.box_kd(s, t, torch.tensor([[0.9, 0.1]]), w, conf=0.3)
    assert float(v.detach()) == pytest.approx(0.0, abs=1e-6)   # the far box is at an unconfident anchor
    v = ky.box_kd(s, t, torch.tensor([[0.9, 0.9]]), w, conf=0.3)
    assert float(v.detach()) > 0.5
    v.backward()
    assert s.grad[0, 1].abs().sum() > 0
    z = ky.box_kd(s, t, torch.tensor([[0.1, 0.1]]), w, conf=0.3)
    assert float(z.detach()) == 0.0 and z.requires_grad


def test_feat_kd_matches_ultralytics_loss_sl2():
    from ultralytics.nn.distill_model import DistillationModel
    torch.manual_seed(0)
    s, t = torch.randn(2, 8, 4, 5), torch.randn(2, 8, 4, 5)
    w = torch.rand(2, 1, 20)
    ref = DistillationModel.loss_sl2(None, s, t, 0, (w,))
    assert torch.allclose(ky.feat_kd([s], [t], [w]), ref, atol=1e-6)


# ----------------------------------------------------------------------------------------------- the models
def _model(yaml, seed=0):
    from ultralytics.cfg import get_cfg
    from ultralytics.nn.tasks import DetectionModel
    torch.manual_seed(seed)
    m = DetectionModel(yaml, nc=2, verbose=False)
    m.args = get_cfg(overrides={"imgsz": 64})
    m.names = {0: "crack", 1: "pothole"}
    return m


def _save(m, path):
    from ultralytics.cfg import get_cfg
    m.args = dict(get_cfg())
    torch.save({"model": m, "train_args": {}, "epoch": -1}, path)
    return str(path)


@pytest.fixture(scope="module")
def teachers(tmp_path_factory):
    d = tmp_path_factory.mktemp("teachers")
    return [_save(_model("yolo26n.yaml", 1), d / "t26.pt"), _save(_model("yolo11n.yaml", 2), d / "t11.pt")]


@pytest.mark.parametrize("yaml", ["yolo26n.yaml", "yolo11n.yaml"])
def test_decode_matches_the_head_at_inference(yaml):
    from ultralytics.utils.ops import xywh2xyxy
    m = _model(yaml).eval()
    with torch.no_grad():
        y, raw = m(torch.rand(2, 3, 96, 64))
    d = ky._o2m(raw)
    mine = ky.decode_xyxy(m.model[-1], d)
    ref = xywh2xyxy(y[:, :4].transpose(1, 2))
    assert mine.shape == ref.shape and torch.allclose(mine, ref, atol=1e-3)


def _batch(n=2, size=64):
    torch.manual_seed(3)
    return {"img": torch.rand(n, 3, size, size), "cls": torch.tensor([[0.0], [1.0], [0.0]]),
            "bboxes": torch.tensor([[0.5, 0.5, 0.2, 0.2], [0.3, 0.3, 0.1, 0.1], [0.6, 0.6, 0.5, 0.4]]),
            "batch_idx": torch.tensor([0.0, 0.0, 1.0])}


@pytest.fixture()
def kite(teachers):
    ky.set_config({"teachers": teachers, "box_conf": 0.0})   # random teachers are never confident
    m = ky.CommitteeDistillationModel(teacher_model=None, student_model=_model("yolo26n.yaml"))
    yield m
    ky._CONFIG = None


def test_committee_model_loss_vector_items_and_gradients(kite):
    kite.train()
    assert not kite.teacher_model.training and not any(p.requires_grad for p in kite.teacher_model.parameters())
    loss, items = kite.loss(_batch())
    assert loss.shape == (4,)                       # box, cls, l1/dfl of the student + the distillation term
    assert set(ky.KD_KEYS) <= set(items) and all(float(items[k]) > 0 for k in ky.KD_KEYS)
    loss.sum().backward()
    assert all(p.grad is not None for p in kite.projector.parameters())
    assert kite.student_model.model[-1].cv3[0][-1].weight.grad.abs().sum() > 0
    assert len(kite.projector) == 2 and len(kite.projector[0]) == 3   # one projector per teacher and level


def test_ema_strips_the_teachers_and_checkpoints_load_as_plain_yolo(kite, tmp_path):
    from ultralytics.nn.tasks import load_checkpoint
    from ultralytics.utils.torch_utils import ModelEMA
    ema = ModelEMA(kite)
    assert ema.ema.teacher_model is None
    ema.ema.eval()
    with torch.no_grad():
        loss, items = ema.ema.loss(_batch())                     # validation during training: no teachers
    assert loss.shape == (4,) and all(float(items[k]) == 0 for k in ky.KD_KEYS)
    p = tmp_path / "last.pt"
    torch.save({"ema": ema.ema, "model": None, "epoch": 3, "train_args": {}}, p)
    student, ck = load_checkpoint(p)
    assert type(student).__name__ == "DetectionModel" and isinstance(ck["ema"], ky.CommitteeDistillationModel)
    assert sum(q.numel() for q in student.parameters()) == sum(q.numel() for q in kite.student_model.parameters())


def test_resume_rebuilds_the_committee_and_restores_the_projectors(kite, teachers):
    # what Ultralytics' setup_model does on resume once install() is in place
    import ultralytics.engine.trainer as tr
    ky.install()
    try:
        assert tr.DistillationModel is ky.CommitteeDistillationModel
        with torch.no_grad():
            for q in kite.projector.parameters():
                q.add_(1.0)
        again = tr.DistillationModel(student_model=kite.student_model, teacher_model=None)
        again.projector.load_state_dict(kite.projector.state_dict())
        assert len(again.teacher_model.members) == 2
        assert all(torch.equal(a, b) for a, b in zip(again.projector.parameters(), kite.projector.parameters()))
    finally:
        ky.uninstall()
    assert tr.DistillationModel is not ky.CommitteeDistillationModel


def test_teacher_with_another_grid_is_refused(tmp_path):
    p2 = _save(_model("yolo26n-p2.yaml"), tmp_path / "p2.pt")
    ky.set_config({"teachers": [p2]})
    try:
        with pytest.raises(ValueError, match="strides"):
            ky.CommitteeDistillationModel(student_model=_model("yolo26n.yaml"))
    finally:
        ky._CONFIG = None


# ----------------------------------------------------------------------------------------------- the trainer
def test_session_stop_flag_and_final_eval_skip():
    T = ky.configure_trainer(deadline=time.time() + 60, margin=1.5)
    Fake = type("Fake", (), {"deadline": T.deadline, "margin": T.margin})

    def fake(**kw):
        o = Fake()
        o.__dict__.update(kw)
        return o

    tr = fake(stop=False, session_stop=False, epoch=4, epoch_time=50.0)
    T._check_time(tr)
    assert tr.stop and tr.session_stop                 # now + 1.5 * 50 s is after the deadline
    tr2 = fake(stop=False, session_stop=False, epoch=4, epoch_time=10.0)
    T._check_time(tr2)
    assert not tr2.stop                                 # 15 s fit
    tr3 = fake(stop=True, session_stop=False, epoch=99, epoch_time=50.0)
    T._check_time(tr3)
    assert not tr3.session_stop                         # the run was ending anyway (last epoch / early stop)
    assert ky.KiteTrainer.final_eval(fake(session_stop=True, world_size=1)) is None   # no final validation
    ky.configure_trainer(None)


# ----------------------------------------------------------------------------------------------- the launcher
class _Sync:
    repo, repo_type, every = "me/kite", "model", 30.0

    def __init__(self, work):
        self.stage_root = Path(work) / "_hub_stage"
        self.pushed = []

    def wait(self):
        pass

    def files(self, refresh=False):
        return set()

    def push(self, run_dir, run, files, message, block=False):
        self.pushed.append(message)
        return True


WORKER = """
import json, sys
from pathlib import Path
assert sys.argv[1] == "--launch"
job = json.loads(Path(sys.argv[2]).read_text())
d = Path(job["cfg"]["runs"]) / job["run"]
mode = job["kd"]["mode_for_test"]
print("training", job["run"], "on", job["gpus"], "GPU(s), device", job["cfg"]["device"])
if mode == "fail":
    sys.exit(1)
(d / "weights").mkdir(parents=True, exist_ok=True)
(d / "weights" / "best.pt").write_bytes(b"x")
(d / "results.csv").write_text("epoch,metrics/mAP50(B),metrics/mAP50-95(B),time\\n1,0.4,0.2,60\\n2,0.5,0.25,120\\n")
(d / "worker_status.json").write_text(json.dumps({"state": mode, "epoch": 2}))
"""


@pytest.mark.parametrize("mode", ["finished", "session_limit", "fail"])
def test_launch_follows_the_worker(tmp_path, mode):
    w = tmp_path / "worker.py"
    w.write_text(WORKER)
    sync = _Sync(tmp_path)
    cfg = {"runs": tmp_path / "runs", "epochs": 2, "imgsz": 64, "batch": 4, "seed": 0, "device": 0}
    logs = []
    kw = dict(gpus=2, kd={"mode_for_test": mode}, worker=w, log=logs.append)
    if mode == "finished":
        info = ky.launch("k", "yolo26n.pt", cfg, sync, **kw)
        assert info["best_epoch"] == 2 and (tmp_path / "runs" / "k" / "train_done.json").exists()
        assert any("device 0,1" in line for line in logs)        # two GPUs: both devices
        assert ky.launch("k", "yolo26n.pt", cfg, sync, **kw) == info   # done: nothing runs again
    elif mode == "session_limit":
        with pytest.raises(yc.SessionLimit):
            ky.launch("k", "yolo26n.pt", cfg, sync, **kw)
    else:
        with pytest.raises(RuntimeError, match="exit code 1"):
            ky.launch("k", "yolo26n.pt", cfg, sync, **kw)
    job = json.loads((tmp_path / "runs" / "k" / "kite_job.json").read_text())
    assert "HF_TOKEN" not in json.dumps(job)


def test_launch_refuses_to_start_near_the_deadline(tmp_path):
    cfg = {"runs": tmp_path / "runs", "epochs": 2, "min_minutes": 20}
    with pytest.raises(yc.SessionLimit):
        ky.launch("k", "yolo26n.pt", cfg, _Sync(tmp_path), deadline=time.time() + 60)


def test_save_partial_drops_a_cut_off_checkpoint(tmp_path):
    d = tmp_path / "run" / "weights"
    d.mkdir(parents=True)
    (d / "last.pt").write_bytes(b"not a zip")
    sync = _Sync(tmp_path)
    assert not ky.save_partial("run", tmp_path / "run", sync) and not (d / "last.pt").exists()
    torch.save({"epoch": 1}, d / "last.pt")
    assert ky.save_partial("run", tmp_path / "run", sync) and sync.pushed

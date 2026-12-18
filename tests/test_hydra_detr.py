"""Tests of scripts/hydra_detr.py (HYDRA: hybrid CNN + transformer committee with reliability alignment).

RF-DETR itself is not trained here (that is checked by the CPU run of the notebook); a fake model stands in for its
predict(), and a fake Lightning trainer for the callback."""
import csv
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hydra_detr as hd  # noqa: E402
import pgz_yolo as pgz  # noqa: E402
import yolo_compare as yc  # noqa: E402
from test_yolo_compare import FakeApi  # noqa: E402


# ----------------------------------------------------------------------------------------------- metrics.csv
def _metrics(path, rows):
    cols = ["epoch", "step", "train/loss", "val/ema_mAP_50", "val/ema_mAP_50_95", "val/ema_mAR"]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for e, ap50, ap in rows:
            w.writerow([e, 10 * (e + 1), "", ap50, ap, 0.5])      # the validation row
            w.writerow([e, 10 * (e + 1), 1.0 / (e + 1), "", "", ""])   # the training row


def test_read_metrics_and_best_epoch(tmp_path):
    p = tmp_path / "metrics.csv"
    _metrics(p, [(0, 0.10, 0.03), (1, 0.30, 0.12), (2, 0.35, 0.12), (3, 0.33, 0.11)])
    rows = hd.read_metrics(p)
    assert [r["epoch"] for r in rows] == [1, 2, 3, 4]
    assert rows[1]["AP50"] == pytest.approx(0.30)
    b = hd.best_epoch(rows)
    assert b["epoch"] == 2            # mAP50-95 decides, the first epoch wins a tie
    assert hd.read_metrics(tmp_path / "none.csv") == [] and hd.best_epoch([]) is None


# ----------------------------------------------------------------------------------------------- matching and alignment
def _raw(rows_g, stems, rows_f=None, n_win=0):
    g = np.asarray(rows_g, np.float32).reshape(-1, 7)
    f = np.asarray(rows_f if rows_f is not None else rows_g, np.float32).reshape(-1, 7)
    return {"stems": stems, "W": [100] * len(stems), "H": [100] * len(stems), "windows": pgz.grid_windows(0.5)[:n_win],
            "g": g, "f": f, "w": np.zeros((0, 8), np.float32), "meta": {}}


def test_tp_flags_greedy_by_class():
    items = [{"stem": "a", "W": 100, "H": 100, "boxes": [(0, 10, 10, 30, 30), (1, 50, 50, 90, 90)]},
             {"stem": "b", "W": 100, "H": 100, "boxes": []}]
    raw = _raw([[0, 0, 0.9, 10, 10, 30, 30],     # true
                [0, 0, 0.8, 11, 11, 31, 31],     # duplicate of the same label: false
                [0, 1, 0.7, 10, 10, 30, 30],     # right place, wrong class: false
                [0, 1, 0.6, 52, 52, 90, 90],     # true
                [1, 0, 0.5, 10, 10, 30, 30]],    # an image without labels: false
               ["a", "b"])
    c, s, t = hd.tp_flags(raw, items)
    got = {(int(ci), round(float(si), 2)): bool(ti) for ci, si, ti in zip(c, s, t)}
    assert got == {(0, 0.9): True, (0, 0.8): False, (1, 0.7): False, (1, 0.6): True, (0, 0.5): False}
    with pytest.raises(ValueError):
        hd.tp_flags(raw, items[::-1])


def test_fit_calibration_recovers_platt_and_keeps_order():
    rng = np.random.default_rng(0)
    n = 4000
    s = rng.uniform(0.01, 0.99, n)
    p = 1 / (1 + np.exp(-(2.0 * np.log(s / (1 - s)) - 1.0)))
    y = rng.random(n) < p
    # one label box per true detection, far from the false ones
    rows, items = [], []
    for i in range(n):
        stem = f"im{i:05d}"
        rows.append([i, 0, s[i], 10, 10, 30, 30])
        items.append({"stem": stem, "W": 100, "H": 100, "boxes": [(0, 10, 10, 30, 30)] if y[i] else []})
    raw = _raw(rows, [it["stem"] for it in items])
    cal = hd.fit_calibration(raw, items, min_true=20)
    a, b = cal["params"]["0"]
    assert a == pytest.approx(2.0, abs=0.25) and b == pytest.approx(-1.0, abs=0.25)
    q = hd.apply_calibration(s, np.zeros(n), cal)
    assert np.all(np.diff(q[np.argsort(s)]) >= 0)            # monotone: the member's own ranking is kept
    c, sc, tt = hd.tp_flags(raw, items)
    assert hd.ece(c, hd.apply_calibration(sc, c, cal), tt) < hd.ece(c, sc, tt)
    # a class with too few true boxes keeps its scores
    assert hd.fit_calibration(raw, items, min_true=10 ** 6)["params"] == {}
    assert np.allclose(hd.apply_calibration(s, np.zeros(n), None), s)


def test_calibrate_raw_changes_scores_only():
    raw = _raw([[0, 0, 0.2, 1, 1, 5, 5], [0, 1, 0.4, 1, 1, 9, 9]], ["a"], n_win=9)
    raw["w"] = np.array([[0, 3, 0, 0.3, 1, 1, 5, 5]], np.float32)
    pgz.per_image(raw)                                      # a cached grouping must not survive
    cal = {"params": {"0": [1.0, 2.0]}}
    out = hd.calibrate_raw(raw, cal)
    assert "_per" not in out and out["meta"]["calibrated"]
    up = lambda v: 1 / (1 + np.exp(-(np.log(v / (1 - v)) + 2)))
    assert out["g"][0, 2] == pytest.approx(up(0.2), rel=1e-5) and out["g"][1, 2] == pytest.approx(0.4)
    assert out["w"][0, 3] == pytest.approx(up(0.3), rel=1e-5)
    assert np.array_equal(out["g"][:, [0, 1, 3, 4, 5, 6]], raw["g"][:, [0, 1, 3, 4, 5, 6]])
    assert raw["g"][0, 2] == pytest.approx(0.2)              # the input is not changed


# ----------------------------------------------------------------------------------------------- predictions
class FakeDet:
    def __init__(self, xyxy, conf, cls):
        self.xyxy, self.confidence, self.class_id = np.asarray(xyxy, float), np.asarray(conf, float), np.asarray(cls)


class FakeRF:
    """RF-DETR's predict(): RGB arrays in, one Detections per image (a single one for a single image)."""

    def __init__(self):
        self.seen = []

    def predict(self, images, threshold=0.5):
        single = not isinstance(images, list)
        out = []
        for im in ([images] if single else images):
            self.seen.append(im[0, 0].tolist())
            H, W = im.shape[:2]
            d = FakeDet([[0, 0, W / 2, H / 2], [W / 2, H / 2, W, H], [1, 1, 3, 3]], [0.2, 0.9, 0.0005], [1, 0, 0])
            k = d.confidence >= threshold
            out.append(FakeDet(d.xyxy[k], d.confidence[k], d.class_id[k]))
        return out[0] if single else out


def test_adapter_converts_colours_and_sorts():
    m = FakeRF()
    im = np.zeros((40, 60, 3), np.uint8)
    im[0, 0] = (255, 0, 0)                                  # blue in BGR
    res = hd.RFAdapter(m).predict([im], conf=0.001, max_det=1)
    assert m.seen[0] == [0, 0, 255]                          # RF-DETR got RGB
    b = res[0].boxes
    assert len(b) == 1 and b.conf[0] == pytest.approx(0.9) and b.cls[0] == 0
    assert np.allclose(b.xyxy[0], [30, 20, 60, 40])
    assert hd.RFAdapter(m).predict([]) == []


def test_rf_predict_raw_matches_the_cached_format(tmp_path):
    cv2 = pytest.importorskip("cv2")
    items = []
    for i in range(3):
        f = tmp_path / f"im{i}.jpg"
        cv2.imwrite(str(f), np.full((40, 60, 3), 90, np.uint8))
        items.append({"file": str(f), "stem": f"im{i}", "W": 60, "H": 40, "boxes": []})
    win = pgz.grid_windows(0.5)
    raw = hd.rf_predict_raw(FakeRF(), items, 64, win, zoom=False, batch=2, log=lambda *a: None)
    assert raw["g"].shape == (6, 7) and raw["f"].shape == (6, 7) and raw["w"].shape == (0, 8)
    assert len(raw["windows"]) == len(win) and raw["meta"]["detector"] == "rf-detr"
    # the mirror view is mapped back: the fake's strong box sits at the bottom right of the MIRRORED image,
    # which is the bottom left of the image
    f0 = raw["f"][(raw["f"][:, 0] == 0) & (raw["f"][:, 2] > 0.5)][0]
    assert np.allclose(f0[3:], [0, 20, 30, 40])
    per = pgz.per_image(raw)
    assert len(per["w"][0]) == len(win) and all(len(x) == 0 for x in per["w"][0])
    p = tmp_path / "raw.npz"
    pgz.save_raw(raw, p)
    back = pgz.load_raw(p)
    assert back["stems"] == raw["stems"] and np.allclose(back["g"], raw["g"])
    z = hd.rf_predict_raw(FakeRF(), items[:1], 64, win, zoom=True, batch=2, log=lambda *a: None)
    assert len(z["w"]) > 0


# ----------------------------------------------------------------------------------------------- datasets
def _dataset(root, n_train=3, n_val=4):
    for s, n in (("train", n_train), ("val", n_val)):
        (root / s / "images").mkdir(parents=True)
        (root / s / "labels").mkdir(parents=True)
        for i in range(n):
            (root / s / "images" / f"{s}{i}.jpg").write_bytes(b"x")
            (root / s / "labels" / f"{s}{i}.txt").write_text(f"{i % 2} 0.5 0.5 0.2 0.2\n")
    (root / "data.yaml").write_text("train: train/images\nval: val/images\nnc: 2\nnames:\n  0: crack\n  1: pothole\n")
    return root / "data.yaml"


def test_trainval_dir(tmp_path):
    y = _dataset(tmp_path / "d")
    out = hd.rf_trainval_dir(y, tmp_path / "tv", n_val=2)
    tr = sorted(p.name for p in (out / "train" / "images").iterdir())
    assert len(tr) == 7 and "val3.jpg" in tr and len(list((out / "train" / "labels").iterdir())) == 7
    assert sorted(p.name for p in (out / "val" / "images").iterdir()) == ["val0.jpg", "val1.jpg"]
    assert (out / "val" / "labels" / "val1.txt").read_text().startswith("1 ")
    assert "names:" in (out / "data.yaml").read_text()
    stamp = (out / "stamp.json").read_text()
    (out / "marker").write_text("kept")
    assert hd.rf_trainval_dir(y, tmp_path / "tv", n_val=2) == out and (out / "marker").exists()
    # corrected validation labels replace the label files of the validation images
    vi = [{"stem": f"val{i}", "W": 100, "H": 100, "boxes": [(1, 10, 10, 30, 50)] if i == 0 else []} for i in range(4)]
    out2 = hd.rf_trainval_dir(y, tmp_path / "tv", val_items=vi, n_val=2)
    assert (out2 / "stamp.json").read_text() != stamp and not (out2 / "marker").exists()
    assert (out2 / "train" / "labels" / "val0.txt").read_text() == "1 0.200000 0.300000 0.200000 0.400000\n"
    assert (out2 / "train" / "labels" / "val1.txt").read_text() == ""
    assert (out2 / "train" / "labels" / "train1.txt").read_text().startswith("1 ")
    with pytest.raises(ValueError):
        hd.rf_trainval_dir(y, tmp_path / "tv3", val_items=vi[:2])


def test_trainval_dir_rejects_a_name_in_both_splits(tmp_path):
    y = _dataset(tmp_path / "d")
    (tmp_path / "d" / "val" / "images" / "train0.jpg").write_bytes(b"x")
    with pytest.raises(ValueError):
        hd.rf_trainval_dir(y, tmp_path / "tv")


# ----------------------------------------------------------------------------------------------- hub and resume
def test_status_and_fetch(tmp_path):
    api = FakeApi(tmp_path / "hub")
    sync = yc.HubSync(api, "me/hydra", tmp_path / "w1", every_min=0, log=lambda *a: None)
    run, d1 = "rf_s0", tmp_path / "w1" / "runs" / "rf_s0"
    assert hd.rf_status(run, d1, sync.files()) == "new"
    d1.mkdir(parents=True)
    (d1 / "last.ckpt").write_bytes(b"ck5")
    hd._write_json(d1 / "progress.json", {"epochs_done": 5})
    (d1 / "metrics.csv").write_text("epoch\n")
    sync.push(d1, run, hd.RF_TRAIN_FILES, "epoch 5", block=True)
    assert hd.epochs_done(d1) == 5
    # a new machine: the hub copy is further along
    sync2 = yc.HubSync(api, "me/hydra", tmp_path / "w2", log=lambda *a: None)
    d2 = tmp_path / "w2" / "runs" / run
    st = hd.rf_status(run, d2, sync2.files())
    assert st == "partial"
    hd.rf_fetch(sync2, run, d2, st, log=lambda *a: None)
    assert (d2 / "last.ckpt").read_bytes() == b"ck5" and hd.epochs_done(d2) == 5
    # the local copy is further along: it is kept
    (d2 / "last.ckpt").write_bytes(b"ck7")
    hd._write_json(d2 / "progress.json", {"epochs_done": 7})
    hd.rf_fetch(yc.HubSync(api, "me/hydra", tmp_path / "w2", log=lambda *a: None), run, d2, "partial",
                log=lambda *a: None)
    assert (d2 / "last.ckpt").read_bytes() == b"ck7"
    # finished: weights and train_done on the hub
    (d1 / "weights.pth").write_bytes(b"w")
    hd._write_json(d1 / "train_done.json", {"best_epoch": 3})
    sync.push(d1, run, hd.RF_DONE_FILES, "done", block=True)
    sync3 = yc.HubSync(api, "me/hydra", tmp_path / "w3", log=lambda *a: None)
    d3 = tmp_path / "w3" / "runs" / run
    assert hd.rf_status(run, d3, sync3.files()) == "trained"
    hd.rf_fetch(sync3, run, d3, "trained")
    assert json.loads((d3 / "train_done.json").read_text())["best_epoch"] == 3 and (d3 / "weights.pth").exists()


class _Trainer:
    def __init__(self, e, rank=0, world=1, decision=None):
        self.current_epoch, self.is_global_zero, self.world_size = e, rank == 0, world
        self.sent = []
        # a broadcast hands every process the first process's value (here: the one given as decision)
        self.strategy = SimpleNamespace(broadcast=lambda obj, src=0: (self.sent.append(obj), decision if rank else obj)[1])


def test_hub_callback_saves_and_stops(tmp_path):
    pytest.importorskip("pytorch_lightning")
    api = FakeApi(tmp_path / "hub")
    sync = yc.HubSync(api, "me/hydra", tmp_path / "w", every_min=0, log=lambda *a: None)
    run, d = "rf_s0", tmp_path / "w" / "runs" / "rf_s0"
    d.mkdir(parents=True)
    (d / "last.ckpt").write_bytes(b"x")
    cb = hd.hub_callback(d, run, sync, deadline=time.time() + 3600, epochs=10, log=lambda *a: None)
    cb.on_train_epoch_start(_Trainer(0), None)
    cb.t0 -= 60                                               # the first epoch took a minute
    cb.on_train_epoch_start(_Trainer(1), None)
    sync.wait()
    assert hd.epochs_done(d) == 1 and len(json.loads((d / "epoch_times.json").read_text())) == 1
    assert "rf_s0/last.ckpt" in api.list_repo_files("me/hydra")
    # close to the deadline: a blocking push, then SessionLimit
    cb2 = hd.hub_callback(d, run, sync, deadline=time.time() + 100, epochs=10, log=lambda *a: None)
    cb2.on_train_epoch_start(_Trainer(1), None)
    cb2.t0 -= 120
    with pytest.raises(yc.SessionLimit):
        cb2.on_train_epoch_start(_Trainer(2), None)
    assert json.loads((tmp_path / "hub" / "me/hydra" / run / "progress.json").read_text())["epochs_done"] == 2
    # a new session that cannot fit one more epoch does not start it
    cb3 = hd.hub_callback(d, run, sync, deadline=time.time() + 30, epochs=10, log=lambda *a: None)
    with pytest.raises(yc.SessionLimit):
        cb3.on_train_epoch_start(_Trainer(2), None)
    # the end of training records the last epoch
    cb4 = hd.hub_callback(d, run, sync, deadline=None, epochs=10, log=lambda *a: None)
    cb4.on_train_epoch_start(_Trainer(2), None)
    cb4.on_fit_end(_Trainer(3), None)
    assert hd.epochs_done(d) == 3


def test_ddp_plan_keeps_the_images_per_step():
    p = hd.ddp_plan(batch=4, grad_accum=4, workers=4, gpus=2)
    assert (p["batch_per_gpu"], p["grad_accum"], p["workers_per_gpu"]) == (4, 2, 2)
    assert p["images_per_step"] == p["images_per_step_1gpu"] == 16
    one = hd.ddp_plan(4, 4, 4, 1)
    assert (one["grad_accum"], one["images_per_step"], one["workers_per_gpu"]) == (4, 16, 4)
    assert hd.ddp_plan(4, 1, 0, 2)["grad_accum"] == 1 and hd.ddp_plan(4, 1, 0, 2)["workers_per_gpu"] == 0


def test_hub_callback_with_two_gpus(tmp_path):
    pytest.importorskip("pytorch_lightning")
    api = FakeApi(tmp_path / "hub")
    sync = yc.HubSync(api, "me/hydra", tmp_path / "w", every_min=0, log=lambda *a: None)
    run, d = "rf_s0", tmp_path / "w" / "runs" / "rf_s0"
    d.mkdir(parents=True)
    (d / "last.ckpt").write_bytes(b"x")
    # the second GPU's process: writes and uploads nothing, but stops when the first one says so
    cb1 = hd.hub_callback(d, run, sync, deadline=time.time() + 100, epochs=10, log=lambda *a: None)
    cb1.on_train_epoch_start(_Trainer(0, rank=1, world=2, decision=None), None)
    cb1.t0 -= 120
    cb1.on_train_epoch_start(_Trainer(1, rank=1, world=2, decision=None), None)
    with pytest.raises(yc.SessionLimit):
        cb1.on_train_epoch_start(_Trainer(2, rank=1, world=2, decision="stop"), None)
    cb1.on_fit_end(_Trainer(3, rank=1, world=2), None)
    assert not (d / "progress.json").exists() and not (d / "epoch_times.json").exists()
    assert not (tmp_path / "hub").exists()
    # the first GPU's process decides, broadcasts the decision, uploads (blocking) and stops
    cb0 = hd.hub_callback(d, run, sync, deadline=time.time() + 100, epochs=10, log=lambda *a: None)
    t = _Trainer(1, rank=0, world=2)
    cb0.on_train_epoch_start(t, None)
    assert t.sent == [None]
    cb0.t0 -= 120
    t = _Trainer(2, rank=0, world=2)
    with pytest.raises(yc.SessionLimit):
        cb0.on_train_epoch_start(t, None)
    assert t.sent and "stopped after epoch 2" in t.sent[0]
    assert json.loads((tmp_path / "hub" / "me/hydra" / run / "progress.json").read_text())["epochs_done"] == 2


def test_checkpoint_check_and_save_partial(tmp_path):
    torch = pytest.importorskip("torch")
    api = FakeApi(tmp_path / "hub")
    sync = yc.HubSync(api, "me/hydra", tmp_path / "w", every_min=0, log=lambda *a: None)
    d = tmp_path / "w" / "runs" / "rf_s0"
    d.mkdir(parents=True)
    assert not hd.save_partial("rf_s0", d, sync, log=lambda *a: None)        # nothing to save
    torch.save({"epoch": 2, "w": torch.zeros(1000)}, d / "last.ckpt")
    (d / "progress.json").write_text(json.dumps({"epochs_done": 3}))
    assert hd.checkpoint_ok(d / "last.ckpt")
    assert hd.save_partial("rf_s0", d, sync, log=lambda *a: None)
    assert "rf_s0/last.ckpt" in api.list_repo_files("me/hydra")
    # cut off while being written: not uploaded, and removed so the next run takes the hub's copy
    data = (d / "last.ckpt").read_bytes()
    (d / "last.ckpt").write_bytes(data[: len(data) // 2])
    assert not hd.checkpoint_ok(d / "last.ckpt")
    assert not hd.save_partial("rf_s0", d, sync, log=lambda *a: None)
    assert not (d / "last.ckpt").exists() and hd.epochs_done(d) == 0


FAKE_WORKER = """
import json, os, sys, zipfile
from pathlib import Path
job = json.loads(Path(sys.argv[1]).read_text())
d = Path(job["cfg"]["runs"]) / job["run"]
mode = job["mode"]
print("worker", mode, "gpus", job["cfg"]["gpus"], "progress_bar", job["cfg"]["progress_bar"],
      "token in job", "HF_TOKEN" in json.dumps(job), "parent", os.environ.get("HYDRA_PARENT_PID") == str(os.getppid()))
with zipfile.ZipFile(d / "last.ckpt", "w") as z:
    z.writestr("data.pkl", "x")
(d / "progress.json").write_text(json.dumps({"epochs_done": 2}))
if mode == "finish":
    (d / "weights.pth").write_bytes(b"w")
    (d / "train_done.json").write_text(json.dumps({"epochs_run": 5}))
    sys.exit(0)
sys.exit(3 if mode == "stop" else 1)
"""


@pytest.mark.parametrize("mode", ["finish", "stop", "crash"])
def test_rf_train_ddp_handles_each_ending(tmp_path, mode):
    worker = tmp_path / "fake_worker.py"
    worker.write_text(FAKE_WORKER)
    api = FakeApi(tmp_path / "hub")
    sync = yc.HubSync(api, "me/hydra", tmp_path / "w", every_min=30, log=lambda *a: None)
    cfg = {"runs": tmp_path / "w" / "runs", "gpus": 2, "epochs": 5}
    out = []
    kw = dict(deadline=None, worker=worker, job_extra={"mode": mode}, log=out.append)
    if mode == "finish":
        assert hd.rf_train_ddp("rf_s0", cfg, sync, **kw) == {"epochs_run": 5}
    elif mode == "stop":
        with pytest.raises(yc.SessionLimit):
            hd.rf_train_ddp("rf_s0", cfg, sync, **kw)
        assert not (tmp_path / "hub").exists()             # the worker uploads its own last epoch before stopping
    else:
        with pytest.raises(RuntimeError, match="exit code 1"):
            hd.rf_train_ddp("rf_s0", cfg, sync, **kw)
        assert "rf_s0/last.ckpt" in api.list_repo_files("me/hydra")   # uploaded from the notebook's side
    assert any(f"worker {mode} gpus 2 progress_bar None token in job False parent True" in line for line in out)


def test_extra_callbacks_are_added_for_one_call():
    rt = pytest.importorskip("rfdetr.training")
    seen = {}
    orig = rt.build_trainer
    rt.build_trainer = lambda *a, **k: seen.update(k) or "trainer"
    try:
        with hd._extra_callbacks(["cb"]):
            assert rt.build_trainer(1, 2, extra_callbacks=["x"]) == "trainer"
        assert seen["extra_callbacks"] == ["x", "cb"]
        seen.clear()
        rt.build_trainer(1, 2)                                 # restored after the call
        assert "extra_callbacks" not in seen
    finally:
        rt.build_trainer = orig


def test_finish_weights_keeps_only_the_weights(tmp_path):
    torch = pytest.importorskip("torch")
    d = tmp_path / "run"
    d.mkdir()
    torch.save({"model": {"w": torch.ones(2)}, "args": {"num_classes": 2}, "optimizer_states": [1] * 10, "epoch": 7},
               d / "checkpoint_best_total.pth")
    torch.save({"model": {"w": torch.zeros(2)}, "args": {}, "epoch": 9}, d / "last_ema.pth")
    w = torch.load(hd.finish_weights(d, "best"), weights_only=False)
    assert set(w) == {"model", "args", "epoch", "source_file"} and w["source_file"] == "checkpoint_best_total.pth"
    w = torch.load(hd.finish_weights(d, "last"), weights_only=False)
    assert w["source_file"] == "last_ema.pth" and float(w["model"]["w"].sum()) == 0
    with pytest.raises(FileNotFoundError):
        hd.finish_weights(tmp_path)


# ----------------------------------------------------------------------------------------------- search
def test_search_adds_aligns_and_drops():
    base = {"members": ["a", "b", "c"], "views": "flip", "fusion": "uniform"}
    calls = []

    def score(s):
        m, cal, fu = tuple(s["cfg"]["members"]), s["calibrate"], s["cfg"]["fusion"]
        calls.append((m, cal, fu))
        v = 0.50 + 0.01 * ("rf" in m) + 0.005 * cal + 0.002 * (fu == "global") - 0.001 * len(m)
        v += 0.01 * ("c" not in m and "rf" in m)            # c hurts once rf is in
        return {"score": v}

    best, tried = hd.search(score, base, "rf", log=lambda *a: None)
    assert best["cfg"]["members"] == ["a", "rf"] or best["cfg"]["members"] == ["b", "rf"]
    assert best["calibrate"] and best["cfg"]["fusion"] == "global"
    keys = [hd.setting_key(t) for t, _ in tried]
    assert len(keys) == len(set(keys))
    assert (("a", "b", "c"), False, "uniform") == calls[0] and (("rf",), False, "uniform") == calls[1]
    assert "aligned scores" in hd.describe_setting(best)


def test_search_keeps_the_reference_when_the_new_member_does_not_help():
    base = {"members": ["a", "b"], "views": "flip", "fusion": "uniform"}
    best, _ = hd.search(lambda s: {"score": 0.6 if s["cfg"]["members"] == ["a", "b"] and not s["calibrate"] else 0.5},
                        base, "rf", log=lambda *a: None)
    assert best["cfg"]["members"] == ["a", "b"] and not best["calibrate"]

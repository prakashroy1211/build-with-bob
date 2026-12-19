#!/usr/bin/env python3
"""KITE: committee Knowledge Into a Tiny dEtector.

A committee of detectors finds small road damage far better than any one of them (in this project: test AP50 0.58 for
the GRANITE committee, 0.46 for one YOLO26n), but it runs 8 networks per image. KITE trains ONE YOLO26n (2.4 M
parameters, about 7 GFLOPs at 736 px, unchanged at inference) to reproduce what the committee sees, during training
only:

1. **Committee dense-score distillation.** The teachers' per-anchor class probabilities (the one-to-many head, which is
   the head Ultralytics predicts with) are averaged into one soft target p. The student's logits s are pulled towards
   it by a Bernoulli KL divergence per class and anchor, normalised by the teachers' total confidence (like the
   detection loss is by its target scores). Background anchors where the teachers agree on "nothing" teach the student
   to stay quiet; anchors where the teachers disagree give it soft, partial targets instead of the labeller's 0 / 1.
2. **Committee box distillation.** Where the committee is confident (max p > `box_conf`), the student's box at that
   anchor is pulled towards the confidence-weighted mean of the teachers' boxes by a GIoU loss.
3. **Committee feature distillation.** For every teacher, a small projector (1x1 conv, ReLU, 1x1 conv) maps the
   student's three neck maps onto the teacher's; the squared error is weighted by the committee's confidence at each
   place (Ultralytics' score-weighted feature loss, averaged over the teachers).
4. **Small-damage emphasis.** Anchors whose committee box covers under `small_frac` of the image (and where the
   committee sees something, max p > `small_conf`) weigh 1 + `alpha` in all three losses.

All teachers share the student's anchor grid (strides 8 / 16 / 32 at the same input size), so their dense outputs are
compared anchor by anchor, with no matching step. The teachers run without gradients, in half precision under AMP.

The training plugs into Ultralytics' own distillation hooks (`distill_model=...`, ModelEMA stripping the teachers,
best.pt / last.pt keeping only the student, resume rebuilding the wrapper), so checkpoints load as plain YOLO models.
`KiteTrainer` stops at an epoch boundary before the session limit and keeps last.pt resumable; `launch` runs the
training in a separate process (both GPUs with torchrun) and stops everything cleanly when the notebook is stopped.

Used by kaggle/KITE_small_damage.ipynb. Tests: tests/test_kite_yolo.py.
"""
from __future__ import annotations

import contextlib
import json
import os
import shutil
import signal
import socket
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

KD_KEYS = ("kd_feat", "kd_cls", "kd_box")
KD_DEFAULTS = {"mode": "committee",   # "committee" (KITE), "builtin" (Ultralytics' one-teacher feature distillation)
               "teachers": [],        # paths of the teachers' weights (.pt); "builtin" uses the first one
               "feat": 6.0,           # weight of the feature loss (Ultralytics' default `dis`)
               "cls": 1.0,            # weight of the dense score loss
               "box": 2.5,            # weight of the box loss
               "alpha": 1.0,          # extra weight of small-damage anchors (0 = none)
               "small_frac": 0.01,    # "small": the committee box covers under this share of the image
               "small_conf": 0.05,    # ... and the committee's max probability there is above this
               "box_conf": 0.3}       # the box loss uses anchors where the committee's max probability is above this
EXIT_STOP = 3
_CONFIG = None


# ----------------------------------------------------------------------------------------------- settings
def kd_cfg(cfg=None) -> dict:
    """A distillation setting with every key filled in (and checked)."""
    c = {**KD_DEFAULTS, **(cfg or {})}
    if c["mode"] not in ("committee", "builtin"):
        raise ValueError(f"unknown distillation mode {c['mode']!r}")
    c["teachers"] = [str(t) for t in (c["teachers"] or [])]
    for k in ("feat", "cls", "box", "alpha", "small_frac", "small_conf", "box_conf"):
        c[k] = float(c[k])
        if c[k] < 0:
            raise ValueError(f"{k} must be >= 0")
    return c


def set_config(cfg):
    """The setting the next CommitteeDistillationModel is built with (Ultralytics builds it inside the trainer, also
    when a run is resumed, so it is passed here rather than as an argument)."""
    global _CONFIG
    _CONFIG = kd_cfg(cfg)
    return _CONFIG


def get_config() -> dict:
    if _CONFIG is None:
        p = os.environ.get("KITE_CFG")
        if p and Path(p).exists():
            return set_config(json.loads(Path(p).read_text()))
        raise RuntimeError("kite_yolo.set_config(...) was not called before training")
    return _CONFIG


# ----------------------------------------------------------------------------------------------- the losses
def decode_xyxy(head, d) -> torch.Tensor:
    """Boxes of a raw head output dict (`boxes`, `feats`) in input-image pixels, (B, A, 4) x1 y1 x2 y2, decoded exactly
    as the head does at inference (DFL expectation when reg_max > 1)."""
    from ultralytics.utils.tal import dist2bbox, make_anchors
    anchors, strides = make_anchors(d["feats"], head.stride, 0.5)          # (A, 2), (A, 1)
    dist = head.dfl(d["boxes"])                                             # (B, 4, A)
    box = dist2bbox(dist, anchors.transpose(0, 1).unsqueeze(0), xywh=False, dim=1) * strides.transpose(0, 1)
    return box.transpose(1, 2)


def committee_targets(boxes, probs) -> tuple:
    """The committee's soft targets from T teachers: boxes [(B, A, 4)], probs [(B, nc, A)] (sigmoid scores).
    Returns p (B, nc, A) = the mean probability, and box (B, A, 4) = the teachers' boxes weighted by each teacher's
    max probability at that anchor."""
    P = torch.stack([p.float() for p in probs])          # (T, B, nc, A)
    Bx = torch.stack([b.float() for b in boxes])         # (T, B, A, 4)
    w = P.max(2).values                                  # (T, B, A)
    box = (Bx * w[..., None]).sum(0) / w.sum(0).clamp_min(1e-6)[..., None]
    return P.mean(0), box


def anchor_weights(box, pmax, img_area, alpha=1.0, small_frac=0.01, small_conf=0.05) -> torch.Tensor:
    """1 + alpha at anchors whose committee box is small (< small_frac of the image) and seen (pmax > small_conf)."""
    wh = (box[..., 2:] - box[..., :2]).clamp_min(0)
    small = (wh[..., 0] * wh[..., 1] < small_frac * img_area) & (pmax > small_conf)
    return 1.0 + alpha * small.float()


def bernoulli_kl(logits, p, eps=1e-6) -> torch.Tensor:
    """KL(p || sigmoid(logits)) of independent per-class Bernoulli variables, element-wise (>= 0, 0 when equal).
    Its gradient in the logit is sigmoid(logits) - p, as for binary cross-entropy with soft targets."""
    p = p.float().clamp(eps, 1 - eps)
    bce = F.binary_cross_entropy_with_logits(logits.float(), p, reduction="none")
    ent = -(p * p.log() + (1 - p) * (1 - p).log())
    return (bce - ent).clamp_min(0)


def score_kd(logits, p, w, pmax) -> torch.Tensor:
    """Dense score distillation: sum over anchors and classes of w * KL, divided by sum(w * pmax) (at least 1)."""
    kl = bernoulli_kl(logits, p).sum(1)                  # (B, A)
    return (kl * w).sum() / (pmax * w).sum().clamp_min(1.0)


def giou(a, b, eps=1e-7) -> torch.Tensor:
    """Generalised IoU of matching rows of two (N, 4) x1 y1 x2 y2 tensors."""
    iw = (torch.min(a[:, 2], b[:, 2]) - torch.max(a[:, 0], b[:, 0])).clamp_min(0)
    ih = (torch.min(a[:, 3], b[:, 3]) - torch.max(a[:, 1], b[:, 1])).clamp_min(0)
    inter = iw * ih
    area = lambda x: (x[:, 2] - x[:, 0]).clamp_min(0) * (x[:, 3] - x[:, 1]).clamp_min(0)
    union = area(a) + area(b) - inter + eps
    cw = torch.max(a[:, 2], b[:, 2]) - torch.min(a[:, 0], b[:, 0])
    ch = torch.max(a[:, 3], b[:, 3]) - torch.min(a[:, 1], b[:, 1])
    hull = cw * ch + eps
    iou = inter / union
    return iou - (hull - union) / hull


def box_kd(sbox, tbox, pmax, w, conf=0.3) -> torch.Tensor:
    """Box distillation: (1 - GIoU) between the student's and the committee's box at anchors where the committee's max
    probability is above conf, weighted by w * pmax and averaged. 0 (with a gradient path) when no anchor qualifies."""
    m = pmax > conf
    if not bool(m.any()):
        return sbox.sum() * 0.0
    wt = (pmax * w)[m]
    g = giou(sbox[m].float(), tbox[m].float())
    return ((1 - g) * wt).sum() / wt.sum().clamp_min(1e-6)


def feat_kd(sfeats, tfeats, wlev) -> torch.Tensor:
    """Ultralytics' score-weighted feature loss summed over the levels: per level, sum(w * (s - t)^2) / (sum(w) * C).
    sfeats: the student's projected maps (B, C, H, W); tfeats: the teacher's; wlev: (B, 1, H*W) weights."""
    total = 0.0
    for s, t, wl in zip(sfeats, tfeats, wlev):
        n, c = s.shape[:2]
        mse = (s.float().reshape(n, c, -1) - t.float().reshape(n, c, -1)) ** 2
        total = total + (mse * wl).sum() / (wl.sum() * c + 1e-9)
    return total


def _o2m(out) -> dict:
    """The one-to-many raw output dict of a model call (training: dict; inference: (y, dict))."""
    if isinstance(out, (tuple, list)):
        out = out[1]
    return out.get("one2many", out) if isinstance(out, dict) else out


# ----------------------------------------------------------------------------------------------- the model
def _distill_base():
    from ultralytics.nn.distill_model import DistillationModel
    return DistillationModel


class Committee(nn.Module):
    """The frozen teachers (a module of its own at `teacher_model`, so Ultralytics freezes it and strips it from the
    EMA and the saved checkpoints)."""

    def __init__(self, members):
        super().__init__()
        self.members = nn.ModuleList(members)

    def forward(self, x):
        return [m(x) for m in self.members]


def load_teacher(path):
    """A teacher from its weights, in evaluation mode, predicting with its one-to-many head (as at test time)."""
    from ultralytics.nn.tasks import load_checkpoint
    t = load_checkpoint(str(path))[0]
    head = t.model[-1]
    with contextlib.suppress(Exception):
        head.end2end = False
    for p in t.parameters():
        p.requires_grad_(False)
    return t.eval()


def _feat_dims(model, device, ch=3) -> list:
    was = model.training
    model.eval()
    with torch.no_grad():
        out = model(torch.zeros(1, ch, 64, 64, device=device))
    model.train(was)
    return [int(f.shape[1]) for f in _o2m(out)["feats"]]


def _projector(cs, ct):
    return nn.Sequential(nn.Conv2d(cs, ct, 1), nn.ReLU(inplace=True), nn.Conv2d(ct, ct, 1))


class CommitteeDistillationModel(_distill_base()):
    """Ultralytics' DistillationModel with a committee of teachers (see the module docstring). Built by the trainer as
    DistillationModel(teacher_model=..., student_model=...); the teacher passed in is ignored: the committee comes from
    set_config(...)['teachers']. No forward hooks: every map needed is in the heads' raw outputs ('feats')."""

    def __init__(self, teacher_model=None, student_model=None):
        nn.Module.__init__(self)
        cfg = get_config()
        if not cfg["teachers"]:
            raise ValueError("KITE needs at least one teacher (set_config(teachers=[...]))")
        device = next(student_model.parameters()).device
        self.teacher_model = Committee([load_teacher(p) for p in cfg["teachers"]]).to(device)
        self._freeze_teacher()
        self.student_model = student_model
        self.teacher_names = [Path(p).parent.parent.name or Path(p).name for p in cfg["teachers"]]
        self.kd = {k: cfg[k] for k in ("feat", "cls", "box", "alpha", "small_frac", "small_conf", "box_conf")}
        self.feats_idx = self.get_distill_layers(student_model)
        self.teacher_feats_idx = list(self.feats_idx)
        self._teacher_feats, self._student_feats, self._teacher_hooks, self._student_hooks = {}, {}, [], []
        sdim = _feat_dims(student_model, device)
        tdims = [_feat_dims(t, device) for t in self.teacher_model.members]
        sh = student_model.model[-1]
        for name, t, d in zip(self.teacher_names, self.teacher_model.members, tdims):
            th = t.model[-1]
            if len(d) != len(sdim) or [float(s) for s in th.stride] != [float(s) for s in sh.stride]:
                raise ValueError(f"teacher {name}: its feature levels / strides {list(th.stride)} differ from the "
                                 f"student's {list(sh.stride)}; KITE compares the dense outputs anchor by anchor")
            if th.nc != sh.nc:
                raise ValueError(f"teacher {name}: {th.nc} classes, the student {sh.nc}")
        from ultralytics.utils.torch_utils import copy_attr
        copy_attr(self, student_model)
        self.dis = self.kd["feat"]
        self.projector = nn.ModuleList(nn.ModuleList(_projector(a, b) for a, b in zip(sdim, d)) for d in tdims).to(device)

    # no hooks to keep or restore
    def _register_feature_hooks(self):
        pass

    def _remove_feature_hooks(self):
        pass

    def __getstate__(self):
        return self.__dict__.copy()

    def __setstate__(self, state):
        self.__dict__.update(state)

    def loss(self, batch, preds=None):
        """The student's detection loss with the distillation loss appended (one more element of the loss vector);
        loss_items gain kd_feat, kd_cls and kd_box (each already weighted). Without teachers (the EMA copy used for
        validation) or in evaluation mode, the distillation terms are 0."""
        img = batch["img"]
        if not self.training or self.teacher_model is None:
            if preds is None:
                preds = self.student_model(img)
            regular, items = self.student_model.loss(batch, preds)
            z = torch.zeros((), device=img.device)
            items = {**items, **{k: z for k in KD_KEYS}}
            return torch.cat([regular, z.view(1)]), items
        with torch.no_grad():
            touts = [_o2m(t(img)) for t in self.teacher_model.members]
        preds = self.student_model(img)
        regular, items = self.student_model.loss(batch, preds)
        s = _o2m(preds)
        sbox = decode_xyxy(self.student_model.model[-1], s)
        tboxes = [decode_xyxy(t.model[-1], d) for t, d in zip(self.teacher_model.members, touts)]
        if tboxes[0].shape != sbox.shape:
            raise RuntimeError(f"teacher anchors {tuple(tboxes[0].shape)} != student anchors {tuple(sbox.shape)}")
        p, tbox = committee_targets(tboxes, [d["scores"].sigmoid() for d in touts])
        pmax = p.max(1).values
        k = self.kd
        w = anchor_weights(tbox, pmax, img.shape[-2] * img.shape[-1], k["alpha"], k["small_frac"], k["small_conf"])
        l_cls = score_kd(s["scores"], p, w, pmax) * k["cls"] if k["cls"] else sbox.sum() * 0.0
        l_box = box_kd(sbox, tbox, pmax, w, k["box_conf"]) * k["box"] if k["box"] else sbox.sum() * 0.0
        if k["feat"]:
            sizes = [f.shape[-2] * f.shape[-1] for f in s["feats"]]
            wlev = [x.unsqueeze(1) for x in torch.split(pmax * w, sizes, dim=-1)]
            l_feat = sum(feat_kd([pr[i](f) for i, f in enumerate(s["feats"])], d["feats"], wlev)
                         for pr, d in zip(self.projector, touts)) / len(touts) * k["feat"]
        else:
            l_feat = sbox.sum() * 0.0
        items = {**items, "kd_feat": l_feat.detach(), "kd_cls": l_cls.detach(), "kd_box": l_box.detach()}
        kd = (l_feat + l_cls + l_box) * img.shape[0]
        return torch.cat([regular, kd.view(1)]), items


def install():
    """Make Ultralytics' trainer build (and rebuild on resume) a CommitteeDistillationModel when distill_model is set."""
    import ultralytics.engine.trainer as tr
    tr.DistillationModel = CommitteeDistillationModel


def uninstall():
    import ultralytics.engine.trainer as tr
    tr.DistillationModel = _distill_base()


# ----------------------------------------------------------------------------------------------- the trainer
def _detection_trainer():
    from ultralytics.models.yolo.detect import DetectionTrainer
    return DetectionTrainer


class KiteTrainer(_detection_trainer()):
    """DetectionTrainer that stops at an epoch boundary when the next epoch would not end before `deadline` (time.time
    seconds; set on the class with configure()), skipping the final validation so last.pt stays resumable. With
    several GPUs the first process decides; Ultralytics shares the stop with the others."""

    deadline = None
    margin = 1.5

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.session_stop = False
        self.add_callback("on_fit_epoch_end", KiteTrainer._check_time)

    @staticmethod
    def _check_time(trainer):
        from ultralytics.utils import RANK
        dl = type(trainer).deadline
        if RANK in {-1, 0} and dl and not trainer.stop:
            if time.time() + type(trainer).margin * float(trainer.epoch_time or 0) > dl:
                trainer.stop = trainer.session_stop = True
                print(f"KITE: stopping after epoch {trainer.epoch + 1} to stay inside the session limit", flush=True)

    def final_eval(self):
        from ultralytics.utils import RANK
        flag = bool(self.session_stop)
        if RANK != -1 and self.world_size > 1:
            import torch.distributed as dist
            lst = [flag if RANK == 0 else None]
            dist.broadcast_object_list(lst, 0)
            flag = bool(lst[0])
        self.session_stop = flag
        if flag:
            return   # last.pt keeps its optimizer state, so the next session resumes from it
        super().final_eval()


def configure_trainer(deadline=None, margin=1.5):
    KiteTrainer.deadline, KiteTrainer.margin = deadline, float(margin)
    return KiteTrainer


# ----------------------------------------------------------------------------------------------- one run
def train_run(run, spec, cfg, sync, deadline=None, kd=None, log=print) -> dict:
    """Train (or resume) one run in this process (RANK -1, or one process of a torchrun group). cfg as for
    yolo_compare.train_run (+ device '0,1' for two GPUs). kd: None (plain training) or a kd_cfg. Only the first process
    writes and uploads. Returns {'state': 'finished' | 'session_limit', ...}."""
    import yolo_compare as yc
    from ultralytics import YOLO
    rank = int(os.environ.get("RANK", -1))
    main = rank in (-1, 0)
    run_dir = Path(cfg["runs"]) / run
    last = run_dir / "weights" / "last.pt"
    kd = kd_cfg(kd) if kd is not None else None
    if kd and kd["mode"] == "committee":
        set_config(kd)
        install()
    resume = False
    if last.exists():
        ck = yc.load_ckpt(last)
        if ck is not None:
            state = yc.checkpoint_state(ck, cfg["epochs"])
            if main and yc.restore_results_csv(ck.get("train_results") or {}, run_dir / "results.csv"):
                log(f"{run}: results.csv rebuilt from the checkpoint")
            if main:
                log(f"{run}: checkpoint after epoch {ck.get('epoch', -1) + 1} is {state}")
            resume = state == "resumable"
            if resume and main:
                rj = run_dir / "resumes.json"
                starts = json.loads(rj.read_text()) if rj.exists() else []
                rj.write_text(json.dumps(sorted(set(starts) | {ck["epoch"] + 2})))
            if state == "finished" and (run_dir / "weights" / "best.pt").exists():
                del ck
                return {"state": "finished", "reused": True}
        del ck
    trainer = configure_trainer(deadline)
    if resume:
        model = YOLO(str(last))
        kw = dict(resume=True, data=cfg["data"], device=cfg["device"], workers=cfg["workers"], batch=cfg["batch"],
                  cache=cfg["cache"], save_dir=str(run_dir))
    else:
        model = yc.load_model(spec)
        kw = dict(data=cfg["data"], epochs=cfg["epochs"], imgsz=cfg["imgsz"], batch=cfg["batch"], workers=cfg["workers"],
                  device=cfg["device"], seed=cfg["seed"], deterministic=True, patience=cfg["patience"],
                  cache=cfg["cache"], project=str(cfg["runs"]), name=run, exist_ok=True, plots=True)
        kw.update(cfg.get("extra_train_args") or {})
        if kd:
            kw["dis"] = kd["feat"]
    if kd:
        kw["distill_model"] = kd["teachers"][0]

    def on_save(tr):
        if main and sync is not None:
            sync.maybe_push(run_dir, run, yc.TRAIN_FILES, f"{run}: epoch {tr.epoch + 1}/{tr.epochs}")

    model.add_callback("on_model_save", on_save)
    if main:
        log(f"{run}: {'resuming' if resume else 'training'} ({spec}" + (f", distilled from {len(kd['teachers'])} "
            f"teacher(s), {kd['mode']}" if kd else "") + ")")
    model.train(trainer=trainer, **kw)
    tr = model.trainer
    stopped = bool(getattr(tr, "session_stop", False))
    if stopped:
        if main and sync is not None:
            sync.push(run_dir, run, yc.TRAIN_FILES, f"{run}: epoch {tr.epoch + 1} (session limit)", block=True)
        return {"state": "session_limit", "epoch": int(tr.epoch) + 1}
    return {"state": "finished"}


def model_cost(weights, imgsz) -> dict:
    """Parameters (millions) and GFLOPs at imgsz of a YOLO checkpoint, fused as for inference."""
    from ultralytics.nn.tasks import load_checkpoint
    from ultralytics.utils.torch_utils import get_flops
    m = load_checkpoint(str(weights))[0]
    m = m.fuse(verbose=False) if hasattr(m, "fuse") else m
    return {"params_M": sum(p.numel() for p in m.parameters()) / 1e6, "GFLOPs": float(get_flops(m, imgsz))}


# ----------------------------------------------------------------------------------------------- the launcher
def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def checkpoint_ok(path) -> bool:
    """True when a torch checkpoint file is complete (its zip directory, written last, is readable)."""
    import zipfile
    try:
        with zipfile.ZipFile(path) as z:
            return len(z.namelist()) > 0
    except Exception:
        return False


def save_partial(run, run_dir, sync, log=print) -> bool:
    """After the training processes ended without finishing: upload the last finished epoch (blocking). A last.pt cut
    off while being written is removed instead (the next run continues from the hub copy)."""
    import yolo_compare as yc
    last = Path(run_dir) / "weights" / "last.pt"
    if not last.exists():
        return False
    if not checkpoint_ok(last):
        log(f"{run}: last.pt was cut off while being written; removing it (the next run continues from the hub copy)")
        last.unlink()
        return False
    return sync.push(run_dir, run, yc.TRAIN_FILES, f"{run}: saved after a stop", block=True)


def _kill_group(proc, sig):
    with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
        os.killpg(proc.pid, sig)


def launch(run, spec, cfg, sync, gpus=1, deadline=None, kd=None, worker=None, grace=90, log=print) -> dict:
    """Train one run in a separate process, from a notebook: kite_worker.py (next to this file) on one GPU, or under
    torchrun on `gpus` GPUs (data-parallel: each GPU takes cfg['batch'] / gpus images of every batch). Its output is
    shown here; the first training process uploads the checkpoint every sync.every minutes and stops before the
    session limit. When the notebook is stopped by hand or a process fails, every training process is ended and the
    last finished epoch is uploaded from here. Returns the run's train_done info; raises SessionLimit,
    KeyboardInterrupt or RuntimeError."""
    import queue
    import subprocess
    import threading
    import yolo_compare as yc
    run_dir = Path(cfg["runs"]) / run
    run_dir.mkdir(parents=True, exist_ok=True)
    done = run_dir / "train_done.json"
    if done.exists() and (run_dir / "weights" / "best.pt").exists():
        return json.loads(done.read_text())
    if deadline and time.time() > deadline - 60 * cfg.get("min_minutes", 20):
        raise yc.SessionLimit(f"less than {cfg.get('min_minutes', 20)} minutes left in this session; not starting {run}")
    gpus = max(1, int(gpus))
    cfg = {k: str(v) if isinstance(v, Path) else v for k, v in cfg.items()}
    cfg["device"] = ",".join(str(i) for i in range(gpus)) if gpus > 1 else cfg.get("device", 0)
    job = {"run": run, "spec": spec, "cfg": cfg, "kd": kd, "deadline": deadline, "gpus": gpus, "repo": sync.repo,
           "repo_type": sync.repo_type, "work": str(Path(sync.stage_root).parent), "sync_minutes": sync.every}
    jf = run_dir / "kite_job.json"
    jf.write_text(json.dumps(job, indent=1))
    status = run_dir / "worker_status.json"
    with contextlib.suppress(FileNotFoundError):
        status.unlink()
    worker = Path(worker or Path(__file__).with_name("kite_worker.py"))
    sync.wait()
    env = dict(os.environ, PYTHONUNBUFFERED="1", KITE_PARENT_PID=str(os.getpid()))
    for k in ("LOCAL_RANK", "RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"):
        env.pop(k, None)
    proc = subprocess.Popen([sys.executable, "-u", str(worker), "--launch", str(jf)], stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1, env=env, start_new_session=True)
    lines = queue.Queue()

    def pump():
        for line in proc.stdout:
            lines.put(line)
        lines.put(None)

    threading.Thread(target=pump, daemon=True).start()

    def drain(until):
        while time.time() < until:
            try:
                line = lines.get(timeout=0.5)
            except queue.Empty:
                continue
            if line is None:
                return True
            log(line.rstrip("\n"))
        return False

    try:
        while True:
            try:
                line = lines.get(timeout=2)
            except queue.Empty:
                if proc.poll() is not None:
                    break
                continue
            if line is None:
                break
            log(line.rstrip("\n"))
        rc = proc.wait()
        drain(time.time() + 3)
    except KeyboardInterrupt:
        log(f"{run}: stopping the training processes ...")
        _kill_group(proc, signal.SIGINT)
        t_end = time.time() + grace
        while proc.poll() is None and time.time() < t_end:
            drain(time.time() + 1)
        _kill_group(proc, signal.SIGKILL)
        with contextlib.suppress(Exception):
            proc.wait(10)
        save_partial(run, run_dir, sync, log)
        raise KeyboardInterrupt(f"{run}: stopped by hand; the last finished epoch is saved") from None
    finally:
        _kill_group(proc, signal.SIGKILL)
    sync.files(refresh=True)
    st = json.loads(status.read_text()) if status.exists() else {}
    if rc == 0 and st.get("state") == "finished":
        return yc._finish(run, spec, cfg, sync, run_dir, log) if not done.exists() else json.loads(done.read_text())
    if rc == 0 and st.get("state") == "session_limit":
        raise yc.SessionLimit(f"{run}: stopped after epoch {st.get('epoch')} to stay inside the session limit; "
                              "its checkpoint is saved")
    saved = save_partial(run, run_dir, sync, log)
    raise RuntimeError(f"{run}: training stopped with exit code {rc} (its output is above). "
                       + ("The last finished epoch is saved; run all again to continue. " if saved else "")
                       + ("If it fails again, set GPUS = 1 in the CONFIG cell." if gpus > 1 else ""))

#!/usr/bin/env python3
"""HYDRA: a HYbrid Detector committee with Reliability Alignment, for small road damage in Indian street-view images.

Used by kaggle/HYDRA_small_damage.ipynb, which carries this file and scripts/clear_yolo.py, strata_yolo.py,
sparc_yolo.py, prism_yolo.py, pgz_yolo.py, pf_yolo.py and yolo_compare.py.

Why this step (measured on the CLEAR notebook's output, RDD2022 India, 2 classes, test split, original labels)
  * The final CLEAR committee (seven YOLO detectors, four retrained on train + validation) reached AP50 0.549 and small
    AP50 0.445, a real gain over STRATA (paired bootstrap), but every detector in it is a YOLO: one family, one loss,
    one kind of mistake. Every gain so far came from adding DIFFERENT detectors or more labelled images; zoom,
    re-ranking and self-training on their own gave little.
  * The detectors find the damage (92 % of labelled boxes have a detection with IoU >= 0.5); half of the confident
    false positives are the same damage boxed at another granularity. A YOLO predicts many overlapping boxes and lets
    NMS pick; a DETR-type detector learns ONE box per object through one-to-one (Hungarian) matching with the labels,
    so it learns the labellers' grouping directly. That is the kind of different mistake a committee needs.
  * Averaging scores of different families is only fair when the scores mean the same thing. A YOLO score and a
    DETR score of 0.3 are not the same evidence. Each member's scores are mapped to "probability that this box is a
    correct detection" (Platt scaling, fitted on validation) before the committee averages them.

The method
  1. RF-DETR (DINOv2 backbone, deformable DETR decoder, no NMS) fine-tuned on the training images; the epoch is
     chosen on validation. Its checkpoints go to Hugging Face during training; any stop resumes from the last epoch.
  2. Its boxes on validation and test are cached in the same format as the YOLO members (glance + mirror image), so
     the STRATA committee code fuses them unchanged.
  3. Reliability alignment: per member and class, p = sigmoid(a * logit(score) + b), fitted on validation boxes
     (true = matched to a label of its class at IoU >= 0.5, COCO greedy order). Monotone, so each member's own
     ranking is unchanged; only how members are weighed against each other changes.
  4. The committee is chosen on validation only: the STRATA committee, + RF-DETR, with and without alignment, with
     uniform or learned member weights; then members are dropped one at a time while validation improves.
  5. The chosen committee is retrained like CLEAR's (RF-DETR on train + validation for the chosen number of epochs;
     the YOLO members as CLEAR retrained them) and scored once on test, on the original and the corrected labels.

Pieces
  rf_model, rf_train_run, rf_status, rf_fetch, finish_weights   RF-DETR training with Hugging Face resume
  rf_train_ddp, ddp_plan, save_partial, local_rank             the same on several GPUs at once (hydra_rf_worker.py)
  rf_trainval_dir                                              the train + validation dataset for RF-DETR
  RFAdapter, rf_predict_raw                                    RF-DETR boxes in the cached format of pgz_yolo
  tp_flags, fit_calibration, apply_calibration, calibrate_raw  reliability alignment (per-member Platt scaling)
  setting, setting_key, describe_setting, search               the committee search on validation
"""
import contextlib
import csv
import hashlib
import json
import os
import shutil
import signal
import time
from pathlib import Path

import numpy as np

try:   # in the notebook, the helper files sit next to this one
    import pgz_yolo as pgz
    import sparc_yolo as sp
    import yolo_compare as yc
except ImportError:   # pragma: no cover
    from scripts import pgz_yolo as pgz
    from scripts import sparc_yolo as sp
    from scripts import yolo_compare as yc

RF_VARIANTS = {"nano": "RFDETRNano", "small": "RFDETRSmall", "medium": "RFDETRMedium", "large": "RFDETRLarge",
               "base": "RFDETRBase"}
# what a half-trained run needs to continue on another machine; what a finished run keeps
RF_TRAIN_FILES = ("last.ckpt", "checkpoint_best_ema.pth", "checkpoint_best_regular.pth", "metrics.csv",
                  "training_config.json", "progress.json", "epoch_times.json", "resumes.json")
RF_DONE_FILES = ("weights.pth", "train_done.json", "metrics.csv", "training_config.json", "epoch_times.json",
                 "progress.json")
WEIGHT_KEYS = ("model", "args", "model_name", "model_config", "rfdetr_version", "best_total_source", "epoch")
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")


# ----------------------------------------------------------------------------------------------- small files
def _read_json(p, default=None):
    p = Path(p)
    if not p.exists():
        return default
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return default


def _write_json(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float))
    os.replace(tmp, p)


def epochs_done(run_dir) -> int:
    """Epochs finished in the run folder's last.ckpt (from progress.json; 0 when there is none)."""
    run_dir = Path(run_dir)
    if not (run_dir / "last.ckpt").exists():
        return 0
    return int((_read_json(run_dir / "progress.json", {}) or {}).get("epochs_done", 0))


def read_metrics(path) -> list:
    """The validation rows of RF-DETR's metrics.csv: [{epoch, AP50, AP50_95, AR}] (EMA weights, as RF-DETR keeps)."""
    path = Path(path)
    if not path.exists():
        return []
    rows = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            v = r.get("val/ema_mAP_50_95") or r.get("val/mAP_50_95")
            if v in (None, ""):
                continue
            e = int(float(r["epoch"]))
            g = lambda k: float(r.get(f"val/ema_{k}") or r.get(f"val/{k}") or "nan")
            rows[e] = {"epoch": e + 1, "AP50": g("mAP_50"), "AP50_95": g("mAP_50_95"), "AR": g("mAR")}
    return [rows[e] for e in sorted(rows)]


def best_epoch(rows) -> dict | None:
    """The validation row RF-DETR keeps as best (highest mAP50-95, the first one on ties)."""
    ok = [r for r in rows if np.isfinite(r["AP50_95"])]
    return max(ok, key=lambda r: (r["AP50_95"], -r["epoch"])) if ok else None


# ----------------------------------------------------------------------------------------------- RF-DETR models
def rf_model(variant="small", resolution=640, weights="default", device=None, **model_kw):
    """An RF-DETR model. weights: "default" = the COCO-pretrained weights RF-DETR downloads; None = random (tests);
    or a path (a fine-tuned weights file; it may come from another resolution: RF-DETR resizes the position
    embeddings). model_kw: more model settings (e.g. gradient_checkpointing=True)."""
    import rfdetr
    if variant not in RF_VARIANTS:
        raise ValueError(f"unknown RF-DETR variant {variant!r}; choose from {sorted(RF_VARIANTS)}")
    kw = {"resolution": int(resolution), **model_kw}
    if weights != "default":
        kw["pretrain_weights"] = None if weights is None else str(weights)
    if device is not None:
        kw["device"] = device
    return getattr(rfdetr, RF_VARIANTS[variant])(**kw)


@contextlib.contextmanager
def _extra_callbacks(callbacks):
    """RF-DETR's train() builds its Lightning trainer without a way to add callbacks; add them for one call."""
    import rfdetr.training as rt
    orig = rt.build_trainer

    def build(*a, **k):
        k["extra_callbacks"] = list(k.get("extra_callbacks") or ()) + list(callbacks)
        return orig(*a, **k)

    rt.build_trainer = build
    try:
        yield
    finally:
        rt.build_trainer = orig


def local_rank() -> int:
    """0 in the process that owns the run (the notebook, or the first process of a multi-GPU run); 1, 2, ... in the
    extra processes Lightning starts, one per extra GPU (they only train, and never write or upload files)."""
    try:
        return int(os.environ.get("LOCAL_RANK", "0") or 0)
    except ValueError:
        return 0


def ddp_plan(batch=4, grad_accum=4, workers=4, gpus=1) -> dict:
    """How a one-GPU recipe runs on `gpus` GPUs with the SAME number of images per optimizer step (so the learning
    rate and the number of steps per epoch stay as validated): each GPU keeps `batch` images per step, and the
    gradient accumulation is divided by the number of GPUs. The data-loading workers are shared out as well."""
    gpus = max(1, int(gpus))
    accum = max(1, int(round(int(grad_accum) / gpus)))
    return {"gpus": gpus, "batch_per_gpu": int(batch), "grad_accum": accum,
            "workers_per_gpu": max(1, int(workers) // gpus) if workers else 0,
            "images_per_step": int(batch) * accum * gpus, "images_per_step_1gpu": int(batch) * int(grad_accum)}


def _broadcast(trainer, obj):
    """The same value on every process (taken from the first one); with one process, obj itself."""
    if int(getattr(trainer, "world_size", 1) or 1) <= 1:
        return obj
    return trainer.strategy.broadcast(obj, src=0)


def hub_callback(run_dir, run, sync, deadline=None, epochs=None, margin=1.5, log=print):
    """A Lightning callback that records each finished epoch, mirrors the run folder to Hugging Face (at most every
    sync.every minutes) and stops before the session ends (raising yolo_compare.SessionLimit after a blocking push).
    It acts at the START of an epoch: Lightning writes last.ckpt at the end of the previous one, after the other
    callbacks, so only then is the checkpoint complete.
    With several GPUs, only the first process decides, writes and uploads; the decision to stop is broadcast, so every
    process stops at the same epoch (a process that stopped alone would leave the others waiting forever)."""
    import pytorch_lightning as pl
    run_dir = Path(run_dir)

    class HubCallback(pl.Callback):
        def __init__(self):
            self.t0, self.first = None, None
            self.times = list(_read_json(run_dir / "epoch_times.json", []) or [])

        def _record(self, done):
            if self.t0 is not None:
                self.times.append(round(time.time() - self.t0, 1))
                _write_json(run_dir / "epoch_times.json", self.times)
            _write_json(run_dir / "progress.json", {"epochs_done": int(done), "time": time.time()})

        def on_train_epoch_start(self, trainer, module):
            e, now = int(trainer.current_epoch), time.time()
            stop, push = None, False
            if trainer.is_global_zero:
                if self.first is None:
                    self.first = e
                    if deadline and self.times and now + margin * float(np.median(self.times)) > deadline:
                        stop = f"{run}: not starting epoch {e + 1}: it would not end inside the session"
                else:
                    self._record(e)
                    if deadline and now + margin * self.times[-1] > deadline:
                        stop, push = f"{run}: stopped after epoch {e} to stay inside the session limit", True
                    else:
                        sync.maybe_push(run_dir, run, RF_TRAIN_FILES,
                                        f"{run}: epoch {e}" + (f"/{epochs}" if epochs else ""))
                        log(f"{run}: epoch {e} done ({self.times[-1] / 60:.1f} min)")
            stop = _broadcast(trainer, stop)
            if stop:
                if push:
                    sync.push(run_dir, run, RF_TRAIN_FILES, f"{run}: epoch {e} (session limit)", block=True)
                raise yc.SessionLimit(stop)
            self.t0 = now

        def on_fit_end(self, trainer, module):
            if trainer.is_global_zero:
                self._record(trainer.current_epoch)

    return HubCallback()


def rf_status(run, run_dir, hub_files) -> str:
    """'trained', 'partial' or 'new' (local files or files on the hub)."""
    run_dir = Path(run_dir)
    if all(f"{run}/{f}" in hub_files or (run_dir / f).exists() for f in ("train_done.json", "weights.pth")):
        return "trained"
    if f"{run}/last.ckpt" in hub_files or (run_dir / "last.ckpt").exists():
        return "partial"
    return "new"


def rf_fetch(sync, run, run_dir, status, log=print):
    """Make run_dir hold what the next step needs, taking the hub copy when it is further along than the local one."""
    run_dir = Path(run_dir)
    files = sync.files()
    if status == "trained":
        for rel in RF_DONE_FILES:
            if not (run_dir / rel).exists() and f"{run}/{rel}" in files:
                sync.download(f"{run}/{rel}", run_dir / rel)
        return
    if status != "partial" or f"{run}/last.ckpt" not in files:
        return
    tmp = sync.dl_root / "_cmp" / run / "progress.json"
    if tmp.exists():
        tmp.unlink()
    hub = (_read_json(sync.download(f"{run}/progress.json", tmp), {}) or {}).get("epochs_done", 0) \
        if f"{run}/progress.json" in files else 0
    loc = epochs_done(run_dir)
    if hub > loc:
        log(f"{run}: the hub checkpoint (epoch {hub}) is newer than the local one ({loc}); downloading it")
        for rel in RF_TRAIN_FILES:
            if f"{run}/{rel}" in files:
                sync.download(f"{run}/{rel}", run_dir / rel)
    else:
        log(f"{run}: using the local checkpoint (epoch {loc})")


def finish_weights(run_dir, keep="best") -> Path:
    """weights.pth: the kept weights without the optimizer (keep: 'best' = the best validation epoch, EMA;
    'last' = the EMA weights after the last epoch)."""
    import torch
    run_dir = Path(run_dir)
    order = ("checkpoint_best_total.pth", "checkpoint_best_ema.pth", "last_ema.pth") if keep == "best" else \
        ("last_ema.pth", "checkpoint_best_total.pth", "checkpoint_best_ema.pth")
    src = next((run_dir / f for f in order if (run_dir / f).exists()), None)
    if src is None:
        raise FileNotFoundError(f"no RF-DETR weights in {run_dir}")
    ck = torch.load(src, map_location="cpu", weights_only=False)
    slim = {k: ck[k] for k in WEIGHT_KEYS if k in ck}
    slim["source_file"] = src.name
    out = run_dir / "weights.pth"
    tmp = run_dir / "weights.tmp.pth"
    torch.save(slim, tmp)
    os.replace(tmp, out)
    return out


def rf_train_run(run, cfg, sync, deadline=None, log=print) -> dict | None:
    """Train (or resume) one RF-DETR run in cfg['runs']/run. cfg: dataset (a folder with data.yaml), variant,
    resolution, epochs, batch, grad_accum, lr, workers, seed, patience (None = no early stopping), eval_interval,
    keep ('best' / 'last'), weights ('default' / None / path), device, min_minutes, extra (more train() arguments),
    model_extra (more model settings, e.g. gradient_checkpointing),
    gpus (default 1; more = data-parallel training, see rf_train_ddp, which is how a notebook should start it).
    Returns the train_done info (None in the extra processes of a multi-GPU run). Raises SessionLimit when the session
    is about to end (the run stays resumable)."""
    import torch
    run_dir = Path(cfg["runs"]) / run
    run_dir.mkdir(parents=True, exist_ok=True)
    gpus, main = max(1, int(cfg.get("gpus") or 1)), local_rank() == 0
    done = run_dir / "train_done.json"
    if main and done.exists() and (run_dir / "weights.pth").exists():
        return json.loads(done.read_text())
    if main and deadline and time.time() > deadline - 60 * cfg.get("min_minutes", 20):
        raise yc.SessionLimit(f"less than {cfg.get('min_minutes', 20)} minutes left in this session; not starting {run}")
    start = epochs_done(run_dir)
    resume = start > 0
    if resume and main:
        rj = run_dir / "resumes.json"
        _write_json(rj, sorted(set(_read_json(rj, []) or []) | {start + 1}))
    plan = ddp_plan(cfg.get("batch", 4), cfg.get("grad_accum", 4), cfg.get("workers", 2), gpus)
    kw = dict(dataset_dir=str(cfg["dataset"]), dataset_file="yolo", epochs=int(cfg["epochs"]),
              batch_size=plan["batch_per_gpu"], grad_accum_steps=plan["grad_accum"],
              lr=float(cfg.get("lr", 1e-4)), output_dir=str(run_dir), num_workers=plan["workers_per_gpu"],
              checkpoint_interval=10 ** 6, eval_interval=int(cfg.get("eval_interval", 1)), tensorboard=False,
              progress_bar=cfg.get("progress_bar"), seed=cfg.get("seed", 0))
    if gpus > 1:
        kw.update(devices=gpus, strategy="ddp")
    if cfg.get("patience"):
        kw.update(early_stopping=True, early_stopping_patience=int(cfg["patience"]), early_stopping_use_ema=True)
    if cfg.get("device") is not None and gpus == 1:
        kw["device"] = cfg["device"]
    kw.update(cfg.get("extra") or {})
    if resume:
        kw["resume"] = str(run_dir / "last.ckpt")
    model = rf_model(cfg.get("variant", "small"), cfg.get("resolution", 640), cfg.get("weights", "default"),
                     cfg.get("device") if gpus == 1 else None, **(cfg.get("model_extra") or {}))
    cb = hub_callback(run_dir, run, sync, deadline, cfg["epochs"], log=log)
    if main:
        log(f"{run}: {'resuming after epoch ' + str(start) if resume else 'training'} (RF-DETR "
            f"{cfg.get('variant', 'small')}, {cfg.get('resolution', 640)} px, {cfg['epochs']} epochs"
            + (f"; {gpus} GPUs in parallel, {plan['batch_per_gpu']} images per GPU x {plan['grad_accum']} accumulation"
               f" = {plan['images_per_step']} images per step, "
               + ("as with one GPU)" if plan["images_per_step"] == plan["images_per_step_1gpu"] else
                  f"one GPU: {plan['images_per_step_1gpu']})") if gpus > 1 else ")"))
    try:
        with _extra_callbacks([cb]):
            model.train(**kw)
    except (KeyboardInterrupt, SystemExit) as ex:
        # Lightning turns Ctrl+C / "Interrupt" into SystemExit and switches Ctrl+C off; switch it on again
        signal.signal(signal.SIGINT, signal.default_int_handler)
        if gpus == 1:
            sync.push(run_dir, run, RF_TRAIN_FILES, f"{run}: saved at interruption", block=True)
        # with several GPUs the notebook uploads the last finished epoch once every training process has ended
        raise KeyboardInterrupt(f"{run}: stopped by hand; the last finished epoch is saved") from ex
    finally:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if not main:
        return None
    return _finish(run, cfg, sync, run_dir, log)


def _finish(run, cfg, sync, run_dir, log) -> dict:
    finish_weights(run_dir, cfg.get("keep", "best"))
    rows = read_metrics(run_dir / "metrics.csv")
    b = best_epoch(rows)
    times = _read_json(run_dir / "epoch_times.json", []) or []
    info = {"run": run, "detector": f"RF-DETR {cfg.get('variant', 'small')}", "resolution": cfg.get("resolution", 640),
            "epochs_planned": int(cfg["epochs"]), "epochs_run": max((r["epoch"] for r in rows), default=epochs_done(run_dir)),
            "best_epoch": b["epoch"] if b else None, "best_val_AP50": b["AP50"] if b else None,
            "best_val_AP50_95": b["AP50_95"] if b else None, "kept": cfg.get("keep", "best"),
            "train_hours": round(sum(times) / 3600, 3), "resumed_at_epochs": _read_json(run_dir / "resumes.json", []),
            "batch": cfg.get("batch", 4), "grad_accum": cfg.get("grad_accum", 4), "lr": cfg.get("lr", 1e-4),
            "gpus_last_session": max(1, int(cfg.get("gpus") or 1)),
            "images_per_step": ddp_plan(cfg.get("batch", 4), cfg.get("grad_accum", 4), 0,
                                        cfg.get("gpus") or 1)["images_per_step"],
            "seed": cfg.get("seed", 0), "versions": versions()}
    _write_json(run_dir / "train_done.json", info)
    sync.push(run_dir, run, RF_DONE_FILES, f"{run}: training finished", block=True)
    log(f"{run}: trained, {info['epochs_run']} epochs, best epoch {info['best_epoch']}")
    return info


EXIT_STOP = 3          # the worker stopped for the session limit (its checkpoint is already on the hub)
EXIT_INTERRUPTED = 130


def checkpoint_ok(path) -> bool:
    """True when a torch checkpoint file is complete (its zip directory, written last, is readable): a process
    killed while writing leaves a file without it."""
    import zipfile
    try:
        with zipfile.ZipFile(path) as z:
            return len(z.namelist()) > 0
    except Exception:
        return False


def save_partial(run, run_dir, sync, log=print) -> bool:
    """After training processes ended without finishing: upload the last finished epoch (blocking). A checkpoint
    that was cut off while being written is removed instead, so the next run continues from the hub's copy."""
    run_dir = Path(run_dir)
    ck = run_dir / "last.ckpt"
    if not ck.exists() or epochs_done(run_dir) == 0:
        return False
    if not checkpoint_ok(ck):
        log(f"{run}: last.ckpt was cut off while being written; removing it (the next run continues from the hub copy)")
        ck.unlink()
        with contextlib.suppress(FileNotFoundError):
            (run_dir / "progress.json").unlink()
        return False
    return sync.push(run_dir, run, RF_TRAIN_FILES, f"{run}: epoch {epochs_done(run_dir)} (saved after a stop)",
                     block=True)


def _kill_group(proc, sig):
    with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
        os.killpg(proc.pid, sig)


def rf_train_ddp(run, cfg, sync, deadline=None, worker=None, job_extra=None, grace=120, log=print) -> dict:
    """Train one RF-DETR run on cfg['gpus'] GPUs at once (data-parallel), from a notebook.

    Lightning cannot run multi-GPU training inside a notebook's own process, so the run is started as a script
    (hydra_rf_worker.py, next to this file): its first process is GPU 0 and starts one copy of itself per extra GPU.
    Its output is shown here. Checkpoints go to the hub from GPU 0 exactly as in rf_train_run, and it stops itself
    before the session limit. When the notebook is stopped by hand, or a process fails, every training process is
    ended and the last finished epoch is uploaded from here. Returns the train_done info like rf_train_run; raises
    SessionLimit, KeyboardInterrupt or RuntimeError."""
    import queue
    import subprocess
    import sys
    import threading
    run_dir = Path(cfg["runs"]) / run
    run_dir.mkdir(parents=True, exist_ok=True)
    done = run_dir / "train_done.json"
    if done.exists() and (run_dir / "weights.pth").exists():
        return json.loads(done.read_text())
    worker = Path(worker or Path(__file__).with_name("hydra_rf_worker.py"))
    safe = {k: str(v) if isinstance(v, Path) else v for k, v in cfg.items()}
    job = {"run": run, "cfg": dict(safe, progress_bar=None), "deadline": deadline, "repo": sync.repo,
           "repo_type": sync.repo_type, "work": str(Path(sync.stage_root).parent), "sync_minutes": sync.every}
    job.update(job_extra or {})
    jf = run_dir / "ddp_job.json"
    _write_json(jf, job)
    sync.wait()
    env = dict(os.environ, PYTHONUNBUFFERED="1", HYDRA_PARENT_PID=str(os.getpid()))
    env.pop("LOCAL_RANK", None)
    # a process group of its own: a stop reaches the parent first, which then stops the training processes in order
    proc = subprocess.Popen([sys.executable, "-u", str(worker), str(jf)], stdout=subprocess.PIPE,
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
                if proc.poll() is not None:      # the first process ended; an extra one may still hold the pipe
                    break
                continue
            if line is None:
                break
            log(line.rstrip("\n"))
        rc = proc.wait()
        drain(time.time() + 5)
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
        _kill_group(proc, signal.SIGKILL)       # no training process outlives this call
    sync.files(refresh=True)
    if rc == 0 and done.exists() and (run_dir / "weights.pth").exists():
        return json.loads(done.read_text())
    if rc == EXIT_STOP:
        raise yc.SessionLimit(f"{run}: stopped to stay inside the session limit; the last finished epoch is saved")
    saved = save_partial(run, run_dir, sync, log)
    raise RuntimeError(f"{run}: the multi-GPU training stopped with exit code {rc} (its output is above). "
                       + ("The last finished epoch is saved; run all again to continue. " if saved else "")
                       + "If it fails again, set GPUS = 1 in the CONFIG cell.")


def versions() -> dict:
    v = yc.versions()
    with contextlib.suppress(Exception):
        from importlib import metadata
        v["rfdetr"] = metadata.version("rfdetr")
    with contextlib.suppress(Exception):
        import pytorch_lightning
        v["pytorch_lightning"] = pytorch_lightning.__version__
    return v


# ----------------------------------------------------------------------------------------------- datasets
def _yaml(data_yaml) -> dict:
    import yaml
    d = yaml.safe_load(Path(data_yaml).read_text())
    base = Path(d.get("path") or Path(data_yaml).parent)
    if not base.is_absolute():
        base = Path(data_yaml).parent / base
    d["_base"] = base
    return d


def _labels_dir(images_dir: Path) -> Path:
    return Path(str(images_dir).replace(f"{os.sep}images", f"{os.sep}labels"))


def _label_text(it) -> str:
    return "".join(f"{int(c)} {(x1 + x2) / 2 / it['W']:.6f} {(y1 + y2) / 2 / it['H']:.6f} {(x2 - x1) / it['W']:.6f} "
                   f"{(y2 - y1) / it['H']:.6f}\n" for c, x1, y1, x2, y2 in it["boxes"])


def _link(src: Path, dst: Path):
    try:
        os.symlink(Path(src).resolve(), dst)
    except OSError:
        shutil.copy2(src, dst)


def rf_trainval_dir(data_yaml, out_dir, val_items=None, n_val=32, key="") -> Path:
    """A YOLO dataset folder for RF-DETR with train = train + validation images (links, not copies) and a small
    validation folder (the first n_val validation images; RF-DETR needs one, and it only scores the last epoch).
    val_items: corrected validation labels ([{stem, file, W, H, boxes}]) instead of the label files."""
    d = _yaml(data_yaml)
    out = Path(out_dir)
    stamp = hashlib.sha1(json.dumps([str(Path(data_yaml).resolve()), key, n_val,
                                     None if val_items is None else [[it["stem"], it["boxes"]] for it in val_items]],
                                    default=str).encode()).hexdigest()[:12]
    if (out / "data.yaml").exists() and _read_json(out / "stamp.json", {}).get("stamp") == stamp:
        return out
    if out.exists():
        shutil.rmtree(out)
    for s in ("train", "val"):
        (out / s / "images").mkdir(parents=True)
        (out / s / "labels").mkdir(parents=True)
    by_stem = {it["stem"]: it for it in (val_items or [])}
    seen = set()
    for split in ("train", "val"):
        idir = d["_base"] / d[split]
        for p in sorted(idir.iterdir()):
            if p.suffix.lower() not in IMG_EXT:
                continue
            if p.stem in seen:
                raise ValueError(f"the image name {p.stem} is in train and in validation")
            seen.add(p.stem)
            _link(p, out / "train" / "images" / p.name)
            lab = _labels_dir(idir) / f"{p.stem}.txt"
            dst = out / "train" / "labels" / f"{p.stem}.txt"
            if split == "val" and val_items is not None:
                if p.stem not in by_stem:
                    raise ValueError(f"the corrected validation labels have no entry for {p.stem}")
                dst.write_text(_label_text(by_stem[p.stem]))
            elif lab.exists():
                shutil.copy2(lab, dst)
    vdir = d["_base"] / d["val"]
    for p in sorted(q for q in vdir.iterdir() if q.suffix.lower() in IMG_EXT)[:n_val]:
        _link(p, out / "val" / "images" / p.name)
        src = out / "train" / "labels" / f"{p.stem}.txt"
        if src.exists():
            shutil.copy2(src, out / "val" / "labels" / src.name)
    names = d["names"]
    names = {int(k): v for k, v in names.items()} if isinstance(names, dict) else dict(enumerate(names))
    (out / "data.yaml").write_text("train: train/images\nval: val/images\n"
                                   f"nc: {len(names)}\nnames:\n" + "".join(f"  {k}: {v}\n" for k, v in sorted(names.items())))
    _write_json(out / "stamp.json", {"stamp": stamp})
    return out


# ----------------------------------------------------------------------------------------------- predictions
class _Boxes:
    def __init__(self, cls, conf, xyxy):
        self.cls, self.conf, self.xyxy = cls, conf, xyxy

    def __len__(self):
        return len(self.conf)


class _Result:
    def __init__(self, boxes):
        self.boxes = boxes


class RFAdapter:
    """An RF-DETR model behind the small part of the Ultralytics predict() interface that pgz_yolo.predict_raw uses:
    BGR images in, results with boxes.cls / .conf / .xyxy in the input image's pixels out."""

    def __init__(self, model):
        self.model = model

    def predict(self, imgs, conf=0.001, max_det=300, **kw):
        if not len(imgs):
            return []
        rgb = [np.ascontiguousarray(im[:, :, ::-1]) for im in imgs]
        dets = self.model.predict(rgb, threshold=float(conf))
        if not isinstance(dets, (list, tuple)):
            dets = [dets]
        out = []
        for d in dets:
            s = np.asarray(d.confidence, np.float32).reshape(-1)
            k = np.argsort(-s, kind="stable")[:max_det]
            out.append(_Result(_Boxes(np.asarray(d.class_id, np.float32).reshape(-1)[k], s[k],
                                      np.asarray(d.xyxy, np.float32).reshape(-1, 4)[k])))
        return out


def rf_predict_raw(model, items, resolution, windows, zoom=False, batch=8, log=print, **kw) -> dict:
    """RF-DETR's boxes on a split in pgz_yolo's cached format: glance and mirror image always; the zoom windows only
    when zoom=True (otherwise the windows are listed with no boxes, which the 'flip' view never reads)."""
    W_ = np.asarray(windows, float)
    raw = pgz.predict_raw(RFAdapter(model), items, resolution, None, W_ if zoom else np.zeros((0, 4)), flip=True,
                          batch=batch, log=log, **kw)
    raw["windows"] = W_
    raw["meta"].update({"detector": "rf-detr", "resolution": int(resolution), "zoom": bool(zoom)})
    return raw


# ----------------------------------------------------------------------------------------------- reliability alignment
def _iou(a, b) -> np.ndarray:
    """IoU of boxes a (n, 4) with boxes b (m, 4), x1 y1 x2 y2."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), axis=2)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / np.maximum(area(a)[:, None] + area(b)[None, :] - inter, 1e-9)


def tp_flags(raw, items, view="g", iou=0.5) -> tuple:
    """(cls, score, true) for the boxes of one view of a cached split: true = matched to an unmatched label of its
    class at IoU >= iou, strongest box first within the image (COCO's greedy order)."""
    if [it["stem"] for it in items] != list(raw["stems"]):
        raise ValueError("the items and the cached predictions list different images")
    per = pgz.per_image(raw)[view]
    C, S, T = [], [], []
    for d, it in zip(per, items):
        if not len(d):
            continue
        gt = np.asarray(it["boxes"], float).reshape(-1, 5)
        t = np.zeros(len(d), bool)
        for c in np.unique(d[:, 0]):
            idx = np.where(d[:, 0] == c)[0]
            idx = idx[np.argsort(-d[idx, 1], kind="stable")]
            g = gt[gt[:, 0] == c][:, 1:]
            if not len(g):
                continue
            M = _iou(d[idx, 2:6], g)
            used = np.zeros(len(g), bool)
            for r, j in enumerate(idx):
                cand = np.where(~used & (M[r] >= iou))[0]
                if len(cand):
                    used[cand[np.argmax(M[r, cand])]] = True
                    t[j] = True
        C.append(d[:, 0])
        S.append(d[:, 1])
        T.append(t)
    cat = lambda L, dt: np.concatenate(L).astype(dt) if L else np.zeros(0, dt)
    return cat(C, int), cat(S, float), cat(T, bool)


def _logit(s):
    s = np.clip(np.asarray(s, float), 1e-6, 1 - 1e-6)
    return np.log(s / (1 - s))


def _platt(z, y, iters=50, l2=1e-4) -> tuple:
    """Logistic regression of y on z (one feature and an intercept) by Newton's method."""
    X = np.c_[z, np.ones_like(z)]
    w = np.array([1.0, 0.0])
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(X @ w, -30, 30)))
        g = X.T @ (p - y) + l2 * w
        H = (X * (p * (1 - p))[:, None]).T @ X + l2 * np.eye(2)
        step = np.linalg.solve(H, g)
        w = w - step
        if np.abs(step).max() < 1e-8:
            break
    return float(w[0]), float(w[1])


def fit_calibration(raw, items, iou=0.5, min_true=20, view="g") -> dict:
    """Per class: p = sigmoid(a * logit(score) + b), fitted on one view of a cached validation split.
    A class with fewer than min_true true boxes, or a fit that is not increasing (a <= 0), keeps its scores."""
    c, s, t = tp_flags(raw, items, view, iou)
    params, info = {}, {}
    for k in sorted(set(c.tolist())):
        m = c == k
        n_true = int(t[m].sum())
        info[str(k)] = {"boxes": int(m.sum()), "true": n_true}
        if n_true < min_true or n_true == int(m.sum()):
            continue
        a, b = _platt(_logit(s[m]), t[m].astype(float))
        if a > 0:
            params[str(k)] = [a, b]
    return {"method": "platt", "iou": iou, "view": view, "params": params, "counts": info}


def apply_calibration(scores, cls, cal) -> np.ndarray:
    s = np.asarray(scores, float).copy()
    if not cal:
        return s
    cls = np.asarray(cls).astype(int)
    for k, (a, b) in cal["params"].items():
        m = cls == int(k)
        s[m] = 1.0 / (1.0 + np.exp(-(a * _logit(s[m]) + b)))
    return s


def calibrate_raw(raw, cal) -> dict:
    """A copy of a cached split with every box score aligned (glance, mirror and windows)."""
    out = {k: v for k, v in raw.items() if k != "_per"}
    for view, ci, si in (("g", 1, 2), ("f", 1, 2), ("w", 2, 3)):
        a = np.array(raw[view], np.float32, copy=True)
        if len(a):
            a[:, si] = apply_calibration(a[:, si], a[:, ci], cal).astype(np.float32)
        out[view] = a
    out["meta"] = {**raw.get("meta", {}), "calibrated": True}
    return out


def reliability(cls, score, true, bins=10) -> list:
    """Rows {class, bin, mean score, share true, boxes} for a reliability chart."""
    rows = []
    edges = np.linspace(0, 1, bins + 1)
    for k in sorted(set(np.asarray(cls).tolist())):
        m = cls == k
        b = np.clip(np.digitize(score[m], edges) - 1, 0, bins - 1)
        for j in range(bins):
            sel = b == j
            if sel.sum():
                rows.append({"class": int(k), "bin": j, "mean score": float(score[m][sel].mean()),
                             "share true": float(true[m][sel].mean()), "boxes": int(sel.sum())})
    return rows


def ece(cls, score, true, bins=10) -> float:
    """Expected calibration error (weighted mean |share true - mean score| over equal-width bins)."""
    r = reliability(cls, score, true, bins)
    n = sum(x["boxes"] for x in r)
    return float(sum(x["boxes"] * abs(x["share true"] - x["mean score"]) for x in r) / max(n, 1))


# ----------------------------------------------------------------------------------------------- committee search
def setting(base, members, calibrate=False, fusion="uniform") -> dict:
    """A HYDRA setting: a SPARC/STRATA committee setting plus whether the members' scores are aligned first."""
    return {"cfg": sp.sparc_cfg({**base, "members": list(members), "fusion": fusion}), "calibrate": bool(calibrate)}


def setting_key(s) -> str:
    return hashlib.sha1(f"{sp.cfg_key(s['cfg'])}|{int(bool(s['calibrate']))}".encode()).hexdigest()[:10]


def describe_setting(s) -> str:
    return sp.describe(s["cfg"]) + (" | aligned scores" if s["calibrate"] else "")


def search(score, base, new_member, tol=5e-4, log=print) -> tuple:
    """The committee search on validation. score(setting) -> {'score': ...} (cached by the caller).
    1. the reference (base committee), the new member alone, the base committee with aligned scores;
    2. base + new member x (raw / aligned scores) x (uniform / learned member weights);
    3. from the best of 2, drop one old member at a time while the score improves by more than tol.
    Returns (best setting, every setting tried in order)."""
    tried = []

    def s(members, cal, fusion):
        x = setting(base, members, cal, fusion)
        r = score(x)
        if setting_key(x) not in {setting_key(t) for t, _ in tried}:
            tried.append((x, r))
        return x, r["score"]

    old = list(base["members"])
    s(old, False, base.get("fusion", "uniform"))
    s([new_member], False, "uniform")
    s(old, True, "uniform")
    best, best_score = None, -1.0
    for cal in (False, True):
        for fusion in ("uniform", "global"):
            x, v = s(old + [new_member], cal, fusion)
            if v > best_score + 1e-12:
                best, best_score = x, v
    while True:
        mem = best["cfg"]["members"]
        drop = [m for m in mem if m != new_member]
        if len(mem) <= 2 or not drop:
            break
        trials = [s([m for m in mem if m != d], best["calibrate"], best["cfg"]["fusion"]) for d in drop]
        x, v = max(trials, key=lambda t: t[1])
        if v <= best_score + tol:
            break
        log(f"  dropping a member improves validation: {describe_setting(x)} ({v:.4f})")
        best, best_score = x, v
    top = max(tried, key=lambda t: (t[1]["score"], -len(t[0]["cfg"]["members"])))
    return top[0], tried

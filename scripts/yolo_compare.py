#!/usr/bin/env python3
"""Train lightweight YOLO models one after another and compare them, resumable across sessions.

Used by kaggle/YOLO_lightweight_comparison.ipynb, which carries this file. For each run (model + seed):
train (or resume) -> evaluate -> next run. Checkpoints are mirrored to a Hugging Face model repo, so a new session
(Run All) carries on where the last one stopped.

Pieces
  HubSync        mirror a run folder to a Hugging Face repo (every few minutes, in the background) and read it back
  run_status     what is left for a run: new, partial (resume), trained (evaluate), evaluated (done)
  fetch_run      bring the newest checkpoint of a run (local or hub) into the run folder
  train_run      train or resume one run; stops cleanly before the session limit so the checkpoint stays resumable
  evaluate_run   Ultralytics metrics, COCO size metrics (COCO areas and relative areas), size-wise recall at the
                 validation-chosen confidence, parameters, GFLOPs, latency
  summarise      one table for all evaluated runs

Size definitions
  COCO:     small < 32x32 px, medium < 96x96 px, large otherwise (areas in original-image pixels)
  relative: small < 1% of the image area, medium < 5%, large otherwise (the definition used in this project)
"""
import contextlib
import csv
import io
import json
import math
import os
import shutil
import threading
import time
from pathlib import Path

import numpy as np

COCO_AREAS = {"small": (0.0, 32.0 ** 2), "medium": (32.0 ** 2, 96.0 ** 2), "large": (96.0 ** 2, 1e10)}
REL_AREAS = {"small": (0.0, 0.01), "medium": (0.01, 0.05), "large": (0.05, 1e3)}
TRAIN_FILES = ("weights/last.pt", "weights/best.pt", "results.csv", "args.yaml", "resumes.json")


class SessionLimit(Exception):
    """Raised to stop training before the session ends; the last checkpoint stays resumable."""


# ----------------------------------------------------------------------------------------------- checkpoints
def checkpoint_state(ckpt: dict, epochs: int) -> str:
    """'resumable' for a checkpoint saved during training, 'finished' if training had ended (or it was stripped)."""
    e = ckpt.get("epoch", -1)
    if e is None or e < 0 or ckpt.get("optimizer") is None:
        return "finished"
    targs = ckpt.get("train_args") or {}
    if e + 1 >= int(targs.get("epochs") or epochs):
        return "finished"
    patience, best_epoch = targs.get("patience"), (ckpt.get("stopper") or {}).get("best_epoch")
    if patience and best_epoch is not None and (e + 1) - best_epoch >= patience:   # early stop (Ultralytics' rule)
        return "finished"
    return "resumable"


def load_ckpt(path):
    import torch
    try:
        return torch.load(str(path), map_location="cpu", weights_only=False)
    except Exception as e:   # a half-written file from a killed session
        print(f"cannot read {path}: {type(e).__name__}: {e}")
        return None


def ckpt_epoch(path) -> int:
    """Epochs completed in a checkpoint (-1 if unreadable; a finished, stripped checkpoint counts as 10**6)."""
    ck = load_ckpt(path) if Path(path).exists() else None
    if ck is None:
        return -1
    e = ck.get("epoch", -1)
    return 10 ** 6 if e is None or e < 0 else e + 1


def restore_results_csv(train_results: dict, path: Path) -> bool:
    """Rewrite results.csv (per-epoch log) from a checkpoint's train_results if the file is missing."""
    if path.exists() or not train_results:
        return False
    cols = list(train_results)
    n = len(train_results[cols[0]])
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for i in range(n):
            w.writerow(["%.6g" % v if isinstance(v, float) else v for v in (train_results[c][i] for c in cols)])
    return True


def read_results(path: Path) -> list:
    """Rows of results.csv, one per epoch (a repeated epoch, logged again after a resume, keeps its last row)."""
    if not Path(path).exists():
        return []
    with open(path, newline="") as fh:
        rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(fh)]
    by_epoch = {}
    for r in rows:
        by_epoch[int(float(r.get("epoch") or 0))] = r
    return [by_epoch[e] for e in sorted(by_epoch)]


def train_seconds(rows: list, resume_epochs=()) -> float:
    """Total training time. The `time` column counts from the start of each session, so it starts again after a
    resume; add up the sessions (a resume is known from resumes.json, or seen as time going down)."""
    total, prev = 0.0, 0.0
    for r in rows:
        e, t = int(float(r.get("epoch") or 0)), float(r.get("time") or 0)
        if e in resume_epochs or t < prev:
            total += prev
        prev = t
    return total + prev


# ----------------------------------------------------------------------------------------------- hub
class HubSync:
    """Mirror run folders to a Hugging Face repo: `<run>/weights/last.pt`, `<run>/results.csv`, `<run>/eval/...`.

    `push` stages a copy of the files (so training can overwrite them meanwhile) and uploads it, in a background
    thread unless block=True. `maybe_push` pushes at most every `every_min` minutes."""

    def __init__(self, api, repo: str, work: Path, every_min: float = 10.0, repo_type: str = "model", log=print):
        self.api, self.repo, self.repo_type, self.every, self.log = api, repo, repo_type, every_min, log
        self.stage_root = Path(work) / "_hub_stage"
        self.dl_root = Path(work) / "_hub_download"
        self.thread, self.last_push, self._files = None, 0.0, None

    def files(self, refresh=False) -> set:
        if self._files is None or refresh:
            try:
                self._files = set(self.api.list_repo_files(self.repo, repo_type=self.repo_type))
            except Exception as e:
                if "404" in str(e) or "Repository Not Found" in str(e) or type(e).__name__ == "RepositoryNotFoundError":
                    self._files = set()
                else:
                    raise
        return self._files

    def download(self, path_in_repo: str, dest: Path) -> Path | None:
        if path_in_repo not in self.files():
            return None
        for attempt in range(1, 5):
            try:
                p = self.api.hf_hub_download(self.repo, path_in_repo, repo_type=self.repo_type, local_dir=str(self.dl_root))
                break
            except Exception as e:
                if attempt == 4:
                    raise
                self.log(f"download of {path_in_repo} failed ({type(e).__name__}); retrying")
                time.sleep(10 * attempt)
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dest)
        return dest

    def _stage(self, run_dir: Path, run: str, files) -> Path:
        st = self.stage_root / run
        if st.exists():
            shutil.rmtree(st)
        n = 0
        for rel in files:
            for src in sorted(Path(run_dir).glob(rel)):
                if src.is_file():
                    dst = st / src.relative_to(run_dir)
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)
                    n += 1
        return st if n else None

    def _upload(self, st: Path, run: str, message: str):
        for attempt in range(1, 4):
            try:
                self.api.upload_folder(repo_id=self.repo, repo_type=self.repo_type, folder_path=str(st),
                                       path_in_repo=run, commit_message=message)
                if self._files is not None:
                    self._files |= {f"{run}/{p.relative_to(st).as_posix()}" for p in st.rglob("*") if p.is_file()}
                self.log(f"[hub] {message}")
                return True
            except Exception as e:
                self.log(f"[hub] upload failed (attempt {attempt}/3): {type(e).__name__}: {str(e)[:200]}")
                time.sleep(10 * attempt)
        return False

    def wait(self):
        if self.thread is not None and self.thread.is_alive():
            self.thread.join()

    def push(self, run_dir, run, files, message, block=False) -> bool:
        if block:
            self.wait()
        elif self.thread is not None and self.thread.is_alive():
            return False   # the previous upload is still running; the next push will carry the newer files
        st = self._stage(Path(run_dir), run, files)
        if st is None:
            return False
        self.last_push = time.time()
        if block:
            return self._upload(st, run, message)
        self.thread = threading.Thread(target=self._upload, args=(st, run, message), daemon=True)
        self.thread.start()
        return True

    def maybe_push(self, run_dir, run, files, message) -> bool:
        if time.time() - self.last_push < self.every * 60:
            return False
        return self.push(run_dir, run, files, message)


def run_status(run: str, run_dir: Path, hub_files: set) -> str:
    """'evaluated', 'trained', 'partial' or 'new' (local files or files on the hub)."""
    run_dir = Path(run_dir)
    if f"{run}/eval/metrics.json" in hub_files or (run_dir / "eval" / "metrics.json").exists():
        return "evaluated"
    if f"{run}/train_done.json" in hub_files or (run_dir / "train_done.json").exists():
        return "trained"
    if f"{run}/weights/last.pt" in hub_files or (run_dir / "weights" / "last.pt").exists():
        return "partial"
    return "new"


def fetch_run(sync: HubSync, run: str, run_dir: Path, status: str, log=print):
    """Make run_dir hold what the next step needs, taking the hub copy when it is newer than the local one."""
    run_dir = Path(run_dir)
    files = sync.files()
    if status == "evaluated":
        for rel in ("eval/metrics.json", "train_done.json"):
            if not (run_dir / rel).exists():
                sync.download(f"{run}/{rel}", run_dir / rel)
        return
    if status == "trained":
        for rel in ("weights/best.pt", "train_done.json", "results.csv", "args.yaml"):
            if not (run_dir / rel).exists():
                sync.download(f"{run}/{rel}", run_dir / rel)
        return
    if status == "partial" and f"{run}/weights/last.pt" in files:
        tmp = sync.dl_root / "_cmp" / run / "last.pt"
        sync.download(f"{run}/weights/last.pt", tmp)
        e_hub, e_loc = ckpt_epoch(tmp), ckpt_epoch(run_dir / "weights" / "last.pt")
        if e_hub > e_loc:
            log(f"{run}: hub checkpoint (epoch {e_hub}) is newer than the local one ({max(e_loc, 0)}); using it")
            (run_dir / "weights").mkdir(parents=True, exist_ok=True)
            shutil.copy2(tmp, run_dir / "weights" / "last.pt")
            for rel in ("weights/best.pt", "results.csv", "args.yaml", "resumes.json"):
                sync.download(f"{run}/{rel}", run_dir / rel)
        else:
            log(f"{run}: using the local checkpoint (epoch {e_loc})")


# ----------------------------------------------------------------------------------------------- training
def load_model(spec: str):
    """'yolo11n.pt', or 'yolo26n-p2.yaml:yolo26n.pt' (build from yaml, copy the matching pretrained weights)."""
    from ultralytics import YOLO
    if ":" in spec:
        y, w = spec.split(":", 1)
        return YOLO(y).load(w)
    return YOLO(spec)


def train_run(run: str, spec: str, cfg: dict, sync: HubSync, deadline: float | None = None, log=print) -> dict:
    """Train (or resume) one run. cfg: data, runs, epochs, imgsz, batch, workers, device, seed, patience, cache,
    min_minutes. Returns train_done info. Raises SessionLimit when the session is about to end."""
    import torch
    run_dir = Path(cfg["runs"]) / run
    last = run_dir / "weights" / "last.pt"
    if deadline and time.time() > deadline - 60 * cfg.get("min_minutes", 20):
        raise SessionLimit(f"less than {cfg.get('min_minutes', 20)} minutes left in this session; not starting {run}")
    resume = False
    if last.exists():
        ck = load_ckpt(last)
        if ck is not None:
            state = checkpoint_state(ck, cfg["epochs"])
            if restore_results_csv(ck.get("train_results") or {}, run_dir / "results.csv"):
                log(f"{run}: results.csv rebuilt from the checkpoint")
            log(f"{run}: checkpoint after epoch {ck.get('epoch', -1) + 1} is {state}")
            resume = state == "resumable"
            if resume:   # remember where this session's part of results.csv starts
                rj = run_dir / "resumes.json"
                starts = json.loads(rj.read_text()) if rj.exists() else []
                rj.write_text(json.dumps(sorted(set(starts) | {ck["epoch"] + 2})))
            if state == "finished" and (run_dir / "weights" / "best.pt").exists():
                return _finish(run, spec, cfg, sync, run_dir, log)
        del ck

    def on_save(trainer):
        sync.maybe_push(run_dir, run, TRAIN_FILES, f"{run}: epoch {trainer.epoch + 1}/{trainer.epochs}")

    def on_epoch_end(trainer):
        if deadline and not trainer.stop and time.time() + 1.5 * (trainer.epoch_time or 0) > deadline:
            sync.push(run_dir, run, TRAIN_FILES, f"{run}: epoch {trainer.epoch + 1} (session limit)", block=True)
            raise SessionLimit(f"{run}: stopped after epoch {trainer.epoch + 1} to stay inside the session limit")

    if resume:
        from ultralytics import YOLO
        model = YOLO(str(last))
        kw = dict(resume=True, data=cfg["data"], device=cfg["device"], workers=cfg["workers"], batch=cfg["batch"],
                  cache=cfg["cache"], save_dir=str(run_dir))
    else:
        model = load_model(spec)
        kw = dict(data=cfg["data"], epochs=cfg["epochs"], imgsz=cfg["imgsz"], batch=cfg["batch"], workers=cfg["workers"],
                  device=cfg["device"], seed=cfg["seed"], deterministic=True, patience=cfg["patience"],
                  cache=cfg["cache"], project=str(cfg["runs"]), name=run, exist_ok=True, plots=True)
        kw.update(cfg.get("extra_train_args") or {})
    model.add_callback("on_model_save", on_save)
    model.add_callback("on_fit_epoch_end", on_epoch_end)
    log(f"{run}: {'resuming' if resume else 'training'} ({spec})")
    try:
        model.train(**kw)
    except KeyboardInterrupt:   # stopped by hand: save what there is (a SessionLimit has saved already)
        sync.push(run_dir, run, TRAIN_FILES, f"{run}: saved at interruption", block=True)
        raise
    finally:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return _finish(run, spec, cfg, sync, run_dir, log)


def _finish(run, spec, cfg, sync, run_dir: Path, log) -> dict:
    rows = read_results(run_dir / "results.csv")
    rj = run_dir / "resumes.json"
    fit = [float(r.get("metrics/mAP50-95(B)", 0) or 0) for r in rows]   # best.pt is chosen by val mAP50-95
    best = int(np.argmax(fit)) if fit else -1
    info = {"run": run, "model": spec, "epochs_planned": cfg["epochs"], "epochs_run": len(rows),
            "best_epoch": best + 1 if best >= 0 else None,
            "best_val_mAP50": float(rows[best]["metrics/mAP50(B)"]) if best >= 0 else None,
            "best_val_mAP50_95": float(rows[best]["metrics/mAP50-95(B)"]) if best >= 0 else None,
            "train_hours": round(train_seconds(rows, set(json.loads(rj.read_text())) if rj.exists() else ()) / 3600, 3),
            "resumed_at_epochs": json.loads(rj.read_text()) if rj.exists() else [],
            "imgsz": cfg["imgsz"], "batch": cfg["batch"], "seed": cfg["seed"], "versions": versions()}
    (run_dir / "train_done.json").write_text(json.dumps(info, indent=1))
    sync.push(run_dir, run, TRAIN_FILES + ("train_done.json", "*.png", "*.jpg"), f"{run}: training finished", block=True)
    log(f"{run}: trained, {info['epochs_run']} epochs, best epoch {info['best_epoch']}")
    return info


def versions() -> dict:
    v = {}
    with contextlib.suppress(Exception):
        import ultralytics
        v["ultralytics"] = ultralytics.__version__
    with contextlib.suppress(Exception):
        import torch
        v["torch"] = torch.__version__
        v["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    return v


# ----------------------------------------------------------------------------------------------- evaluation data
def split_items(data_yaml: Path, split: str) -> list:
    """[{file, stem, W, H, boxes: [(cls, x1, y1, x2, y2) px]}] for a split of an Ultralytics data.yaml."""
    from PIL import Image
    data_yaml = Path(data_yaml)
    try:
        import yaml
        d = yaml.safe_load(open(data_yaml))
    except ImportError:
        d = dict(line.split(":", 1) for line in open(data_yaml) if ":" in line and not line.startswith(" "))
        d = {k.strip(): v.strip() for k, v in d.items()}
    base = Path(d.get("path") or data_yaml.parent)
    if not base.is_absolute():
        base = data_yaml.parent / base
    idir = base / d[split]
    items = []
    for p in sorted(idir.iterdir()):
        if p.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp"):
            continue
        with Image.open(p) as im:
            W, H = im.size
        lab = Path(str(p.parent).replace(f"{os.sep}images", f"{os.sep}labels")) / f"{p.stem}.txt"
        boxes = []
        if lab.exists():
            for line in lab.read_text().splitlines():
                v = line.split()
                if len(v) >= 5:
                    c, xc, yc, w, h = int(float(v[0])), *map(float, v[1:5])
                    boxes.append((c, (xc - w / 2) * W, (yc - h / 2) * H, (xc + w / 2) * W, (yc + h / 2) * H))
        items.append({"file": str(p), "stem": p.stem, "W": W, "H": H, "boxes": boxes})
    return items


def predict_items(model, items, imgsz, device, conf=0.001, iou=0.7, max_det=300, batch=16) -> dict:
    """stem -> [(cls, score, [x1, y1, x2, y2])] in original-image pixels."""
    out = {}
    for k in range(0, len(items), batch):
        chunk = items[k:k + batch]
        res = model.predict([it["file"] for it in chunk], conf=conf, iou=iou, imgsz=imgsz, max_det=max_det,
                            device=device, verbose=False, batch=len(chunk))
        for it, r in zip(chunk, res):
            b = r.boxes
            out[it["stem"]] = [(int(c), float(s), [float(x) for x in xy])
                               for c, s, xy in zip(b.cls.tolist(), b.conf.tolist(), b.xyxy.tolist())]
    return out


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def size_bins(box, W, H) -> dict:
    a = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
    coco = next(k for k, (lo, hi) in COCO_AREAS.items() if lo <= a < hi)
    rel = next(k for k, (lo, hi) in REL_AREAS.items() if lo <= a / (W * H) < hi)
    return {"coco": coco, "relative": rel}


def match(items, preds, iou_thr=0.5):
    """Greedy matching per image and class, highest score first (as in COCO/VOC). Because a detection's match
    never depends on lower-scored ones, the flags hold for every confidence threshold.
    Returns dets [(score, tp, gt_key)] and gts {gt_key: {cls, coco, relative}}."""
    dets, gts = [], {}
    for it in items:
        s = it["stem"]
        for j, (c, *b) in enumerate(it["boxes"]):
            gts[(s, j)] = {"cls": c, **size_bins(b, it["W"], it["H"])}
        for c in {p[0] for p in preds.get(s, [])}:
            g = [(j, b) for j, (gc, *b) in enumerate(it["boxes"]) if gc == c]
            used = set()
            for score, box in sorted(((p[1], p[2]) for p in preds[s] if p[0] == c), key=lambda t: -t[0]):
                best, bj = iou_thr, None
                for j, gb in g:
                    if j not in used:
                        v = _iou(box, gb)
                        if v >= best:
                            best, bj = v, j
                if bj is None:
                    dets.append((score, False, None))
                else:
                    used.add(bj)
                    dets.append((score, True, (s, bj)))
    return dets, gts


def best_f1_threshold(dets, n_gt) -> tuple:
    """Confidence that maximises F1 (computed on validation), and that F1."""
    if not dets or not n_gt:
        return 0.25, 0.0
    d = sorted(dets, key=lambda t: -t[0])
    tp = np.cumsum([x[1] for x in d])
    n = np.arange(1, len(d) + 1)
    p, r = tp / n, tp / n_gt
    f1 = 2 * p * r / np.maximum(p + r, 1e-12)
    i = int(np.argmax(f1))
    return float(d[i][0]), float(f1[i])


def at_threshold(dets, gts, t, names) -> dict:
    """Precision, recall, F1 at confidence t, and recall per class and per size bin."""
    kept = [x for x in dets if x[0] >= t]
    tp = sum(1 for x in kept if x[1])
    hit = {x[2] for x in kept if x[1]}
    n_gt = len(gts)
    p = tp / len(kept) if kept else 0.0
    r = tp / n_gt if n_gt else 0.0
    out = {"conf": t, "TP": tp, "FP": len(kept) - tp, "FN": n_gt - tp, "P": p, "R": r,
           "F1": 2 * p * r / (p + r) if p + r else 0.0}
    for scheme in ("coco", "relative"):
        for b in ("small", "medium", "large"):
            keys = [k for k, g in gts.items() if g[scheme] == b]
            out[f"recall_{scheme}_{b}"] = sum(k in hit for k in keys) / len(keys) if keys else float("nan")
            out[f"n_{scheme}_{b}"] = len(keys)
            out[f"detected_{scheme}_{b}"] = sum(k in hit for k in keys)
    for c, n in names.items():
        keys = [k for k, g in gts.items() if g["cls"] == c]
        out[f"recall_{n}"] = sum(k in hit for k in keys) / len(keys) if keys else float("nan")
    return out


def coco_size_metrics(items, preds, names) -> dict:
    """pycocotools AP / AP50 / AP75 / AR100 for all, small, medium and large objects, overall and per class,
    with COCO areas and with relative areas (share of the image)."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    ids = {it["stem"]: i + 1 for i, it in enumerate(items)}
    images = [{"id": ids[it["stem"]], "width": it["W"], "height": it["H"], "file_name": Path(it["file"]).name} for it in items]
    anns, k = [], 0
    for it in items:
        for c, x1, y1, x2, y2 in it["boxes"]:
            k += 1
            anns.append({"id": k, "image_id": ids[it["stem"]], "category_id": c + 1, "bbox": [x1, y1, x2 - x1, y2 - y1],
                         "area": (x2 - x1) * (y2 - y1), "iscrowd": 0})
    gt = COCO()
    gt.dataset = {"images": images, "annotations": anns, "categories": [{"id": c + 1, "name": n} for c, n in names.items()]}
    with contextlib.redirect_stdout(io.StringIO()):
        gt.createIndex()
    dets = [{"image_id": ids[s], "category_id": c + 1, "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]], "score": sc}
            for s, P in preds.items() if s in ids for c, sc, b in P]
    areas = sorted({it["W"] * it["H"] for it in items})
    img_area = float(np.median([it["W"] * it["H"] for it in items])) if items else 1.0
    schemes = {"coco": COCO_AREAS,
               "relative": {k: (lo * img_area, hi * img_area) for k, (lo, hi) in REL_AREAS.items()}}
    out = {"note": "relative areas use one image size" if len(areas) == 1 else
           f"images differ in size; relative areas use the median image area {img_area:.0f} px^2"}
    for scheme, rng in schemes.items():
        res = {}
        n_gt = {lbl: sum(1 for a in anns if lo <= a["area"] < hi) for lbl, (lo, hi) in [("all", (0, 1e18))] + list(rng.items())}
        if not dets or not anns:
            for lbl in ["all", *rng]:
                res[lbl] = {"AP": 0.0, "AP50": 0.0, "AP75": 0.0, "AR100": 0.0, "n_gt": n_gt[lbl], "per_class": {}}
            out[scheme] = res
            continue
        with contextlib.redirect_stdout(io.StringIO()):
            dt = gt.loadRes(dets)
            E = COCOeval(gt, dt, "bbox")
            E.params.areaRng = [[0.0, 1e18]] + [list(v) for v in rng.values()]
            E.params.areaRngLbl = ["all", *rng]
            E.evaluate()
            E.accumulate()
        prec, rec = E.eval["precision"], E.eval["recall"]   # [T, R, K, A, M], [T, K, A, M]

        def ap(a, t=None, k=None):
            p = prec[slice(None) if t is None else t, :, slice(None) if k is None else k, a, -1]
            p = p[p > -1]
            return float(p.mean()) if p.size else float("nan")

        for a, lbl in enumerate(E.params.areaRngLbl):
            r = rec[:, :, a, -1]
            r = r[r > -1]
            res[lbl] = {"AP": ap(a), "AP50": ap(a, t=0), "AP75": ap(a, t=5), "AR100": float(r.mean()) if r.size else float("nan"),
                        "n_gt": n_gt[lbl],
                        "per_class": {n: {"AP": ap(a, k=ki), "AP50": ap(a, t=0, k=ki)} for ki, n in enumerate(names.values())}}
        out[scheme] = res
    return out


# ----------------------------------------------------------------------------------------------- efficiency
def efficiency(weights: Path, imgsz: int, device, sample_files, n_gpu=200, n_cpu=30) -> dict:
    """Fused parameters and GFLOPs at imgsz, file size, and per-image latency at batch 1 (Ultralytics predict,
    conf 0.25): GPU FP32, GPU FP16 and CPU FP32. Each latency is the median over the timed images."""
    import torch
    from ultralytics import YOLO
    from ultralytics.utils.torch_utils import get_flops
    m = YOLO(str(weights))
    net = m.model.fuse(verbose=False) if hasattr(m.model, "fuse") else m.model
    out = {"params_M": sum(p.numel() for p in net.parameters()) / 1e6, "GFLOPs": float(get_flops(net, imgsz)),
           "weights_MB": Path(weights).stat().st_size / 1e6, "imgsz": imgsz}
    runs = []
    if torch.cuda.is_available() and str(device) != "cpu":
        runs += [("gpu_fp32", device, False, n_gpu), ("gpu_fp16", device, True, n_gpu)]
    runs.append(("cpu_fp32", "cpu", False, n_cpu))
    for tag, dev, half, n in runs:
        if not n:
            continue
        mm = YOLO(str(weights))
        files = [sample_files[i % len(sample_files)] for i in range(n + 10)]
        sp = []
        for i, f in enumerate(files):
            r = mm.predict(f, imgsz=imgsz, conf=0.25, device=dev, half=half, verbose=False)[0]
            if i >= 10:   # warm-up
                sp.append(r.speed)
        med = {k: float(np.median([s[k] for s in sp])) for k in ("preprocess", "inference", "postprocess")}
        out[f"{tag}_inference_ms"] = med["inference"]
        out[f"{tag}_total_ms"] = sum(med.values())
        out[f"{tag}_fps"] = 1000.0 / max(1e-9, sum(med.values()))
        del mm
    if torch.cuda.is_available():
        out["device"] = torch.cuda.get_device_name(0)
        torch.cuda.empty_cache()
    return out


def evaluate_run(run: str, cfg: dict, sync: HubSync, log=print) -> dict:
    """Everything for one trained run; writes <run>/eval/metrics.json and pushes eval/ to the hub."""
    from ultralytics import YOLO
    run_dir = Path(cfg["runs"]) / run
    best = run_dir / "weights" / "best.pt"
    ev = run_dir / "eval"
    ev.mkdir(parents=True, exist_ok=True)
    m = YOLO(str(best))
    names = {int(k): v for k, v in m.names.items()}
    res = {"run": run, "names": names, "train": json.loads((run_dir / "train_done.json").read_text())
           if (run_dir / "train_done.json").exists() else {}}
    items = {s: split_items(cfg["data"], s) for s in ("val", "test")}
    preds = {}
    for split in ("val", "test"):
        r = m.val(data=str(cfg["data"]), split=split, imgsz=cfg["imgsz"], batch=cfg.get("eval_batch", 16), conf=0.001,
                  iou=0.7, device=cfg["device"], plots=True, project=str(ev), name=split, exist_ok=True, verbose=False)
        b = r.box
        res[split] = {"ultralytics": {"P": float(b.mp), "R": float(b.mr), "mAP50": float(b.map50), "mAP75": float(b.map75),
                                      "mAP50_95": float(b.map), "speed_ms": {k: float(v) for k, v in r.speed.items()},
                                      "per_class": {names[int(c)]: {"P": float(b.p[j]), "R": float(b.r[j]),
                                                                    "AP50": float(b.ap50[j]), "AP50_95": float(b.ap[j])}
                                                    for j, c in enumerate(b.ap_class_index)}}}
        preds[split] = predict_items(m, items[split], cfg["imgsz"], cfg["device"])
        res[split]["coco"] = coco_size_metrics(items[split], preds[split], names)
    dv, gv = match(items["val"], preds["val"])
    t, f1 = best_f1_threshold(dv, len(gv))
    res["conf_threshold"] = {"value": t, "chosen_on": "val", "val_F1": f1}
    for split in ("val", "test"):
        d, g = (dv, gv) if split == "val" else match(items["test"], preds["test"])
        res[split]["at_conf"] = at_threshold(d, g, t, names)
        res[split]["at_conf_0.25"] = at_threshold(d, g, 0.25, names)
    res["efficiency"] = efficiency(best, cfg["imgsz"], cfg["device"], [it["file"] for it in items["test"]],
                                   cfg.get("latency_gpu_images", 200), cfg.get("latency_cpu_images", 30))
    res["versions"] = versions()
    (ev / "metrics.json").write_text(json.dumps(res, indent=1, default=float))
    sync.push(run_dir, run, ("eval/metrics.json", "eval/*/*.png", "eval/*/*.jpg"), f"{run}: evaluated", block=True)
    log(f"{run}: evaluated")
    return res


# ----------------------------------------------------------------------------------------------- summary
def summary_row(m: dict) -> dict:
    """One flat row per evaluated run (test split unless the column says val)."""
    T, V = m["test"], m["val"]
    u, c, cr = T["ultralytics"], T["coco"]["coco"], T["coco"]["relative"]
    e, a = m.get("efficiency", {}), T["at_conf"]
    name, _, seed = m["run"].rpartition("_s")
    row = {"run": m["run"], "name": name or m["run"], "seed": seed, "model": (m.get("train") or {}).get("model", m["run"]),
           "params_M": e.get("params_M"), "GFLOPs": e.get("GFLOPs"), "weights_MB": e.get("weights_MB"),
           "gpu_fp16_ms": e.get("gpu_fp16_total_ms"), "gpu_fp32_ms": e.get("gpu_fp32_total_ms"), "cpu_ms": e.get("cpu_fp32_total_ms"),
           "val_mAP50_95": V["ultralytics"]["mAP50_95"], "val_mAP50": V["ultralytics"]["mAP50"],
           "val_AP_rel_small": V["coco"]["relative"]["small"]["AP"],
           "P": u["P"], "R": u["R"], "mAP50": u["mAP50"], "mAP75": u["mAP75"], "mAP50_95": u["mAP50_95"],
           "F1@conf": a["F1"], "conf": m["conf_threshold"]["value"]}
    for n in m["names"].values():
        pc = u["per_class"].get(n, {})
        row[f"AP50_{n}"], row[f"AP50_95_{n}"] = pc.get("AP50"), pc.get("AP50_95")
    for scheme, tag in ((c, "coco"), (cr, "rel")):
        for b in ("small", "medium", "large"):
            row[f"AP_{tag}_{b}"] = scheme[b]["AP"]
            row[f"AP50_{tag}_{b}"] = scheme[b]["AP50"]
        row[f"AR100_{tag}_small"] = scheme["small"]["AR100"]
    for tag in ("coco", "relative"):
        row[f"recall@conf_{tag}_small"] = a[f"recall_{tag}_small"]
        row[f"detected_{tag}_small"] = f"{a[f'detected_{tag}_small']}/{a[f'n_{tag}_small']}"
    tr = m.get("train") or {}
    row.update({"epochs_run": tr.get("epochs_run"), "best_epoch": tr.get("best_epoch"), "train_hours": tr.get("train_hours")})
    return row

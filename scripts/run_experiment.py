#!/usr/bin/env python3
"""
Train + evaluate one LiNT-YOLO experiment cell (architecture x assigner x seed).

Example (Kaggle, 1 or 2 GPUs):
    python scripts/run_experiment.py --data /kaggle/working/RDD_clean/data.yaml \
        --arch lint --assign ntta --seed 0 --epochs 150 --imgsz 640 --batch 32 --device 0

Writes  <project>/<name>/  (Ultralytics run folder, weights, curves)
        <project>/<name>/lint_eval_test.json  (stratified metrics, failure taxonomy)
and appends one row to <project>/results.csv.

Every cell uses the same pretrained weights, data, schedule and seed list, so
rows differ only in the component under test.

--resume-from <run>/weights/last.pt continues a run that a stopped session cut off (the checkpoint keeps the
optimizer, EMA, early-stopping state and the per-epoch log); if that checkpoint is already the end of training
(last epoch or early stop), training is skipped and only the evaluation runs.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
os.environ["PYTHONPATH"] = str(REPO) + os.pathsep + os.environ.get("PYTHONPATH", "")  # DDP child processes


def checkpoint_state(ckpt: dict, epochs: int) -> str:
    """'resumable' for a checkpoint saved during training, 'finished' if training had ended (or it was stripped)."""
    e = ckpt.get("epoch", -1)
    if e is None or e < 0 or ckpt.get("optimizer") is None:
        return "finished"
    targs = ckpt.get("train_args") or {}
    if e + 1 >= int(targs.get("epochs") or epochs):
        return "finished"
    patience, best_epoch = targs.get("patience"), (ckpt.get("stopper") or {}).get("best_epoch")
    if patience and best_epoch is not None and (e + 1) - best_epoch >= patience:  # early stop (Ultralytics' rule)
        return "finished"
    return "resumable"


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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--arch", default="lint", help="yolo11 | dlrb | dlrb_plain | dlrb_acnet | sdi | lint | lint_plus")
    ap.add_argument("--assign", default="ntta",
                    help="tal | iou | ntta | ntta_iso | nwd | inner | nctal | ntta_sel | ntta_nc")
    ap.add_argument("--tau-s", type=float, default=None)
    ap.add_argument("--tau-l", type=float, default=None)
    ap.add_argument("--m0", type=float, default=None)
    ap.add_argument("--nwd-c", type=float, default=None)
    ap.add_argument("--nc-power", type=float, default=None, help="strength of the noise calibration (0..1)")
    ap.add_argument("--distill-model", default=None,
                    help="trained teacher checkpoint (same classes/strides), e.g. a YOLO11m trained on this data")
    ap.add_argument("--dis", type=float, default=None, help="distillation loss weight (Ultralytics default 6.0)")
    ap.add_argument("--cls-pw", type=float, default=None,
                    help="class weighting power, 0 = off, 0.5 = sqrt inverse frequency (helps rare D10)")
    ap.add_argument("--weights", default="yolo11n.pt", help="pretrained YOLO11 checkpoint (n or s)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--patience", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="0", help="'0', '0,1' (DDP) or 'cpu'")
    ap.add_argument("--project", default="runs_lint")
    ap.add_argument("--name", default=None)
    ap.add_argument("--test-split", default="test")
    ap.add_argument("--val-split", default="val")
    ap.add_argument("--nms-iou", type=float, default=0.5,
                    help="NMS IoU for ALL evaluation (Ultralytics val and stratified eval); 0.5 removes duplicates")
    ap.add_argument("--skip-train", action="store_true", help="only (re-)evaluate an existing run")
    ap.add_argument("--extra", default="{}", help="JSON dict of extra Ultralytics train() arguments")
    ap.add_argument("--resume-from", default=None,
                    help="last.pt of this run left by a stopped session: continue training from it")
    a = ap.parse_args()

    import ultralytics
    from ultralytics import YOLO

    from lint_yolo.model import ENV_KEY, make_cfg
    from lint_yolo.train import LiNTTrainer

    cfg = make_cfg(a.arch, a.assign, tau_s=a.tau_s, tau_l=a.tau_l, m0=a.m0, nwd_c=a.nwd_c, nc_power=a.nc_power)
    os.environ[ENV_KEY] = json.dumps(cfg)
    base = Path(a.weights).stem
    tag = ("" if base == "yolo11n" else f"_{base}") + ("_kd" if a.distill_model else "") + \
        (f"_pw{a.cls_pw:g}" if a.cls_pw else "") + (f"_ncp{a.nc_power:g}" if a.nc_power is not None else "")
    name = a.name or f"{a.arch}__{a.assign}{tag}__s{a.seed}__{a.imgsz}"
    run_dir = Path(a.project) / name
    t0 = time.time()
    resumed = False
    if not a.skip_train and a.resume_from and Path(a.resume_from).exists():
        import torch

        ck = torch.load(a.resume_from, map_location="cpu", weights_only=False)
        state = checkpoint_state(ck, a.epochs)
        if restore_results_csv(ck.get("train_results") or {}, run_dir / "results.csv"):
            print(f"results.csv restored from {a.resume_from}")
        print(f"{name}: checkpoint at epoch {ck.get('epoch', -1) + 1} is {state}")
        del ck
        resumed = True
        if state == "finished":
            assert (run_dir / "weights" / "best.pt").exists(), f"training of {name} ended, but best.pt is missing"
            a.skip_train = True
        else:
            kw = dict(resume=True, data=a.data, device=a.device, workers=a.workers, batch=a.batch, save_dir=str(run_dir))
            if a.distill_model:
                kw["distill_model"] = a.distill_model   # the teacher may sit at another path in a new session
            YOLO(a.resume_from).train(trainer=LiNTTrainer, **kw)
            a.skip_train = True
    if not a.skip_train:
        model = YOLO(a.weights)
        kw = dict(data=a.data, epochs=a.epochs, patience=a.patience, imgsz=a.imgsz, batch=a.batch,
                  workers=a.workers, device=a.device, seed=a.seed, deterministic=True, project=a.project,
                  name=name, exist_ok=True, plots=True)
        if a.distill_model:
            kw["distill_model"] = a.distill_model
        if a.dis is not None:
            kw["dis"] = a.dis
        if a.cls_pw is not None:
            kw["cls_pw"] = a.cls_pw
        kw.update(json.loads(a.extra))  # --extra overrides the defaults above
        model.train(trainer=LiNTTrainer, **kw)
    train_h = (time.time() - t0) / 3600
    best = run_dir / "weights" / "best.pt"

    # 1) official Ultralytics test metrics (headline numbers)
    m = YOLO(str(best))
    r = m.val(data=a.data, split=a.test_split, imgsz=a.imgsz, batch=16, device=a.device.split(",")[0], iou=a.nms_iou,
              project=a.project, name=f"{name}_val_{a.test_split}", exist_ok=True, plots=True)
    names = r.names
    row = {"run": name, "arch": a.arch, "assign": a.assign, "seed": a.seed, "imgsz": a.imgsz,
           "tau_s": cfg["assign"]["tau_s"], "tau_l": cfg["assign"]["tau_l"], "m0": cfg["assign"]["m0"],
           "nc_power": cfg["assign"]["nc_power"], "nms_iou": a.nms_iou, "teacher": Path(a.distill_model).name if a.distill_model else "",
           "dis": a.dis, "cls_pw": a.cls_pw or 0.0, "base_weights": Path(a.weights).name,
           "P": r.box.mp, "R": r.box.mr, "mAP50": r.box.map50, "mAP50_95": r.box.map,
           "train_hours": round(train_h, 2), "data": Path(a.data).resolve().parent.name,
           "epochs": a.epochs, "resumed": resumed, "extra": a.extra if a.extra != "{}" else "", "ultralytics": ultralytics.__version__}
    # best validation scores during training (used to SELECT components; test is only reported)
    try:
        import pandas as pd

        rc = pd.read_csv(run_dir / "results.csv")
        rc.columns = [c.strip() for c in rc.columns]
        row["val_mAP50_best"] = float(rc["metrics/mAP50(B)"].max())
        row["val_mAP50_95_best"] = float(rc["metrics/mAP50-95(B)"].max())
    except Exception:
        row["val_mAP50_best"] = row["val_mAP50_95_best"] = None
    for i, c in enumerate(r.box.ap_class_index):
        row[f"AP50_{names[int(c)].split('_')[0]}"] = r.box.ap50[i]

    # 2) stratified evaluation, threshold chosen on validation
    from lint_yolo import evaluate as ev

    ns = argparse.Namespace(weights=str(best), data=a.data, split=a.test_split, val_split=a.val_split, nms_iou=a.nms_iou,
                            conf_op=0.25, imgsz=a.imgsz, batch=16, device=a.device.split(",")[0], half=False,
                            out=str(run_dir / f"lint_eval_{a.test_split}.json"))
    ev.cmd_run(ns)
    res = json.loads(Path(ns.out).read_text())
    for st, key in (("relative", "rel"), ("elongation", "elong"), ("coco", "coco")):
        for lab, v in res[f"ap_{st}"].items():
            if lab != "all":
                row[f"AP50_{key}_{lab}"] = v["AP50"]
                row[f"AP50_95_{key}_{lab}"] = v["AP50_95"]
    tax = res["failure_taxonomy_relative"].get("small", {})
    n_small = sum(tax.values()) or 1
    row.update({"op_threshold": res["operating_threshold"], "F1_at_op": res["test_at_threshold"]["f1"],
                "small_detected": tax.get("detected", 0), "small_low_conf": tax.get("low_conf", 0),
                "small_mislocalised": tax.get("mislocalised", 0), "small_missed": tax.get("missed", 0),
                "small_lowconf_share": tax.get("low_conf", 0) / n_small})

    # 3) efficiency (fused, deployment form)
    from ultralytics.utils.torch_utils import get_flops

    fm = YOLO(str(best)).model.fuse(verbose=False)
    row["params_M"] = sum(p.numel() for p in fm.parameters()) / 1e6
    row["GFLOPs"] = get_flops(fm, a.imgsz)

    row = {k: (float(v) if hasattr(v, "item") else v) for k, v in row.items()}
    with open(Path(a.project) / "results.jsonl", "a") as fh:  # robust log; aggregate with scripts/aggregate.py
        fh.write(json.dumps(row) + "\n")
    out = Path(a.project) / "results.csv"
    new = not out.exists()
    with open(out, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row), extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)
    print(json.dumps(row, indent=2, default=float))


if __name__ == "__main__":
    main()

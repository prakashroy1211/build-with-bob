#!/usr/bin/env python3
"""
RF-DETR on the same RDD2022-India split, scored with the same evaluator as LiNT-YOLO.

RF-DETR (Roboflow, arXiv 2511.09554) is a real-time DETR with a DINOv2 backbone. It is a fair, strong
transformer baseline for the paper and a candidate *teacher*, but it is not a nano model: Nano/Small/Medium
have 30.5 / 32.1 / 33.7 M parameters (YOLO11n: 2.6 M) and default to 384 / 512 / 576 px inputs with a single
stride-16 feature map, which is a handicap for small damage. Train at a resolution close to the native 720 px
(a multiple of 32, e.g. 704 or 736) when small objects matter, and report params and T4 latency next to mAP.

    pip install "rfdetr[train,loggers]"
    python scripts/rfdetr_baseline.py train --data /kaggle/working/RDD_clean/data.yaml --variant small \
        --resolution 704 --epochs 60 --batch 8 --grad-accum 2 --out runs_rfdetr/small_704
    python scripts/rfdetr_baseline.py eval --checkpoint runs_rfdetr/small_704/checkpoint_best_total.pth \
        --data /kaggle/working/RDD_clean/data.yaml --resolution 704 --out runs_rfdetr/small_704/eval_test.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from lint_yolo import evaluate as ev  # noqa: E402

VARIANTS = {"nano": "RFDETRNano", "small": "RFDETRSmall", "medium": "RFDETRMedium", "base": "RFDETRBase"}


def cmd_train(a):
    import rfdetr

    model = getattr(rfdetr, VARIANTS[a.variant])()
    root = str(Path(a.data).resolve().parent)  # folder that holds data.yaml and train/ val/ test/
    kw = dict(dataset_dir=root, dataset_file="yolo", epochs=a.epochs, batch_size=a.batch,
              grad_accum_steps=a.grad_accum, lr=a.lr, output_dir=a.out, seed=a.seed,
              early_stopping=True, early_stopping_patience=a.patience)
    if a.resolution:
        kw["resolution"] = a.resolution
    t0 = time.time()
    model.train(**kw)
    Path(a.out, "train_time_hours.txt").write_text(f"{(time.time() - t0) / 3600:.2f}\n")


def predict(model, images, resolution, batch=8):
    from PIL import Image

    dets = []
    for i in range(0, len(images), batch):
        ims = [Image.open(p).convert("RGB") for p in images[i:i + batch]]
        kw = {"threshold": 0.001, "include_source_image": False}
        if resolution:
            kw["shape"] = (resolution, resolution)
        out = model.predict(ims, **kw)
        out = out if isinstance(out, list) else [out]
        for j, d in enumerate(out):
            for (x1, y1, x2, y2), s, c in zip(d.xyxy, d.confidence, d.class_id):
                dets.append({"image_id": i + j, "category_id": int(c), "bbox": [float(x1), float(y1),
                             float(x2 - x1), float(y2 - y1)], "score": float(s)})
    return dets


def cmd_eval(a):
    import torch
    from rfdetr.detr import RFDETR

    model = RFDETR.from_checkpoint(a.checkpoint)
    data = ev.read_yaml(a.data)
    names = data["names"]
    res = {"checkpoint": a.checkpoint, "resolution": a.resolution}
    vimgs, timgs = ev.split_images(data, "val"), ev.split_images(data, a.split)
    vgt, tgt = ev.build_coco_gt(vimgs, names, a.imgsz_bins), ev.build_coco_gt(timgs, names, a.imgsz_bins)
    vdet = predict(model, vimgs, a.resolution)
    res["val_operating_point"] = ev.best_f1_threshold(vgt, vdet)
    thr = res["val_operating_point"]["threshold"]
    t0 = time.time()
    dets = predict(model, timgs, a.resolution)
    res["seconds_per_image_python_loop"] = (time.time() - t0) / max(len(timgs), 1)
    for st in ev.STRATA:
        E, labels = ev.coco_eval(tgt, dets, st, a.imgsz_bins)
        res[f"ap_{st}"] = ev.summarise(E, labels, names)
    res["operating_threshold"] = thr
    res["test_at_threshold"] = ev.best_f1_threshold(tgt, [d for d in dets if d["score"] >= thr])
    res["failure_taxonomy_relative"] = ev.failure_taxonomy(tgt, dets, thr, "relative")
    try:
        net = model.model.model
        res["params_M"] = sum(p.numel() for p in net.parameters()) / 1e6
    except Exception:
        res["params_M"] = None
    res.update({"split": a.split, "weights": a.checkpoint, "imgsz": a.imgsz_bins, "n_images": len(timgs),
                "n_gt": len(tgt["annotations"]), "n_dets": len(dets)})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    Path(str(a.out).replace(".json", "_dets.json")).write_text(json.dumps({"gt": tgt, "dets": dets}))
    ev.print_report(res)
    print("params (M):", res["params_M"], "| GPU available:", torch.cuda.is_available())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True, help="YOLO data.yaml of the cleaned dataset")
    t.add_argument("--variant", default="small", choices=list(VARIANTS))
    t.add_argument("--resolution", type=int, default=None, help="multiple of 32 for nano/small/medium (e.g. 704)")
    t.add_argument("--epochs", type=int, default=60)
    t.add_argument("--batch", type=int, default=8)
    t.add_argument("--grad-accum", type=int, default=2)
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--patience", type=int, default=15)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--out", required=True)
    t.set_defaults(fn=cmd_train)
    e = sub.add_parser("eval")
    e.add_argument("--checkpoint", required=True)
    e.add_argument("--data", required=True)
    e.add_argument("--split", default="test")
    e.add_argument("--resolution", type=int, default=None)
    e.add_argument("--imgsz-bins", type=int, default=640, help="input size used for the COCO-absolute size bins")
    e.add_argument("--out", required=True)
    e.set_defaults(fn=cmd_eval)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()

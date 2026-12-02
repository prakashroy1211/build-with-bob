#!/usr/bin/env python3
"""
Where does precision go?  Error analysis and inference-only fixes for trained checkpoints.

1) predict : run a checkpoint once on a split with a very permissive NMS (IoU 0.95, conf 0.001, 1000 boxes)
             and cache the raw boxes, so NMS variants can be studied offline without re-running the model.
2) analyse : for each cached prediction file (and optional ensembles), apply NMS variants, compute COCO
             mAP50 / mAP50-95 (all classes and without D10), pick the best-F1 operating threshold on VAL,
             apply it to TEST, and break every test false positive down into:
               duplicate       - same-class GT already matched (IoU >= 0.5)
               class_confusion - IoU >= 0.5 with a GT of another class
               localisation    - same-class GT with 0.1 <= IoU < 0.5
               bg_image        - image has no damage at all
               bg_positive     - image has damage, but this box overlaps none (IoU < 0.1)
             plus where false positives sit (bottom 15 % of the image = vehicle bonnet zone).

    python scripts/analyze_errors.py predict --weights best.pt --data data.yaml --split test --out preds/m_test.json
    python scripts/analyze_errors.py analyse --data data.yaml --preds preds/ --out analysis.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from lint_yolo import evaluate as ev  # noqa: E402


# --------------------------------------------------------------------------- #
def cmd_predict(a):
    from ultralytics import YOLO

    data = ev.read_yaml(a.data)
    imgs = ev.split_images(data, a.split)
    model = YOLO(a.weights)
    rows = []
    for i in range(0, len(imgs), a.batch):
        chunk = [str(p) for p in imgs[i:i + a.batch]]
        for j, r in enumerate(model.predict(chunk, imgsz=a.imgsz, conf=0.001, iou=0.95, max_det=1000,
                                            augment=a.augment, device=a.device, verbose=False)):
            b = r.boxes
            for (x1, y1, x2, y2), s, c in zip(b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy()):
                rows.append([i + j, int(c), round(float(x1), 2), round(float(y1), 2), round(float(x2), 2),
                             round(float(y2), 2), round(float(s), 5)])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"weights": a.weights, "split": a.split, "imgsz": a.imgsz,
                                       "augment": a.augment, "n_images": len(imgs), "boxes": rows}))
    print(f"[predict] {len(rows)} raw boxes on {len(imgs)} images -> {a.out}")


# --------------------------------------------------------------------------- #
def nms(rows: np.ndarray, iou: float, agnostic: bool, max_det: int = 300) -> np.ndarray:
    """rows: (N,7) [img, cls, x1, y1, x2, y2, score] -> rows kept (per image)."""
    import torch
    from torchvision.ops import batched_nms

    out = []
    for img in np.unique(rows[:, 0]):
        r = rows[rows[:, 0] == img]
        b = torch.tensor(r[:, 2:6], dtype=torch.float32)
        s = torch.tensor(r[:, 6], dtype=torch.float32)
        idx = torch.zeros(len(r), dtype=torch.int64) if agnostic else torch.tensor(r[:, 1], dtype=torch.int64)
        keep = batched_nms(b, s, idx, iou)[:max_det].numpy()
        out.append(r[keep])
    return np.concatenate(out) if out else rows[:0]


def wbf(row_sets: list[np.ndarray], iou: float = 0.55, skip: float = 0.001) -> np.ndarray:
    """Weighted boxes fusion of several models' post-NMS boxes (same images), per image and class."""
    allr = np.concatenate([np.c_[r, np.full(len(r), m)] for m, r in enumerate(row_sets)])
    allr = allr[allr[:, 6] >= skip]
    n_models = len(row_sets)
    fused = []
    for img in np.unique(allr[:, 0]):
        ri = allr[allr[:, 0] == img]
        for c in np.unique(ri[:, 1]):
            rc = ri[ri[:, 1] == c]
            rc = rc[np.argsort(-rc[:, 6])]
            clusters = []  # each: list of rows
            fboxes = []
            for row in rc:
                best, bi = -1, -1
                for k, fb in enumerate(fboxes):
                    v = ev._iou_matrix(row[None, 2:6], fb[None, :])[0, 0]
                    if v > best:
                        best, bi = v, k
                if best >= iou:
                    clusters[bi].append(row)
                    cl = np.array(clusters[bi])
                    w = cl[:, 6:7]
                    fboxes[bi] = (cl[:, 2:6] * w).sum(0) / w.sum()
                else:
                    clusters.append([row])
                    fboxes.append(row[2:6].copy())
            for cl, fb in zip(clusters, fboxes):
                cl = np.array(cl)
                n_unique = len(np.unique(cl[:, 7]))
                score = cl[:, 6].mean() * min(n_unique, n_models) / n_models
                fused.append([img, c, *fb, score])
    return np.array(fused) if fused else np.zeros((0, 7))


def to_dets(rows: np.ndarray) -> list[dict]:
    return [{"image_id": int(r[0]), "category_id": int(r[1]), "bbox": [float(r[2]), float(r[3]),
             float(r[4] - r[2]), float(r[5] - r[3])], "score": float(r[6])} for r in rows]


def coco_scores(gt, dets, imgsz, names, drop_cls=None):
    E, labels = ev.coco_eval(gt, dets, "relative", imgsz)
    s = ev.summarise(E, labels, names)
    out = {"mAP50": s["all"]["AP50"], "mAP50_95": s["all"]["AP50_95"],
           "AP50_rel_small": s["small"]["AP50"], "per_class_AP50": {k: v["AP50"] for k, v in s["all"]["per_class"].items()}}
    if drop_cls is not None:
        keep = [v["AP50"] for k, v in s["all"]["per_class"].items() if not k.startswith(drop_cls)]
        keep95 = [v["AP50_95"] for k, v in s["all"]["per_class"].items() if not k.startswith(drop_cls)]
        out["mAP50_noD10"], out["mAP50_95_noD10"] = float(np.mean(keep)), float(np.mean(keep95))
    return out


def per_class_thresholds(gt, dets, names) -> dict:
    """Best-F1 threshold per class (chosen on val)."""
    thr = {}
    for c in names:
        g = {**gt, "annotations": [a for a in gt["annotations"] if a["category_id"] == c]}
        d = [x for x in dets if x["category_id"] == c]
        thr[c] = ev.best_f1_threshold(g, d)["threshold"] if g["annotations"] else 0.5
    return thr


def fp_taxonomy(gt, dets, thr, H_bonnet=0.85) -> dict:
    """Classify detections above threshold (thr: float or {cls: float})."""
    G, D = ev._group(gt, dets)
    im_h = {x["id"]: x["height"] for x in gt["images"]}
    cnt = {k: 0 for k in ("tp", "duplicate", "class_confusion", "localisation", "bg_image", "bg_positive")}
    by_cls = {}
    bonnet = 0
    confusions = {}
    for img in im_h:
        g = G.get(img, [])
        d = [x for x in D.get(img, []) if x[2] >= (thr[x[0]] if isinstance(thr, dict) else thr)]
        d.sort(key=lambda x: -x[2])
        gb = np.array([x[1] for x in g]).reshape(-1, 4)
        gc = np.array([x[0] for x in g])
        used = np.zeros(len(g), bool)
        for c, box, s in d:
            ious = ev._iou_matrix(np.array([box]), gb)[0] if len(gb) else np.zeros(0)
            same = gc == c if len(gb) else np.zeros(0, bool)
            cand = np.where(same & ~used & (ious >= 0.5))[0] if len(gb) else []
            if len(cand):
                used[cand[np.argmax(ious[cand])]] = True
                cat = "tp"
            elif len(gb) and np.any(same & (ious >= 0.5)):
                cat = "duplicate"
            elif len(gb) and np.any(~same & (ious >= 0.5)):
                cat = "class_confusion"
                other = int(gc[np.argmax(np.where(~same, ious, -1))])
                key = f"{c}->{other}"
                confusions[key] = confusions.get(key, 0) + 1
            elif len(gb) and np.any(same & (ious >= 0.1)):
                cat = "localisation"
            elif not len(gb):
                cat = "bg_image"
            else:
                cat = "bg_positive"
            cnt[cat] += 1
            by_cls.setdefault(c, {k: 0 for k in cnt})[cat] += 1
            if cat != "tp" and (box[1] + box[3]) / 2 > H_bonnet * im_h[img]:
                bonnet += 1
    fp = sum(v for k, v in cnt.items() if k != "tp")
    n_gt = len(gt["annotations"])
    return {"counts": cnt, "fp_total": fp, "precision": cnt["tp"] / max(cnt["tp"] + fp, 1),
            "recall": cnt["tp"] / max(n_gt, 1), "fp_in_bonnet_zone": bonnet, "confusions(pred->gt)": confusions,
            "by_class": {int(k): v for k, v in by_cls.items()}}


def cmd_analyse(a):
    data = ev.read_yaml(a.data)
    names = data["names"]
    pdir = Path(a.preds)
    gts = {sp: ev.build_coco_gt(ev.split_images(data, sp), names, a.imgsz) for sp in ("val", "test")}
    raw = {}
    for f in sorted(pdir.glob("*_val.json")):
        tag = f.name[:-len("_val.json")]
        t = pdir / f"{tag}_test.json"
        if t.exists():
            raw[tag] = {sp: np.array(json.loads(p.read_text())["boxes"], dtype=np.float64).reshape(-1, 7)
                        for sp, p in (("val", f), ("test", t))}
    print("models:", list(raw))
    variants = {"nms0.7": (0.7, False), "nms0.6": (0.6, False), "nms0.5": (0.5, False),
                "agn0.7": (0.7, True), "agn0.6": (0.6, True), "agn0.5": (0.5, True)}
    results = {}
    post = {}
    for tag, sp_rows in raw.items():
        for vname, (iou, agn) in variants.items():
            key = f"{tag}|{vname}"
            post[key] = {sp: nms(r, iou, agn) for sp, r in sp_rows.items()}
    for ens in (a.ensembles or []):
        members = ens.split("+")
        if all(f"{m}|nms0.7" in post for m in members):
            key = f"WBF({ens})"
            post[key] = {sp: wbf([post[f"{m}|nms0.7"][sp] for m in members]) for sp in ("val", "test")}
    for key, sp_rows in post.items():
        dv, dt = to_dets(sp_rows["val"]), to_dets(sp_rows["test"])
        res = {"test": coco_scores(gts["test"], dt, a.imgsz, names, "D10"),
               "val": coco_scores(gts["val"], dv, a.imgsz, names, "D10")}
        op = ev.best_f1_threshold(gts["val"], dv)
        res["val_threshold"] = op["threshold"]
        res["test_at_val_threshold"] = fp_taxonomy(gts["test"], dt, op["threshold"])
        pct = per_class_thresholds(gts["val"], dv, names)
        res["per_class_thresholds"] = {int(k): v for k, v in pct.items()}
        res["test_at_per_class_thresholds"] = fp_taxonomy(gts["test"], dt, pct)
        results[key] = res
        t = res["test_at_val_threshold"]
        tc = res["test_at_per_class_thresholds"]
        print(f"{key:28s} test mAP50 {res['test']['mAP50']:.3f} (noD10 {res['test']['mAP50_noD10']:.3f}) "
              f"mAP50-95 {res['test']['mAP50_95']:.3f} | @val-thr {op['threshold']:.2f}: P {t['precision']:.3f} "
              f"R {t['recall']:.3f} FP {t['fp_total']} | per-class thr: P {tc['precision']:.3f} R {tc['recall']:.3f}")
    Path(a.out).write_text(json.dumps(results, indent=1))
    print("[analyse] wrote", a.out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("predict")
    p.add_argument("--weights", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--augment", action="store_true", help="Ultralytics test-time augmentation (flip + scales)")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default=None)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_predict)
    q = sub.add_parser("analyse")
    q.add_argument("--data", required=True)
    q.add_argument("--preds", required=True, help="folder with <tag>_val.json and <tag>_test.json")
    q.add_argument("--imgsz", type=int, default=640)
    q.add_argument("--ensembles", nargs="*", default=[], help="e.g. lint_tal+yolo11_ntta")
    q.add_argument("--out", required=True)
    q.set_defaults(fn=cmd_analyse)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()

"""
Stratified, reproducible evaluation for small / thin road-damage detection.

Headline mAP50 and mAP50-95 should come from Ultralytics' own validator
(``yolo val``) so they are comparable with other YOLO papers.  This module adds
what overall mAP cannot show:

1. AP by object stratum, computed with the official pycocotools engine and
   custom ranges (the COCO 'area' field is replaced by the stratifying value):
     * relative area : small < 1 %, medium 1-5 %, large >= 5 % of the image
     * COCO absolute : small < 32^2, medium < 96^2 px at the model input size
     * elongation    : compact < 2, elongated 2-4, thin >= 4 (long/short side)
   Each stratum reports its number of ground-truth objects: AP on a few objects
   is noise, and the RDD2022-India test split has only 10 COCO-small objects
   but 134 relative-small ones.
2. Per-class AP50 inside each stratum.
3. Paired bootstrap over test images for the difference between two models
   (95 % interval), so a gain can be told apart from split noise.
4. The failure taxonomy used in the project's error analysis, at an operating
   threshold chosen on the validation split (best F1), never on test:
     detected      : same-class prediction, IoU >= 0.5, score >= threshold
     low_conf      : same-class prediction with IoU >= 0.5 exists, but every such
                     prediction scores below the threshold ("found, not confident")
     mislocalised  : best same-class prediction above threshold has 0.1 <= IoU < 0.5
     missed        : nothing useful
   Each ground truth is counted once (first matching category in this order).

CLI
---
  python -m lint_yolo.evaluate run --weights best.pt --data data.yaml --split test \
         --val-split val --imgsz 640 --out results/run_test.json
  python -m lint_yolo.evaluate compare --a results/A_test.json --b results/B_test.json
"""
from __future__ import annotations

import argparse
import copy
import io
import json
import contextlib
from pathlib import Path

import numpy as np

STRATA = {
    "relative": {"key": "rel_area", "scale": 1e6, "bins": [("small", 0, 0.01), ("medium", 0.01, 0.05), ("large", 0.05, 1.01)]},
    "coco": {"key": "area_in", "scale": 1.0, "bins": [("small", 0, 32 ** 2), ("medium", 32 ** 2, 96 ** 2), ("large", 96 ** 2, 1e10)]},
    "elongation": {"key": "aspect", "scale": 1e3, "bins": [("compact", 1, 2), ("elongated", 2, 4), ("thin", 4, 1e6)]},
}
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def read_yaml(path: str) -> dict:
    try:
        from ultralytics.utils import YAML  # recent Ultralytics (no PyYAML dependency)

        d = dict(YAML.load(path))
    except ImportError:  # older Ultralytics
        import yaml

        d = yaml.safe_load(Path(path).read_text())
    root = Path(d.get("path") or Path(path).parent)
    if not root.is_absolute():
        root = (Path(path).parent / root).resolve()
    d["_root"] = root
    names = d["names"]
    d["names"] = {int(k): v for k, v in (names.items() if isinstance(names, dict) else enumerate(names))}
    return d


def split_images(data: dict, split: str) -> list[Path]:
    entry = data[split]
    p = Path(entry) if Path(entry).is_absolute() else data["_root"] / entry
    if p.suffix == ".txt":  # list file (e.g. a leak-free test list)
        return [Path(x.strip()) for x in p.read_text().splitlines() if x.strip()]
    return sorted(q for q in p.iterdir() if q.suffix.lower() in IMG_EXT)


def label_path(img: Path) -> Path:
    parts = list(img.parts)
    for i in range(len(parts) - 2, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            break
    return Path(*parts).with_suffix(".txt")


def box_attrs(x1, y1, x2, y2, W, H, imgsz):
    w, h = max(x2 - x1, 1e-6), max(y2 - y1, 1e-6)
    s = imgsz / max(W, H)
    return {"rel_area": w * h / (W * H), "area_in": w * h * s * s, "aspect": max(w, h) / min(w, h)}


def build_coco_gt(images: list[Path], names: dict, imgsz: int) -> dict:
    from PIL import Image

    imgs, anns = [], []
    for i, ip in enumerate(images):
        with Image.open(ip) as im:
            W, H = im.size
        imgs.append({"id": i, "file_name": str(ip), "width": W, "height": H})
        lp = label_path(ip)
        if not lp.exists():
            continue
        for line in lp.read_text().splitlines():
            f = line.split()
            if len(f) != 5:
                continue
            c, xc, yc, w, h = int(float(f[0])), *map(float, f[1:])
            x1, y1 = max((xc - w / 2) * W, 0), max((yc - h / 2) * H, 0)
            x2, y2 = min((xc + w / 2) * W, W), min((yc + h / 2) * H, H)
            if x2 <= x1 or y2 <= y1:
                continue
            a = {"id": len(anns) + 1, "image_id": i, "category_id": c, "bbox": [x1, y1, x2 - x1, y2 - y1],
                 "iscrowd": 0, "area": (x2 - x1) * (y2 - y1)}
            a.update(box_attrs(x1, y1, x2, y2, W, H, imgsz))
            anns.append(a)
    cats = [{"id": k, "name": v} for k, v in sorted(names.items())]
    return {"images": imgs, "annotations": anns, "categories": cats}


def predict(weights: str, images: list[Path], imgsz: int, conf: float = 0.001, iou: float = 0.7,
            max_det: int = 300, batch: int = 16, device=None, half: bool = False) -> list[dict]:
    from ultralytics import YOLO

    model = YOLO(weights)
    dets = []
    for i in range(0, len(images), batch):
        chunk = [str(p) for p in images[i:i + batch]]
        for j, r in enumerate(model.predict(chunk, imgsz=imgsz, conf=conf, iou=iou, max_det=max_det,
                                            device=device, half=half, verbose=False)):
            b = r.boxes
            xyxy, sc, cl = b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(int)
            for (x1, y1, x2, y2), s, c in zip(xyxy, sc, cl):
                dets.append({"image_id": i + j, "category_id": int(c), "bbox": [float(x1), float(y1),
                             float(x2 - x1), float(y2 - y1)], "score": float(s)})
    return dets


# --------------------------------------------------------------------------- #
# COCO evaluation with custom strata
# --------------------------------------------------------------------------- #
def _coco_objects(gt: dict, dets: list[dict], stratum: str, imgsz: int):
    from pycocotools.coco import COCO

    spec = STRATA[stratum]
    g = copy.deepcopy(gt)
    for a in g["annotations"]:
        a["area"] = a[spec["key"]] * spec["scale"]
    with contextlib.redirect_stdout(io.StringIO()):
        cg = COCO()
        cg.dataset = g
        cg.createIndex()
        cd = cg.loadRes(copy.deepcopy(dets)) if dets else COCO()
    if dets:
        im = {x["id"]: x for x in g["images"]}
        for d in cd.dataset["annotations"]:
            x, y, w, h = d["bbox"]
            I = im[d["image_id"]]
            d["area"] = box_attrs(x, y, x + w, y + h, I["width"], I["height"], imgsz)[spec["key"]] * spec["scale"]
    return cg, cd


def coco_eval(gt: dict, dets: list[dict], stratum: str, imgsz: int, max_det: int = 300):
    """Run COCOeval with the stratum's ranges. Returns (evaluator, labels)."""
    from pycocotools.cocoeval import COCOeval

    spec = STRATA[stratum]
    cg, cd = _coco_objects(gt, dets, stratum, imgsz)
    E = COCOeval(cg, cd, "bbox")
    eps = 1e-9
    rngs = [[0, 1e12]] + [[lo * spec["scale"], hi * spec["scale"] - eps] for _, lo, hi in spec["bins"]]
    E.params.areaRng = rngs
    E.params.areaRngLbl = ["all"] + [n for n, _, _ in spec["bins"]]
    E.params.maxDets = [10, 100, max_det]
    with contextlib.redirect_stdout(io.StringIO()):
        E.evaluate()
        E.accumulate()
    return E, E.params.areaRngLbl


def _ap(prec: np.ndarray) -> float:
    v = prec[prec > -1]
    return float(v.mean()) if v.size else float("nan")


def summarise(E, labels, names: dict) -> dict:
    """AP50, AP50-95 overall and per class, for each range label; plus GT counts."""
    p = E.eval["precision"]  # [T, R, K, A, M]
    cat_ids = E.params.catIds
    out = {}
    for a, lab in enumerate(labels):
        n_gt = {c: 0 for c in cat_ids}
        for e in E.evalImgs:
            if e is not None and e["aRng"] == E.params.areaRng[a] and e["maxDet"] == E.params.maxDets[-1]:
                n_gt[e["category_id"]] += int((np.asarray(e["gtIgnore"]) == 0).sum())
        per_cls = {}
        for k, c in enumerate(cat_ids):
            per_cls[names.get(c, str(c))] = {"AP50": _ap(p[0, :, k, a, -1]), "AP50_95": _ap(p[:, :, k, a, -1]),
                                             "n_gt": n_gt[c]}
        valid = [k for k, c in enumerate(cat_ids) if n_gt[c] > 0]
        out[lab] = {"AP50": _ap(p[0][:, valid, a, -1]) if valid else float("nan"),
                    "AP50_95": _ap(p[:, :, valid, a, -1]) if valid else float("nan"),
                    "n_gt": int(sum(n_gt.values())), "per_class": per_cls}
    return out


# --------------------------------------------------------------------------- #
# Bootstrap on per-image COCO results
# --------------------------------------------------------------------------- #
def _per_image_tables(E, area_idx: int, t_idx: int = 0):
    """For every (image, category) evalImg at one area range and the largest maxDet,
    return per-category lists of (image_id, scores, tp flags, n_gt) for IoU threshold t_idx."""
    A = E.params.areaRng[area_idx]
    md = E.params.maxDets[-1]
    tab = {}
    for e in E.evalImgs:
        if e is None or e["aRng"] != A or e["maxDet"] != md:
            continue
        dm, di = np.asarray(e["dtMatches"])[t_idx], np.asarray(e["dtIgnore"])[t_idx]
        keep = di == 0
        tab.setdefault(e["category_id"], {})[e["image_id"]] = (
            np.asarray(e["dtScores"])[keep], (dm[keep] > 0).astype(np.int8), int((np.asarray(e["gtIgnore"]) == 0).sum()))
    return tab


def _ap_from(scores, tps, n_gt, rec_thrs=np.linspace(0, 1, 101)):
    if n_gt == 0:
        return np.nan
    if scores.size == 0:
        return 0.0
    o = np.argsort(-scores, kind="mergesort")
    tp = np.cumsum(tps[o]); fp = np.cumsum(1 - tps[o])
    rc = tp / n_gt
    pr = tp / np.maximum(tp + fp, np.spacing(1))
    pr = np.maximum.accumulate(pr[::-1])[::-1]  # monotone envelope (as COCOeval)
    idx = np.searchsorted(rc, rec_thrs, side="left")
    q = np.zeros(len(rec_thrs))
    ok = idx < len(pr)
    q[ok] = pr[idx[ok]]
    return float(q.mean())


def map50_on(tab: dict, image_ids: np.ndarray) -> float:
    aps = []
    for c, per in tab.items():
        s, t, n = [], [], 0
        for i in image_ids:
            if i in per:
                si, ti, ni = per[i]
                s.append(si); t.append(ti); n += ni
        if n == 0:
            continue
        aps.append(_ap_from(np.concatenate(s) if s else np.zeros(0), np.concatenate(t) if t else np.zeros(0), n))
    return float(np.mean(aps)) if aps else float("nan")


def paired_bootstrap(tab_a: dict, tab_b: dict, image_ids: list[int], n_boot: int = 1000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    ids = np.asarray(image_ids)
    diffs = []
    for _ in range(n_boot):
        s = rng.choice(ids, size=len(ids), replace=True)
        diffs.append(map50_on(tab_b, s) - map50_on(tab_a, s))
    d = np.asarray(diffs)
    d = d[~np.isnan(d)]
    if d.size == 0:  # stratum without ground truth
        return {"mean_diff": float("nan"), "ci95": [float("nan"), float("nan")], "p_b_not_better": float("nan"),
                "n_boot": 0}
    return {"mean_diff": float(d.mean()), "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
            "p_b_not_better": float((d <= 0).mean()), "n_boot": int(d.size)}


# --------------------------------------------------------------------------- #
# Operating threshold and failure taxonomy
# --------------------------------------------------------------------------- #
def _iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None, :] - inter + 1e-9)


def _group(gt: dict, dets: list[dict]):
    G, D = {}, {}
    for a in gt["annotations"]:
        x, y, w, h = a["bbox"]
        G.setdefault(a["image_id"], []).append((a["category_id"], [x, y, x + w, y + h], a))
    for d in dets:
        x, y, w, h = d["bbox"]
        D.setdefault(d["image_id"], []).append((d["category_id"], [x, y, x + w, y + h], d["score"]))
    return G, D


def best_f1_threshold(gt: dict, dets: list[dict], iou_thr: float = 0.5) -> dict:
    """Greedy one-to-one matching per image and class; F1 over all score thresholds."""
    G, D = _group(gt, dets)
    n_gt = len(gt["annotations"])
    scores, tps = [], []
    for img in {x["id"] for x in gt["images"]}:
        g, d = G.get(img, []), D.get(img, [])
        for c in {x[0] for x in g} | {x[0] for x in d}:
            gb = np.array([x[1] for x in g if x[0] == c]).reshape(-1, 4)
            dd = sorted([x for x in d if x[0] == c], key=lambda x: -x[2])
            db = np.array([x[1] for x in dd]).reshape(-1, 4)
            used = np.zeros(len(gb), bool)
            ious = _iou_matrix(db, gb)
            for k, x in enumerate(dd):
                j = -1
                if len(gb):
                    cand = np.where(~used & (ious[k] >= iou_thr))[0]
                    if cand.size:
                        j = cand[np.argmax(ious[k, cand])]
                        used[j] = True
                scores.append(x[2]); tps.append(1 if j >= 0 else 0)
    if not scores:
        return {"threshold": 0.25, "f1": 0.0, "precision": 0.0, "recall": 0.0}
    o = np.argsort(-np.asarray(scores)); s = np.asarray(scores)[o]; t = np.asarray(tps)[o]
    tp = np.cumsum(t); fp = np.cumsum(1 - t)
    p = tp / (tp + fp); r = tp / max(n_gt, 1); f1 = 2 * p * r / np.maximum(p + r, 1e-9)
    k = int(np.argmax(f1))
    return {"threshold": float(s[k]), "f1": float(f1[k]), "precision": float(p[k]), "recall": float(r[k])}


def failure_taxonomy(gt: dict, dets: list[dict], threshold: float, stratum: str = "relative") -> dict:
    spec = STRATA[stratum]
    G, D = _group(gt, dets)
    out = {}
    for img, g in G.items():
        d = D.get(img, [])
        for c, gb, ann in g:
            bin_ = next(n for n, lo, hi in spec["bins"] if lo <= ann[spec["key"]] < hi) if any(
                lo <= ann[spec["key"]] < hi for _, lo, hi in spec["bins"]) else "other"
            same = [x for x in d if x[0] == c]
            ious = _iou_matrix(np.array([gb]), np.array([x[1] for x in same]).reshape(-1, 4))[0] if same else np.zeros(0)
            sc = np.array([x[2] for x in same])
            if same and np.any((ious >= 0.5) & (sc >= threshold)):
                cat = "detected"
            elif same and np.any(ious >= 0.5):
                cat = "low_conf"
            elif same and np.any((ious >= 0.1) & (sc >= threshold)):
                cat = "mislocalised"
            else:
                cat = "missed"
            key = f"{bin_}"
            out.setdefault(key, {"detected": 0, "low_conf": 0, "mislocalised": 0, "missed": 0})[cat] += 1
            out.setdefault(f"{bin_}|{c}", {"detected": 0, "low_conf": 0, "mislocalised": 0, "missed": 0})[cat] += 1
    return out


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def cmd_run(a):
    data = read_yaml(a.data)
    names = data["names"]
    a.nms_iou = getattr(a, "nms_iou", 0.7)
    res = {"weights": a.weights, "data": a.data, "split": a.split, "imgsz": a.imgsz, "nms_iou": a.nms_iou}
    # operating threshold from the validation split
    if a.val_split:
        vimgs = split_images(data, a.val_split)
        vgt = build_coco_gt(vimgs, names, a.imgsz)
        vdet = predict(a.weights, vimgs, a.imgsz, iou=a.nms_iou, batch=a.batch, device=a.device, half=a.half)
        res["val_operating_point"] = best_f1_threshold(vgt, vdet)
    thr = res.get("val_operating_point", {}).get("threshold", a.conf_op)
    imgs = split_images(data, a.split)
    gt = build_coco_gt(imgs, names, a.imgsz)
    dets = predict(a.weights, imgs, a.imgsz, iou=a.nms_iou, batch=a.batch, device=a.device, half=a.half)
    res["n_images"], res["n_gt"], res["n_dets"] = len(imgs), len(gt["annotations"]), len(dets)
    for st in STRATA:
        E, labels = coco_eval(gt, dets, st, a.imgsz)
        res[f"ap_{st}"] = summarise(E, labels, names)
    res["operating_threshold"] = thr
    res["test_at_threshold"] = best_f1_threshold(gt, [d for d in dets if d["score"] >= thr])
    res["failure_taxonomy_relative"] = failure_taxonomy(gt, dets, thr, "relative")
    res["failure_taxonomy_elongation"] = failure_taxonomy(gt, dets, thr, "elongation")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    Path(str(out).replace(".json", "_dets.json")).write_text(json.dumps({"gt": gt, "dets": dets}))
    print_report(res)
    print(f"[evaluate] wrote {out}")


def print_report(res: dict):
    print(f"\n== {res['weights']} on {res['split']} ({res['n_images']} images, {res['n_gt']} objects)")
    for st in STRATA:
        row = res[f"ap_{st}"]
        print(f"  {st:10s} " + "  ".join(f"{k}: AP50 {v['AP50']:.3f} AP50-95 {v['AP50_95']:.3f} (n={v['n_gt']})"
                                         for k, v in row.items()))
    print(f"  operating threshold (val best-F1): {res['operating_threshold']:.3f} -> test {res['test_at_threshold']}")
    for k, v in res["failure_taxonomy_relative"].items():
        if "|" not in k:
            print(f"  failures [{k}]: {v}")


def cmd_compare(a):
    blobs = []
    for p in (a.a, a.b):
        d = json.loads(Path(str(p).replace(".json", "_dets.json")).read_text())
        blobs.append(d)
    imgsz = json.loads(Path(a.a).read_text())["imgsz"]
    out = {}
    for st in ("relative", "elongation", "coco"):
        Ea, labels = coco_eval(blobs[0]["gt"], blobs[0]["dets"], st, imgsz)
        Eb, _ = coco_eval(blobs[1]["gt"], blobs[1]["dets"], st, imgsz)
        ids = [x["id"] for x in blobs[0]["gt"]["images"]]
        out[st] = {}
        for ai, lab in enumerate(labels):
            r = paired_bootstrap(_per_image_tables(Ea, ai), _per_image_tables(Eb, ai), ids, a.n_boot, a.seed)
            out[st][lab] = r
            print(f"{st:10s} {lab:10s} AP50(B) - AP50(A) = {r['mean_diff']:+.4f}  95% CI [{r['ci95'][0]:+.4f}, "
                  f"{r['ci95'][1]:+.4f}]  P(B<=A) = {r['p_b_not_better']:.3f}")
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=2))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--weights", required=True)
    r.add_argument("--data", required=True)
    r.add_argument("--split", default="test")
    r.add_argument("--val-split", default="val", help="split used to choose the operating threshold ('' to skip)")
    r.add_argument("--conf-op", type=float, default=0.25, help="fallback operating threshold")
    r.add_argument("--imgsz", type=int, default=640)
    r.add_argument("--batch", type=int, default=16)
    r.add_argument("--device", default=None)
    r.add_argument("--half", action="store_true")
    r.add_argument("--nms-iou", type=float, default=0.7,
                   help="NMS IoU; 0.5 removed most duplicate false positives on RDD2022-India (use one value for all models)")
    r.add_argument("--out", required=True)
    r.set_defaults(fn=cmd_run)
    c = sub.add_parser("compare")
    c.add_argument("--a", required=True, help="baseline result json (from `run`)")
    c.add_argument("--b", required=True, help="candidate result json (from `run`)")
    c.add_argument("--n-boot", type=int, default=1000)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--out", default=None)
    c.set_defaults(fn=cmd_compare)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
RDD2022-India label audit and cleaning toolkit.

Works on any YOLO-format detection dataset laid out as
    <root>/{train,val,test}/{images,labels}
and was written for the four-class RDD2022 India set (D00, D10, D20, D40).

Sub-commands
------------
audit   Find label problems and write flags.csv, objects.csv, summary.json and
        summary.md.  Nothing in the dataset is modified.
review  Draw every flagged case onto contact sheets (PNG) for manual review.
template  Write review_decisions_template.csv (one row per flagged box, with a
        suggested action) for you to fill in; `clean --decisions` applies it.
clean   Write a cleaned copy of the dataset: safe automatic fixes plus any
        manual decisions you record in a CSV.  Every change is logged in
        changes.csv so the cleaning can be reported in a paper.

What is flagged (and what is fixed automatically)
-------------------------------------------------
DOUBLED_ANNOTATION  the second half of a label file repeats the first half
                    (same classes in the same order, pairwise IoU >= 0.5):
                    the image was annotated twice and both passes were kept.
                    AUTO-FIX: each pair merged into one box.
DUP_SAME_CLASS      two boxes of the same class with IoU >= --dup-iou
                    (default 0.85).  AUTO-FIX: merged into one box.
CROSS_CLASS         two boxes of different classes with IoU >= --cross-iou
                    (default 0.70): the same region labelled as two damage
                    types ("label mismatch").  REVIEW (kept by default).
ORIENT_MISMATCH     a longitudinal crack (D00) whose box is much wider than
                    tall, or a transverse crack (D10) much taller than wide.
                    In forward-looking street views D00 runs along the road
                    (near-vertical in the image) and D10 runs across it
                    (near-horizontal), so these are candidate class swaps.
                    REVIEW only.
GROUP_BOX           a box covering almost the full image width or a large
                    fraction of the image: usually several defects grouped
                    into one box ("poor localisation").  REVIEW only.
LOOSE_BOX           heuristic: the dark thin-structure response inside the
                    box (black-hat filter) occupies a small part of the box.
                    Ranking aid for finding loose boxes.  REVIEW only.
OUT_OF_BOUNDS       box exceeds the image.  AUTO-FIX: clipped.  Sub-pixel
                    cases (rounding) are counted separately.
TINY_BOX            a side shorter than --min-side px.  REVIEW only.
NEAR_DUP_IMAGE      near-identical frames in different splits (perceptual
                    hash).  Reported as possible train/test leakage, and a
                    leak-free test list is written so results can be
                    reported on it as well.

Empty label files are background images, not errors, and are only counted.

Only numpy, pandas and Pillow are required.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter, ImageFont

SPLITS = ("train", "val", "test")
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_NAMES = {0: "D00", 1: "D10", 2: "D20", 3: "D40"}
COLORS = {0: (255, 64, 64), 1: (255, 200, 0), 2: (0, 200, 255), 3: (180, 80, 255)}


# --------------------------------------------------------------------------- #
# Reading
# --------------------------------------------------------------------------- #
@dataclass
class Box:
    cls: int
    xc: float  # normalised YOLO centre / size
    yc: float
    w: float
    h: float
    line: int  # 1-based line number in the original label file
    raw: str = ""

    def xyxy(self, W: int, H: int) -> tuple[float, float, float, float]:
        return ((self.xc - self.w / 2) * W, (self.yc - self.h / 2) * H,
                (self.xc + self.w / 2) * W, (self.yc + self.h / 2) * H)


@dataclass
class ImageRecord:
    split: str
    stem: str
    img_path: Path
    lbl_path: Path
    W: int = 0
    H: int = 0
    boxes: list = field(default_factory=list)
    parse_errors: list = field(default_factory=list)


def read_names(root: Path) -> dict:
    y = root / "data.yaml"
    if not y.exists():
        return dict(DEFAULT_NAMES)
    names, in_names = {}, False
    for line in y.read_text(errors="ignore").splitlines():
        s = line.strip()
        if s.startswith("names:"):
            in_names = True
            rest = s[len("names:"):].strip()
            if rest.startswith("["):  # names: [a, b, c]
                items = [t.strip().strip("'\"") for t in rest.strip("[]").split(",") if t.strip()]
                return {i: n for i, n in enumerate(items)}
            continue
        if in_names:
            if ":" in s and s.split(":")[0].strip().isdigit():
                k, v = s.split(":", 1)
                names[int(k)] = v.strip().strip("'\"")
            elif s and not s.startswith("#"):
                break
    return names or dict(DEFAULT_NAMES)


def short(name: str) -> str:
    return name.split("_")[0] if name else name


def load_dataset(root: Path, nc: int) -> list[ImageRecord]:
    recs = []
    for split in SPLITS:
        idir, ldir = root / split / "images", root / split / "labels"
        if not idir.exists():
            continue
        for ip in sorted(idir.iterdir()):
            if ip.suffix.lower() not in IMG_EXT:
                continue
            r = ImageRecord(split, ip.stem, ip, ldir / f"{ip.stem}.txt")
            with Image.open(ip) as im:
                r.W, r.H = im.size
            if r.lbl_path.exists():
                for ln, line in enumerate(r.lbl_path.read_text(errors="ignore").splitlines(), 1):
                    s = line.strip()
                    if not s:
                        continue
                    f = s.split()
                    if len(f) != 5:
                        r.parse_errors.append((ln, f"{len(f)} fields"))
                        continue
                    try:
                        c = float(f[0]); xc, yc, w, h = map(float, f[1:])
                    except ValueError:
                        r.parse_errors.append((ln, "non-numeric"))
                        continue
                    if c != int(c) or not 0 <= c < nc:
                        r.parse_errors.append((ln, f"class {f[0]} out of range"))
                        continue
                    if w <= 0 or h <= 0:
                        r.parse_errors.append((ln, "zero/negative size"))
                        continue
                    r.boxes.append(Box(int(c), xc, yc, w, h, ln, s))
            else:
                r.parse_errors.append((0, "missing label file"))
            recs.append(r)
    return recs


# --------------------------------------------------------------------------- #
# Geometry helpers
# --------------------------------------------------------------------------- #
def iou_xyxy(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def doubled_pairs(boxes: list, min_iou: float = 0.5) -> list[tuple[int, int]]:
    """If the second half of the box list repeats the first half (same class
    order, pairwise IoU >= min_iou), return the index pairs; else []."""
    n = len(boxes)
    if n < 2 or n % 2:
        return []
    h = n // 2
    pairs = [(i, i + h) for i in range(h)]
    for i, j in pairs:
        a, b = boxes[i], boxes[j]
        if a.cls != b.cls or iou_xyxy(a.xyxy(1, 1), b.xyxy(1, 1)) < min_iou:
            return []
    return pairs


def size_bins(w_px, h_px, W, H, imgsz):
    """Return (coco_bin_at_imgsz, relative_bin, elongation_bin, aspect)."""
    s = imgsz / max(W, H)
    area = (w_px * s) * (h_px * s)
    coco = "tiny" if area < 16 ** 2 else "small" if area < 32 ** 2 else "medium" if area < 96 ** 2 else "large"
    rel_area = (w_px * h_px) / (W * H)
    rel = "small" if rel_area < 0.01 else "medium" if rel_area < 0.05 else "large"
    ar = max(w_px, h_px) / max(min(w_px, h_px), 1e-6)
    elong = "compact(<2)" if ar < 2 else "elongated(2-4)" if ar < 4 else "thin(>=4)"
    return coco, rel, elong, ar, rel_area


# --------------------------------------------------------------------------- #
# Perceptual hashing for near-duplicate frames
# --------------------------------------------------------------------------- #
def dhash_bits(path: Path, hash_size: int = 16) -> np.ndarray:
    with Image.open(path) as im:
        g = im.convert("L").resize((hash_size + 1, hash_size), Image.BILINEAR)
    a = np.asarray(g, dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).ravel()


def near_duplicates(recs, max_frac: float, hash_size: int = 16):
    """Cross-split pairs whose dHash Hamming distance <= max_frac * bits."""
    bits = np.stack([dhash_bits(r.img_path, hash_size) for r in recs]).astype(np.float32)
    nbits = bits.shape[1]
    split = np.array([r.split for r in recs])
    pc = bits.sum(1)
    out = []
    order = [("train", "val"), ("train", "test"), ("val", "test")]
    for s1, s2 in order:
        i1, i2 = np.where(split == s1)[0], np.where(split == s2)[0]
        if not len(i1) or not len(i2):
            continue
        for start in range(0, len(i2), 512):  # chunk to bound memory
            j = i2[start:start + 512]
            d = pc[i1][:, None] + pc[j][None, :] - 2 * bits[i1] @ bits[j].T  # Hamming
            a, b = np.where(d <= max_frac * nbits)
            for x, y in zip(a, b):
                out.append((int(i1[x]), int(j[y]), int(d[x, y])))
    return out, nbits


# --------------------------------------------------------------------------- #
# Pixel heuristics: painted markings, loose boxes
# --------------------------------------------------------------------------- #
def paint_mask(path: Path) -> np.ndarray:
    """Bright, unsaturated (white) or yellow pixels: road paint.  Potholes are
    dark, so a pothole box full of paint is probably a lane line or zebra
    crossing.  (Not useful for cracks: pale sun-lit concrete also passes.)"""
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        hsv = np.asarray(rgb.convert("HSV"), dtype=np.float32)
        c = np.asarray(rgb, dtype=np.float32)
    white = (hsv[..., 2] >= 185) & (hsv[..., 1] <= 60)
    yellow = (c[..., 0] > 170) & (c[..., 1] > 140) & (c[..., 2] < 110)
    return white | yellow


def box_fraction(mask: np.ndarray, x1, y1, x2, y2) -> float:
    H, W = mask.shape
    x1, y1 = max(int(round(x1)), 0), max(int(round(y1)), 0)
    x2, y2 = min(int(round(x2)), W), min(int(round(y2)), H)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return float("nan")
    return float(mask[y1:y2, x1:x2].mean())


def blackhat(path: Path, scale: float = 0.5, k: int = 9) -> tuple[np.ndarray, float]:
    """Grey black-hat (closing - image) at reduced scale: highlights thin dark
    structures such as cracks and dark blobs such as potholes."""
    with Image.open(path) as im:
        g = im.convert("L")
        g = g.resize((max(1, int(g.width * scale)), max(1, int(g.height * scale))), Image.BILINEAR)
    closed = g.filter(ImageFilter.MaxFilter(k)).filter(ImageFilter.MinFilter(k))
    bh = np.asarray(closed, dtype=np.float32) - np.asarray(g, dtype=np.float32)
    return bh, scale


def looseness(bh: np.ndarray, scale: float, box_xyxy) -> float:
    """Box area divided by the area spanned by its strongest 10% black-hat
    responses (5th-95th percentile extent).  ~1 = response fills the box,
    large = response concentrated in a small part of the box."""
    x1, y1, x2, y2 = [int(round(v * scale)) for v in box_xyxy]
    x1, y1 = max(x1, 0), max(y1, 0)
    x2, y2 = min(x2, bh.shape[1]), min(y2, bh.shape[0])
    if x2 - x1 < 4 or y2 - y1 < 4:
        return float("nan")
    crop = bh[y1:y2, x1:x2]
    thr = np.percentile(crop, 90)
    ys, xs = np.nonzero(crop >= max(thr, 1e-3))
    if len(xs) < 5:
        return float("nan")
    ex = max(np.percentile(xs, 95) - np.percentile(xs, 5), 1.0)
    ey = max(np.percentile(ys, 95) - np.percentile(ys, 5), 1.0)
    return float(((x2 - x1) * (y2 - y1)) / (ex * ey))


# --------------------------------------------------------------------------- #
# AUDIT
# --------------------------------------------------------------------------- #
def cmd_audit(a):
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    names = read_names(root)
    nc = len(names)
    print(f"[audit] loading {root} ({nc} classes: {names})")
    recs = load_dataset(root, nc)
    print(f"[audit] {len(recs)} images")

    flags, objects = [], []

    def flag(r, kind, lines, detail, action, metric=float("nan")):
        flags.append(dict(split=r.split, image=r.stem, issue=kind, lines=";".join(map(str, lines)),
                          classes=";".join(short(names[r.boxes_by_line[l].cls]) for l in lines if l in r.boxes_by_line),
                          metric=round(metric, 4) if metric == metric else "", detail=detail, action=action))

    for r in recs:
        r.boxes_by_line = {b.line: b for b in r.boxes}
        for ln, msg in r.parse_errors:
            flags.append(dict(split=r.split, image=r.stem, issue="PARSE_ERROR", lines=str(ln), classes="",
                              metric="", detail=msg, action="fix by hand"))
        xy = [b.xyxy(r.W, r.H) for b in r.boxes]
        for b, (x1, y1, x2, y2) in zip(r.boxes, xy):
            wpx, hpx = (min(x2, r.W) - max(x1, 0)), (min(y2, r.H) - max(y1, 0))
            coco, rel, elong, ar, rel_area = size_bins(wpx, hpx, r.W, r.H, a.imgsz)
            objects.append(dict(split=r.split, image=r.stem, line=b.line, cls=b.cls, cls_name=short(names[b.cls]),
                                W=r.W, H=r.H, x1=x1, y1=y1, x2=x2, y2=y2, w_px=wpx, h_px=hpx,
                                rel_area=rel_area, coco_bin=coco, rel_bin=rel, elong_bin=elong, aspect=ar,
                                horizontal=wpx >= hpx))
            # out of bounds
            over = max(-x1, -y1, x2 - r.W, y2 - r.H)
            if over > 1e-6:
                kind = "OUT_OF_BOUNDS_SUBPIXEL" if over <= 0.5 else "OUT_OF_BOUNDS"
                flag(r, kind, [b.line], f"exceeds image by {over:.3f}px", "auto: clip", over)
            if min(wpx, hpx) < a.min_side:
                flag(r, "TINY_BOX", [b.line], f"{wpx:.1f}x{hpx:.1f}px", "review", min(wpx, hpx))
            # group boxes / poor localisation
            if wpx >= a.group_width * r.W or rel_area >= a.group_area:
                flag(r, "GROUP_BOX", [b.line], f"{wpx:.0f}x{hpx:.0f}px, {100 * rel_area:.1f}% of image",
                     "review", rel_area)
            # orientation consistency for the two directional crack classes
            cname = short(names[b.cls])
            if cname == "D00" and wpx >= a.d00_max_wh * hpx:
                flag(r, "ORIENT_MISMATCH", [b.line], f"D00 box is {wpx / hpx:.1f}x wider than tall (looks transverse)",
                     "review: D10?", wpx / hpx)
            if cname == "D10" and hpx >= a.d10_max_hw * wpx:
                flag(r, "ORIENT_MISMATCH", [b.line], f"D10 box is {hpx / wpx:.1f}x taller than wide (looks longitudinal)",
                     "review: D00?", hpx / wpx)
        # doubled annotation sets (whole box list repeated)
        for i, j in doubled_pairs(r.boxes):
            v = iou_xyxy(xy[i], xy[j])
            flag(r, "DOUBLED_ANNOTATION", [r.boxes[i].line, r.boxes[j].line],
                 f"line {r.boxes[j].line} repeats line {r.boxes[i].line} (IoU {v:.2f})", "auto: merge", v)
        # pairwise overlaps
        for i in range(len(r.boxes)):
            for j in range(i + 1, len(r.boxes)):
                bi, bj = r.boxes[i], r.boxes[j]
                v = iou_xyxy(xy[i], xy[j])
                if bi.cls == bj.cls and v >= a.dup_iou:
                    flag(r, "DUP_SAME_CLASS", [bi.line, bj.line], f"IoU {v:.3f}", "auto: merge", v)
                elif bi.cls != bj.cls and v >= a.cross_iou:
                    flag(r, "CROSS_CLASS", [bi.line, bj.line], f"IoU {v:.3f}", "review: keep/relabel/drop", v)

    obj = pd.DataFrame(objects)

    # pixel-based checks (positive images only): loose boxes and painted markings
    if not a.skip_loose:
        print("[audit] loose-box and painted-marking heuristics ...")
        loose_vals = []
        pothole_ids = {k for k, v in names.items() if short(v) == "D40"}
        for r in recs:
            if not r.boxes:
                continue
            bh, sc = blackhat(r.img_path)
            paint = paint_mask(r.img_path)
            for b in r.boxes:
                x1, y1, x2, y2 = b.xyxy(r.W, r.H)
                pf = box_fraction(paint, x1, y1, x2, y2)
                loose_vals.append((r.split, r.stem, b.line, looseness(bh, sc, (x1, y1, x2, y2)), pf))
                if b.cls in pothole_ids and pf >= a.paint_frac:
                    flag(r, "PAINT_IN_POTHOLE", [b.line],
                         f"{100 * pf:.0f}% of the D40 box is bright paint-like pixels (lane line / crossing?)",
                         "review: drop or relabel", pf)
        lv = pd.DataFrame(loose_vals, columns=["split", "image", "line", "looseness", "paint_frac"])
        obj = obj.merge(lv, on=["split", "image", "line"], how="left")
        thr = {}
        for c, g in obj.groupby("cls"):
            v = g.looseness.dropna()
            if len(v):
                thr[c] = float(np.percentile(v, a.loose_pct))
        for row in obj.itertuples():
            if row.looseness == row.looseness and row.cls in thr and row.looseness >= thr[row.cls]:
                flags.append(dict(split=row.split, image=row.image, issue="LOOSE_BOX", lines=str(row.line),
                                  classes=row.cls_name, metric=round(row.looseness, 3),
                                  detail=f"looseness {row.looseness:.2f} >= {a.loose_pct}th pct of class ({thr[row.cls]:.2f})",
                                  action="review (heuristic)"))

    # near-duplicate frames across splits
    nd_rows, leak_test = [], set()
    if not a.skip_hash:
        print("[audit] perceptual hashing for near-duplicate frames ...")
        pairs, nbits = near_duplicates(recs, a.hash_frac)
        for i, j, d in pairs:
            ri, rj = recs[i], recs[j]
            nd_rows.append(dict(split_a=ri.split, image_a=ri.stem, split_b=rj.split, image_b=rj.stem,
                                hamming=d, bits=nbits))
            for rr in (ri, rj):
                if rr.split == "test":
                    leak_test.add(rr.stem)
        for row in nd_rows:
            flags.append(dict(split=f"{row['split_a']}|{row['split_b']}", image=f"{row['image_a']}|{row['image_b']}",
                              issue="NEAR_DUP_IMAGE", lines="", classes="", metric=row["hamming"],
                              detail=f"dHash distance {row['hamming']}/{row['bits']}",
                              action="report; evaluate also on leak-free test"))

    fl = pd.DataFrame(flags, columns=["split", "image", "issue", "lines", "classes", "metric", "detail", "action"])
    fl.to_csv(out / "flags.csv", index=False)
    obj.to_csv(out / "objects.csv", index=False)
    if nd_rows:
        pd.DataFrame(nd_rows).sort_values("hamming").to_csv(out / "near_duplicates.csv", index=False)
    test_stems = sorted(r.stem for r in recs if r.split == "test")
    (out / "test_leakfree.txt").write_text(
        "\n".join(str(r.img_path) for r in recs if r.split == "test" and r.stem not in leak_test) + "\n")

    summary = build_summary(recs, obj, fl, names, a, leak_test, test_stems)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (out / "summary.md").write_text(summary_markdown(summary))
    print(summary_markdown(summary))
    print(f"[audit] wrote {out}/flags.csv, objects.csv, summary.json, summary.md")


def build_summary(recs, obj, fl, names, a, leak_test, test_stems):
    s = {"root": str(Path(a.root).resolve()), "imgsz_for_coco_bins": a.imgsz, "thresholds": {
        "dup_iou": a.dup_iou, "cross_iou": a.cross_iou, "group_width": a.group_width, "group_area": a.group_area,
        "d00_max_wh": a.d00_max_wh, "d10_max_hw": a.d10_max_hw, "min_side": a.min_side,
        "loose_pct": a.loose_pct, "paint_frac": a.paint_frac, "hash_frac": a.hash_frac}}
    img = pd.DataFrame([dict(split=r.split, n=len(r.boxes), W=r.W, H=r.H) for r in recs])
    s["images"] = {sp: dict(images=int((img.split == sp).sum()), positive=int(((img.split == sp) & (img.n > 0)).sum()),
                            background=int(((img.split == sp) & (img.n == 0)).sum()),
                            objects=int(img[img.split == sp].n.sum())) for sp in SPLITS}
    s["image_sizes"] = {f"{w}x{h}": int(n) for (w, h), n in img.groupby(["W", "H"]).size().items()}
    s["class_counts"] = {sp: {short(names[c]): int(((obj.split == sp) & (obj.cls == c)).sum()) for c in names}
                         for sp in SPLITS}
    for key in ("coco_bin", "rel_bin", "elong_bin"):
        s[key] = {sp: {k: int(v) for k, v in obj[obj.split == sp][key].value_counts().items()} for sp in SPLITS}
    s["rel_bin_by_class_test"] = {short(names[c]): {k: int(v) for k, v in
                                  obj[(obj.split == "test") & (obj.cls == c)].rel_bin.value_counts().items()}
                                  for c in names}
    s["elong_by_class_all"] = {short(names[c]): {k: int(v) for k, v in obj[obj.cls == c].elong_bin.value_counts().items()}
                               for c in names}
    s["horizontal_share_by_class"] = {short(names[c]): round(float(obj[obj.cls == c].horizontal.mean()), 3)
                                      for c in names if (obj.cls == c).any()}
    s["median_box_px_by_class"] = {short(names[c]): [round(float(obj[obj.cls == c].w_px.median()), 1),
                                                      round(float(obj[obj.cls == c].h_px.median()), 1)]
                                   for c in names if (obj.cls == c).any()}
    iss = defaultdict(dict)
    for (issue, sp), n in fl.groupby(["issue", "split"]).size().items():
        iss[issue][sp] = int(n)
    s["flags"] = dict(iss)
    s["flag_images"] = {k: int(fl[fl.issue == k].image.nunique()) for k in fl.issue.unique()}
    s["near_duplicate_test_images"] = len(leak_test)
    s["test_images_total"] = len(test_stems)
    return s


def summary_markdown(s) -> str:
    L = ["# Dataset audit summary", "", f"Root: `{s['root']}`", ""]
    L += ["## Images", "", "| split | images | positive | background | objects |", "|---|---:|---:|---:|---:|"]
    for sp, d in s["images"].items():
        L.append(f"| {sp} | {d['images']} | {d['positive']} | {d['background']} | {d['objects']} |")
    L += ["", f"Image sizes: {s['image_sizes']}", "", "## Objects per class", "",
          "| split | " + " | ".join(next(iter(s['class_counts'].values())).keys()) + " |",
          "|---|" + "---:|" * len(next(iter(s['class_counts'].values())))]
    for sp, d in s["class_counts"].items():
        L.append(f"| {sp} | " + " | ".join(str(v) for v in d.values()) + " |")
    for key, title in (("coco_bin", f"COCO size bins at {s['imgsz_for_coco_bins']} px"),
                       ("rel_bin", "Relative-area bins (small <1%, medium 1-5%, large >=5% of image)"),
                       ("elong_bin", "Elongation bins (long side / short side)")):
        L += ["", f"## {title}", "", "| split | " + " | ".join(sorted({k for d in s[key].values() for k in d})) + " |"]
        keys = sorted({k for d in s[key].values() for k in d})
        L.append("|---|" + "---:|" * len(keys))
        for sp, d in s[key].items():
            L.append(f"| {sp} | " + " | ".join(str(d.get(k, 0)) for k in keys) + " |")
    L += ["", "Relative-area bins on the test split, per class: " + json.dumps(s["rel_bin_by_class_test"]),
          "", "Elongation by class (all splits): " + json.dumps(s["elong_by_class_all"]),
          "", "Share of boxes wider than tall, by class: " + json.dumps(s["horizontal_share_by_class"]),
          "", "Median box width x height in px (native), by class: " + json.dumps(s["median_box_px_by_class"])]
    L += ["", "## Flags", "", "| issue | " + " | ".join(SPLITS) + " | images |", "|---|---:|---:|---:|---:|"]
    for k, d in sorted(s["flags"].items()):
        L.append(f"| {k} | " + " | ".join(str(d.get(sp, 0)) for sp in SPLITS) + f" | {s['flag_images'].get(k, 0)} |")
    L += ["", f"Test images with a near-duplicate frame in another split: {s['near_duplicate_test_images']} "
              f"of {s['test_images_total']}", ""]
    return "\n".join(L)


# --------------------------------------------------------------------------- #
# REVIEW sheets
# --------------------------------------------------------------------------- #
def _font(size=14):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            pass
    return ImageFont.load_default()


def render_case(root: Path, split: str, stem: str, lines: list[int], names, tile=360, context=0.6,
                highlight_all=True, title=""):
    ip = next((root / split / "images" / f"{stem}{e}" for e in (".jpg", ".png", ".jpeg", ".bmp")
               if (root / split / "images" / f"{stem}{e}").exists()), None)
    if ip is None:
        return None
    im = Image.open(ip).convert("RGB")
    W, H = im.size
    boxes = []
    lp = root / split / "labels" / f"{stem}.txt"
    if lp.exists():
        for ln, line in enumerate(lp.read_text().splitlines(), 1):
            f = line.split()
            if len(f) == 5:
                c, xc, yc, w, h = int(float(f[0])), *map(float, f[1:])
                boxes.append((ln, c, ((xc - w / 2) * W, (yc - h / 2) * H, (xc + w / 2) * W, (yc + h / 2) * H)))
    sel = [b for b in boxes if b[0] in lines] or boxes
    if sel:
        x1 = min(b[2][0] for b in sel); y1 = min(b[2][1] for b in sel)
        x2 = max(b[2][2] for b in sel); y2 = max(b[2][3] for b in sel)
        cw, ch = (x2 - x1) * (1 + context) + 40, (y2 - y1) * (1 + context) + 40
        side = max(cw, ch, 160)
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        crop = (max(0, cx - side / 2), max(0, cy - side / 2), min(W, cx + side / 2), min(H, cy + side / 2))
    else:
        crop = (0, 0, W, H)
    d = ImageDraw.Draw(im)
    f = _font(max(12, int(W / 50)))
    for ln, c, (bx1, by1, bx2, by2) in boxes:
        hit = ln in lines
        if not hit and not highlight_all:
            continue
        col = COLORS.get(c, (255, 255, 255)) if hit else (150, 150, 150)
        d.rectangle([bx1, by1, bx2, by2], outline=col, width=4 if hit else 2)
        d.text((bx1 + 3, max(0, by1 - int(W / 45))), f"{short(names.get(c, str(c)))} L{ln}", fill=col, font=f)
    im = im.crop(tuple(int(v) for v in crop))
    im.thumbnail((tile, tile))
    canvas = Image.new("RGB", (tile, tile + 34), (20, 20, 20))
    canvas.paste(im, ((tile - im.width) // 2, 0))
    ImageDraw.Draw(canvas).text((4, tile + 2), title[:60], fill=(230, 230, 230), font=_font(12))
    return canvas


def cmd_review(a):
    root, audit = Path(a.root), Path(a.audit)
    names = read_names(root)
    fl = pd.read_csv(audit / "flags.csv", keep_default_na=False)
    out = Path(a.out or audit / "review")
    out.mkdir(parents=True, exist_ok=True)
    issues = a.issues.split(",") if a.issues else [i for i in fl.issue.unique() if i not in
                                                     ("OUT_OF_BOUNDS_SUBPIXEL", "PARSE_ERROR")]
    for issue in issues:
        sub = fl[fl.issue == issue]
        if sub.empty:
            continue
        if issue in ("LOOSE_BOX", "PAINT_IN_POTHOLE", "GROUP_BOX"):
            sub = sub.sort_values("metric", ascending=False)
        sub = sub.head(a.max_per_issue)
        tiles = []
        for row in sub.itertuples():
            if issue == "NEAR_DUP_IMAGE":
                (s1, s2), (i1, i2) = row.split.split("|"), row.image.split("|")
                for sp, st in ((s1, i1), (s2, i2)):
                    t = render_case(root, sp, st, [], names, tile=a.tile, context=10, title=f"{sp}/{st} d={row.metric}")
                    if t:
                        tiles.append(t)
                continue
            lines = [int(x) for x in str(row.lines).split(";") if x.strip().isdigit()]
            t = render_case(root, row.split, row.image, lines, names, tile=a.tile,
                            title=f"{row.split}/{row.image} {row.classes} {row.detail}")
            if t:
                tiles.append(t)
        if not tiles:
            continue
        cols = a.cols
        for page in range(0, len(tiles), cols * a.rows):
            chunk = tiles[page:page + cols * a.rows]
            rows = math.ceil(len(chunk) / cols)
            sheet = Image.new("RGB", (cols * a.tile, rows * (a.tile + 34)), (0, 0, 0))
            for k, t in enumerate(chunk):
                sheet.paste(t, ((k % cols) * a.tile, (k // cols) * (a.tile + 34)))
            p = out / f"{issue}_{page // (cols * a.rows) + 1:02d}.png"
            sheet.save(p)
            print("[review] wrote", p)


# --------------------------------------------------------------------------- #
# CLEAN
# --------------------------------------------------------------------------- #
def load_decisions(path: str | None) -> dict:
    """decisions.csv columns: split,image,line,action[,new_class][,new_box]
    action: keep | drop | relabel (new_class as id or name, e.g. 0 or D00)
            | adjust (new_box = "xc yc w h", normalised YOLO values)."""
    dec = defaultdict(dict)
    if not path:
        return dec
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            if not (row.get("action") or "").strip():
                continue  # not yet reviewed
            dec[(row["split"].strip(), row["image"].strip())][int(row["line"])] = (
                row["action"].strip().lower(), (row.get("new_class") or "").strip(),
                (row.get("new_box") or "").strip())
    return dec


def cmd_clean(a):
    src, dst = Path(a.root), Path(a.out)
    if dst.exists() and any(dst.iterdir()):
        sys.exit(f"[clean] {dst} exists and is not empty; choose a new folder")
    names = read_names(src)
    name_to_id = {short(v): k for k, v in names.items()} | {v: k for k, v in names.items()}
    nc = len(names)
    decisions = load_decisions(a.decisions)
    recs = load_dataset(src, nc)
    changes = []
    apply_splits = set(a.splits.split(","))
    decision_splits = set(a.decision_splits.split(","))

    def log(r, action, lines, old, new, reason):
        changes.append(dict(split=r.split, image=r.stem, action=action, lines=";".join(map(str, lines)),
                            old=" | ".join(old), new=" | ".join(new), reason=reason))

    for r in recs:
        (dst / r.split / "images").mkdir(parents=True, exist_ok=True)
        (dst / r.split / "labels").mkdir(parents=True, exist_ok=True)
        tgt = dst / r.split / "images" / r.img_path.name
        try:
            os.link(r.img_path, tgt)
        except OSError:
            shutil.copy2(r.img_path, tgt)
        boxes = list(r.boxes)
        if r.split in apply_splits:
            # 1) manual decisions (refer to original line numbers); by default not applied to test
            d = decisions.get((r.split, r.stem), {}) if r.split in decision_splits else {}
            kept = []
            for b in boxes:
                act, newc, newbox = d.get(b.line, ("keep", "", ""))
                if act == "adjust" and newbox:
                    xc, yc, w, h = map(float, newbox.split())
                    nb = Box(int(newc) if newc.isdigit() else (name_to_id[newc] if newc else b.cls), xc, yc, w, h, b.line)
                    log(r, "adjust", [b.line], [b.raw], [fmt(nb)], "manual decision")
                    kept.append(nb)
                    continue
                if act == "drop":
                    log(r, "drop", [b.line], [b.raw], [], "manual decision")
                    continue
                if act == "relabel":
                    c = int(newc) if newc.isdigit() else name_to_id[newc]
                    nb = Box(c, b.xc, b.yc, b.w, b.h, b.line)
                    log(r, "relabel", [b.line], [b.raw], [fmt(nb)], "manual decision")
                    b = nb
                kept.append(b)
            boxes = kept
            # 2a) doubled annotation sets
            pairs = doubled_pairs(boxes)
            if pairs:
                merged_boxes = []
                for i, j in pairs:
                    bi, bj = boxes[i], boxes[j]
                    p_, q_ = bi.xyxy(1, 1), bj.xyxy(1, 1)
                    m_ = [(p_[k] + q_[k]) / 2 for k in range(4)]
                    nb = Box(bi.cls, (m_[0] + m_[2]) / 2, (m_[1] + m_[3]) / 2, m_[2] - m_[0], m_[3] - m_[1], bi.line)
                    log(r, "merge_doubled", [bi.line, bj.line], [fmt(bi), fmt(bj)], [fmt(nb)],
                        "label file repeats its own boxes")
                    merged_boxes.append(nb)
                boxes = merged_boxes
            # 2b) automatic merge of remaining same-class duplicates
            merged = True
            while merged:
                merged = False
                for i in range(len(boxes)):
                    for j in range(i + 1, len(boxes)):
                        bi, bj = boxes[i], boxes[j]
                        if bi.cls == bj.cls and iou_xyxy(bi.xyxy(1, 1), bj.xyxy(1, 1)) >= a.dup_iou:
                            p, q = bi.xyxy(1, 1), bj.xyxy(1, 1)
                            m = [(p[k] + q[k]) / 2 for k in range(4)]
                            nb = Box(bi.cls, (m[0] + m[2]) / 2, (m[1] + m[3]) / 2, m[2] - m[0], m[3] - m[1],
                                     min(bi.line, bj.line))
                            log(r, "merge_duplicate", [bi.line, bj.line], [fmt(bi), fmt(bj)], [fmt(nb)],
                                f"same class, IoU >= {a.dup_iou}")
                            boxes = [b for k, b in enumerate(boxes) if k not in (i, j)] + [nb]
                            merged = True
                            break
                    if merged:
                        break
            # 3) optional cross-class policy
            if a.cross_policy == "drop_smaller":
                drop = set()
                for i in range(len(boxes)):
                    for j in range(i + 1, len(boxes)):
                        bi, bj = boxes[i], boxes[j]
                        if bi.cls != bj.cls and iou_xyxy(bi.xyxy(1, 1), bj.xyxy(1, 1)) >= a.cross_iou:
                            k = i if bi.w * bi.h < bj.w * bj.h else j
                            drop.add(k)
                for k in sorted(drop):
                    log(r, "drop_cross_class", [boxes[k].line], [fmt(boxes[k])], [], f"cross-class IoU >= {a.cross_iou}")
                boxes = [b for k, b in enumerate(boxes) if k not in drop]
            # 4) clip to image
            clipped = []
            for b in boxes:
                x1, y1, x2, y2 = b.xyxy(1, 1)
                cx1, cy1, cx2, cy2 = max(x1, 0.0), max(y1, 0.0), min(x2, 1.0), min(y2, 1.0)
                if (cx1, cy1, cx2, cy2) != (x1, y1, x2, y2):
                    nb = Box(b.cls, (cx1 + cx2) / 2, (cy1 + cy2) / 2, cx2 - cx1, cy2 - cy1, b.line)
                    if max(x2 - 1, y2 - 1, -x1, -y1) * max(r.W, r.H) > 0.5:  # log only visible changes
                        log(r, "clip", [b.line], [fmt(b)], [fmt(nb)], "box outside image")
                    b = nb
                clipped.append(b)
            boxes = sorted(clipped, key=lambda b: b.line)
        (dst / r.split / "labels" / f"{r.stem}.txt").write_text("".join(fmt(b) + "\n" for b in boxes))

    yaml = [f"path: {dst.resolve()}", "train: train/images", "val: val/images", "test: test/images",
            f"nc: {nc}", "names:"] + [f"  {k}: {v}" for k, v in sorted(names.items())]
    (dst / "data.yaml").write_text("\n".join(yaml) + "\n")
    pd.DataFrame(changes, columns=["split", "image", "action", "lines", "old", "new", "reason"]).to_csv(
        dst / "changes.csv", index=False)
    cnt = Counter((c["split"], c["action"]) for c in changes)
    print(f"[clean] wrote {dst}  ({len(changes)} logged changes)")
    for (sp, act), n in sorted(cnt.items()):
        print(f"   {sp:5s} {act:18s} {n}")


def fmt(b: Box) -> str:
    return f"{b.cls} {b.xc:.6f} {b.yc:.6f} {b.w:.6f} {b.h:.6f}"


# --------------------------------------------------------------------------- #
# TEMPLATE for manual review decisions
# --------------------------------------------------------------------------- #
SUGGEST = {
    "PAINT_IN_POTHOLE": lambda m: "drop (painted marking, not a pothole?)" if m >= 0.30 else "check: pothole or marking?",
    "CROSS_CLASS": lambda m: "keep ONE of the two boxes (same region, two classes)",
    "GROUP_BOX": lambda m: "keep / drop / split into individual damage boxes (adjust)",
    "ORIENT_MISMATCH": lambda m: "relabel D00<->D10 if the crack runs across/along the road",
    "LOOSE_BOX": lambda m: "adjust (tighten) if the damage fills only part of the box",
    "TINY_BOX": lambda m: "check: real damage or annotation slip?",
}


def cmd_template(a):
    fl = pd.read_csv(Path(a.audit) / "flags.csv", keep_default_na=False)
    rows = []
    for r in fl.itertuples():
        if r.issue not in SUGGEST:
            continue
        m = float(r.metric) if str(r.metric) not in ("", "nan") else float("nan")
        for ln in str(r.lines).split(";"):
            if ln.strip().isdigit():
                rows.append(dict(split=r.split, image=r.image, line=int(ln), issue=r.issue, classes=r.classes,
                                 detail=r.detail, suggested_action=SUGGEST[r.issue](m), action="", new_class="",
                                 new_box=""))
    df = pd.DataFrame(rows).drop_duplicates(subset=["split", "image", "line", "issue"])
    df = df.sort_values(["issue", "split", "image", "line"])
    out = Path(a.out or Path(a.audit) / "review_decisions_template.csv")
    df.to_csv(out, index=False)
    print(f"[template] {len(df)} boxes to review -> {out}")
    print("Fill the 'action' column with keep | drop | relabel | adjust (new_class / new_box as needed),")
    print("then run:  rdd_audit.py clean --root <dataset> --out <clean_dataset> --decisions <this csv>")
    print(df.issue.value_counts().to_string())


# --------------------------------------------------------------------------- #
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    pa = sub.add_parser("audit", help="find label problems (read-only)")
    pa.add_argument("--root", required=True)
    pa.add_argument("--out", default="audit_out")
    pa.add_argument("--imgsz", type=int, default=640, help="input size used for COCO size bins")
    pa.add_argument("--dup-iou", type=float, default=0.85)
    pa.add_argument("--cross-iou", type=float, default=0.70)
    pa.add_argument("--group-width", type=float, default=0.90, help="box width / image width")
    pa.add_argument("--group-area", type=float, default=0.40, help="box area / image area")
    pa.add_argument("--d00-max-wh", type=float, default=3.0, help="flag D00 boxes wider than this x height")
    pa.add_argument("--d10-max-hw", type=float, default=2.0, help="flag D10 boxes taller than this x width")
    pa.add_argument("--min-side", type=float, default=4.0, help="px at native resolution")
    pa.add_argument("--loose-pct", type=float, default=97.0, help="flag top (100-pct)%% loosest boxes per class")
    pa.add_argument("--paint-frac", type=float, default=0.10, help="flag D40 boxes with this share of paint pixels")
    pa.add_argument("--hash-frac", type=float, default=0.03, help="max dHash distance as a fraction of bits")
    pa.add_argument("--skip-loose", action="store_true")
    pa.add_argument("--skip-hash", action="store_true")
    pa.set_defaults(fn=cmd_audit)

    pr = sub.add_parser("review", help="render flagged cases as PNG contact sheets")
    pr.add_argument("--root", required=True)
    pr.add_argument("--audit", default="audit_out")
    pr.add_argument("--out", default=None)
    pr.add_argument("--issues", default="", help="comma list, default: all review-worthy issues")
    pr.add_argument("--max-per-issue", type=int, default=48)
    pr.add_argument("--tile", type=int, default=360)
    pr.add_argument("--cols", type=int, default=4)
    pr.add_argument("--rows", type=int, default=3)
    pr.set_defaults(fn=cmd_review)

    pt = sub.add_parser("template", help="write a CSV for manual review decisions from flags.csv")
    pt.add_argument("--audit", default="audit_out")
    pt.add_argument("--out", default=None)
    pt.set_defaults(fn=cmd_template)

    pc = sub.add_parser("clean", help="write a cleaned copy of the dataset")
    pc.add_argument("--root", required=True)
    pc.add_argument("--out", required=True)
    pc.add_argument("--decisions", default=None, help="CSV of manual decisions (split,image,line,action,new_class)")
    pc.add_argument("--dup-iou", type=float, default=0.85)
    pc.add_argument("--cross-iou", type=float, default=0.70)
    pc.add_argument("--cross-policy", choices=["keep", "drop_smaller"], default="keep")
    pc.add_argument("--splits", default="train,val,test", help="splits to which automatic fixes are applied")
    pc.add_argument("--decision-splits", default="train,val",
                    help="splits to which manual decisions are applied (keep test fixed for the main results; "
                         "use train,val,test for a separate 'relabelled test' evaluation)")
    pc.set_defaults(fn=cmd_clean)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()

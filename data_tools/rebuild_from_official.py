#!/usr/bin/env python3
"""
Rebuild the RDD2022-India YOLO labels from the official Pascal-VOC annotations.

Why: in the source dataset (aiswarya9302/RDD_2022India, and the augmented copy built from it) class 3 "D40_pothole"
holds no potholes. Matching every box against the official XML (7,706 images, all boxes matched with IoU >= 0.9):

    ours D00 = official D00 (1,555)     ours D10 = official D10 (68)     ours D20 = official D20 (2,021)
    ours D40 = official D44 white-line blur (1,062) + D01 longitudinal joint (179) + D43 crosswalk blur (57)
               + D11 transverse joint (45) + D50 manhole (28) + 'D0w0' (1)
    official D40 potholes (3,187): missing from the source dataset

This script writes labels with the standard CRDDC/GRDDC mapping (D00, D10, D20, D40 kept; D01, D11, D43, D44, D50
dropped) and keeps the dataset's own train/val/test split and its augmented copies.

    # 1) once, with the official XML (RDD2020 or RDD2022 India release, folder with India_XXXXXX.xml):
    #    writes the official 4-class labels for every image of the dataset (no review decisions) to a small zip
    python data_tools/rebuild_from_official.py build --xml-dir RDD2020/India/annotations/xmls \
        --root DATA/augmented --labels-zip data_tools/fixed_labels/india_labels_v2_official.zip

    # 2) anywhere (e.g. Kaggle): images from the dataset, labels from the zip, plus the reviewed decisions
    python data_tools/rebuild_from_official.py apply --root DATA/augmented \
        --labels-zip data_tools/fixed_labels/india_labels_v2_official.zip \
        --decisions data_tools/audit_results/label_decisions_v2.csv --out DATA/rdd_v2

Augmented copies (stem_augN) are small affine warps of their source image. Their transform is recovered by image
registration (OpenCV ECC); on the existing labels it reproduces the augmented boxes with median IoU 0.999.

Decisions CSV (coordinate keyed): split,image,class,xc,yc,w,h,action,new_class,case_id,source,reason, with the box
as in the official labels of the ORIGINAL image. action: drop | relabel (+ new_class) | keep (or empty). A decision
matches the box of the same class with IoU >= 0.9; augmented copies of that image get the same decision through the
recovered warp (IoU >= 0.8). Decisions are applied only to --decision-splits (default train,val), so the main test
set stays the official one; use train,val,test for a supplementary "relabelled test" copy. Every change is written to
<out>/changes_vs_official.csv.
"""
from __future__ import annotations

import argparse
import csv
import shutil
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from pathlib import Path

KEEP = {"D00": 0, "D10": 1, "D20": 2, "D40": 3}
NAMES = {0: "D00_longitudinal_crack", 1: "D10_transverse_crack", 2: "D20_alligator_crack", 3: "D40_pothole"}
SHORT = {v: k for k, v in KEEP.items()}


def iou(a, b):
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    iw, ih = max(0.0, min(ax2, bx2) - max(ax1, bx1)), max(0.0, min(ay2, by2) - max(ay1, by1))
    u = a[2] * a[3] + b[2] * b[3] - iw * ih
    return iw * ih / u if u > 0 else 0.0


def read_xml(p: Path):
    r = ET.parse(p).getroot()
    W, H = float(r.find("size/width").text), float(r.find("size/height").text)
    out = []
    for o in r.findall("object"):
        bb = o.find("bndbox")
        x1, y1, x2, y2 = (float(bb.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
        x1, x2 = max(0.0, min(x1, x2)), min(W, max(x1, x2))
        y1, y2 = max(0.0, min(y1, y2)), min(H, max(y1, y2))
        out.append((o.find("name").text.strip(), ((x1 + x2) / 2 / W, (y1 + y2) / 2 / H, (x2 - x1) / W, (y2 - y1) / H)))
    return out


def aug_transform(src_img: Path, aug_img: Path):
    """2x3 affine matrix mapping source pixel coordinates to augmented-image pixel coordinates (ECC)."""
    import cv2
    import numpy as np

    a = cv2.GaussianBlur(cv2.imread(str(src_img), 0).astype(np.float32) / 255, (5, 5), 0)
    b = cv2.GaussianBlur(cv2.imread(str(aug_img), 0).astype(np.float32) / 255, (5, 5), 0)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 300, 1e-7)
    M = np.eye(2, 3, dtype=np.float32)
    try:
        cc, M = cv2.findTransformECC(a, b, M, cv2.MOTION_AFFINE, crit, None, 5)
    except cv2.error:  # large shift: estimate at quarter scale first, then refine at full resolution
        f = 0.25
        sa, sb = (cv2.GaussianBlur(cv2.resize(x, None, fx=f, fy=f, interpolation=cv2.INTER_AREA), (5, 5), 0) for x in (a, b))
        _, m = cv2.findTransformECC(sa, sb, np.eye(2, 3, dtype=np.float32), cv2.MOTION_AFFINE, crit, None, 5)
        M = m.copy()
        M[:, 2] /= f
        cc, M = cv2.findTransformECC(a, b, M, cv2.MOTION_AFFINE, crit, None, 5)
    return M, float(cc), a.shape[1], a.shape[0]


def warp_box(box, M, W, H):
    import numpy as np

    xc, yc, w, h = box
    xs, ys = [(xc - w / 2) * W, (xc + w / 2) * W], [(yc - h / 2) * H, (yc + h / 2) * H]
    q = M @ np.array([[x, y, 1.0] for x in xs for y in ys]).T
    x1, y1 = float(np.clip(q[0].min(), 0, W)), float(np.clip(q[1].min(), 0, H))
    x2, y2 = float(np.clip(q[0].max(), 0, W)), float(np.clip(q[1].max(), 0, H))
    return ((x1 + x2) / 2 / W, (y1 + y2) / 2 / H, (x2 - x1) / W, (y2 - y1) / H)


def load_decisions(path):
    dec = {}
    if not path:
        return dec
    for r in csv.DictReader(open(path, newline="")):
        if not r.get("action") or r["action"].strip() == "keep":
            continue
        box = tuple(float(r[k]) for k in ("xc", "yc", "w", "h"))
        dec.setdefault(r["image"], []).append(dict(r, box=box, cls=KEEP[r["class"].strip()[:3]]))
    return dec


def images_of(root: Path):
    for split in ("train", "val", "test"):
        d = root / split / "images"
        if d.exists():
            for p in sorted(d.iterdir()):
                if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
                    yield split, p


def source_image(root: Path, src: str, suffix: str):
    for s in ("train", "val", "test"):
        p = root / s / "images" / f"{src}{suffix}"
        if p.exists():
            return p
    raise SystemExit(f"source image {src}{suffix} not found under {root}")


def parse(txt: str):
    return [[int(l.split()[0]), tuple(float(v) for v in l.split()[1:5])] for l in txt.splitlines() if l.strip()]


def fmt(boxes):
    return "".join(f"{c} {b[0]:.6f} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f}\n" for c, b in boxes)


def apply_decisions(boxes, split, stem, decs, warp, changes):
    """Apply the decisions recorded on the source image to `boxes` (in place). `warp` maps a source box into this
    image (identity for originals, the recovered affine warp for augmented copies)."""
    aug = "_aug" in stem
    for d in decs:
        db = warp(d["box"])
        cand = [(iou(db, b), k) for k, (c, b) in enumerate(boxes) if c == d["cls"]]
        best, k = max(cand, default=(0.0, None))
        if best < (0.8 if aug else 0.9):
            print(f"[warn] decision not matched: {split}/{stem} {d['class']} {d['box']} (best IoU {best:.2f})")
            continue
        old = f"{SHORT[boxes[k][0]]} " + " ".join(f"{v:.4f}" for v in boxes[k][1])
        if d["action"] == "drop":
            boxes[k][0] = None
            changes.append((split, stem, "drop", old, "", d.get("case_id", ""), d.get("reason", "")))
        elif d["action"] == "relabel":
            boxes[k][0] = KEEP[d["new_class"].strip()[:3]]
            changes.append((split, stem, "relabel", old, d["new_class"], d.get("case_id", ""), d.get("reason", "")))
        else:
            raise SystemExit(f"unknown action {d['action']!r} (use drop, relabel or keep)")
    boxes[:] = [b for b in boxes if b[0] is not None]


def write_yaml(out: Path):
    (out / "data.yaml").write_text(f"path: {out.resolve()}\ntrain: train/images\nval: val/images\ntest: test/images\n"
                                   "nc: 4\nnames:\n" + "".join(f"  {k}: {v}\n" for k, v in NAMES.items()))


def place_image(src: Path, dst: Path, copy: bool):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if copy:
        shutil.copy2(src, dst)
    else:
        dst.symlink_to(src.resolve())


def write_dataset(root: Path, out: Path, labels: dict, decisions, dsplits, copy_images=False, warps=None):
    """labels: {(split, stem): label text with the official boxes}. Writes images + labels + data.yaml to `out`,
    applying the reviewed decisions to `dsplits`."""
    dec = load_decisions(decisions)
    warps = dict(warps or {})
    changes, n_dec_imgs = [], 0
    imgs = dict(((s, p.stem), p) for s, p in images_of(root))
    if set(imgs) != set(labels):
        miss = sorted(set(imgs) ^ set(labels))[:5]
        raise SystemExit(f"images and labels do not match ({len(imgs)} vs {len(labels)}), e.g. {miss}: "
                         "is --root the matching dataset?")
    cnt = Counter()
    for (split, stem), img in sorted(imgs.items()):
        boxes = parse(labels[(split, stem)])
        src = stem.split("_aug")[0]
        if split in dsplits and dec.get(src):
            n_dec_imgs += 1
            if stem == src:
                warp = lambda b: b
            else:
                if stem not in warps:
                    M, cc, W, H = aug_transform(source_image(root, src, img.suffix), img)
                    warps[stem] = (M, W, H)
                M, W, H = warps[stem]
                warp = lambda b, M=M, W=W, H=H: warp_box(b, M, W, H)
            apply_decisions(boxes, split, stem, dec[src], warp, changes)
        for c, _ in boxes:
            cnt[c] += 1
        place_image(img, out / split / "images" / img.name, copy_images)
        p = out / split / "labels" / f"{stem}.txt"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(fmt(boxes))
    write_yaml(out)
    with open(out / "changes_vs_official.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["split", "image", "action", "old", "new_class", "case_id", "reason"])
        w.writerows(changes)
    n_dec = sum(len(v) for v in dec.values())
    print(f"[dataset] {len(imgs)} images -> {out}; boxes {dict((SHORT[k], v) for k, v in sorted(cnt.items()))}")
    if decisions:
        print(f"[dataset] decisions: {n_dec} in {decisions}; {len(changes)} boxes changed "
              f"(splits {','.join(sorted(dsplits))}, incl. augmented copies); see changes_vs_official.csv")


def cmd_build(a):
    root, xml_dir = Path(a.root), Path(a.xml_dir)
    dropped, labels, warps = Counter(), {}, {}
    for split, img in images_of(root):
        stem = img.stem
        src = stem.split("_aug")[0]
        x = xml_dir / f"{src}.xml"
        if not x.exists():
            raise SystemExit(f"no official annotation for {src} ({x})")
        boxes = []
        for name, b in read_xml(x):
            c = KEEP.get(name)
            if c is None:
                dropped[name] += 1
                continue
            boxes.append([c, b])
        if stem != src:  # augmented copy: carry the official boxes through the recovered warp
            M, cc, W, H = aug_transform(source_image(root, src, img.suffix), img)
            if cc < 0.9:
                print(f"[warn] {stem}: weak registration (cc={cc:.3f})")
            warps[stem] = (M, W, H)
            boxes = [[c, warp_box(b, M, W, H)] for c, b in boxes]
        labels[(split, stem)] = fmt([[c, b] for c, b in boxes if b[2] * b[3] > 1e-6])
    kept = Counter(l.split()[0] for t in labels.values() for l in t.splitlines())
    print(f"[build] {len(labels)} images; official boxes kept {dict((SHORT[int(k)], v) for k, v in sorted(kept.items()))}")
    print(f"[build] official boxes dropped (not part of the 4-class task): {dict(dropped)}")
    Path(a.labels_zip).parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(a.labels_zip, "w", zipfile.ZIP_DEFLATED) as z:
        for (split, stem), txt in sorted(labels.items()):
            z.writestr(f"{split}/labels/{stem}.txt", txt)
    print("[build] wrote", a.labels_zip, "(official labels, no review decisions)")
    if a.out:
        write_dataset(root, Path(a.out), labels, a.decisions, set(a.decision_splits.split(",")), a.copy_images, warps)


def read_labels(path) -> dict:
    """{(split, stem): label text} from the labels zip, or from the folder Kaggle makes of it.

    Kaggle unpacks every .zip inside an uploaded dataset into a folder of the same name (without .zip), so
    <path> may be missing while <path without .zip>/<split>/labels/*.txt exists."""
    p = Path(path)
    if not p.exists() and p.suffix == ".zip" and p.with_suffix("").is_dir():
        p = p.with_suffix("")
    labels = {}
    if p.is_dir():
        for f in sorted(p.glob("*/labels/*.txt")):
            labels[(f.parent.parent.name, f.stem)] = f.read_text()
    else:
        with zipfile.ZipFile(p) as z:
            for n in z.namelist():
                if n.endswith(".txt"):
                    split, _, f = n.split("/")
                    labels[(split, Path(f).stem)] = z.read(n).decode()
    if not labels:
        raise SystemExit(f"no <split>/labels/*.txt in {path}")
    return labels


def cmd_apply(a):
    labels = read_labels(a.labels_zip)
    write_dataset(Path(a.root), Path(a.out), labels, a.decisions, set(a.decision_splits.split(",")), a.copy_images)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--xml-dir", required=True)
    b.add_argument("--root", required=True, help="dataset whose images and split are kept (e.g. the augmented one)")
    b.add_argument("--labels-zip", required=True, help="output: official 4-class labels for every image (no decisions)")
    b.add_argument("--out", default=None, help="also write the dataset here (images symlinked)")
    b.add_argument("--decisions", default=None)
    b.add_argument("--decision-splits", default="train,val")
    b.add_argument("--copy-images", action="store_true", help="copy instead of symlink")
    b.set_defaults(fn=cmd_build)
    p = sub.add_parser("apply")
    p.add_argument("--root", required=True)
    p.add_argument("--labels-zip", required=True, help="labels zip, or the folder Kaggle unpacks it into")
    p.add_argument("--out", required=True)
    p.add_argument("--decisions", default=None, help="reviewed decisions CSV (omit for the official labels)")
    p.add_argument("--decision-splits", default="train,val",
                   help="splits the decisions are applied to; train,val,test for a 'relabelled test' copy")
    p.add_argument("--copy-images", action="store_true")
    p.set_defaults(fn=cmd_apply)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()

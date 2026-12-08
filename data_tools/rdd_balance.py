#!/usr/bin/env python3
"""Merge classes of a YOLO dataset and balance it by augmenting one class, in the train split only.

Made for the rectified RDD2022 India data (yolo4/: D00, D10, D20, D40):

    python data_tools/rdd_balance.py --src rectified/yolo4 --out rdd_2class \
        --map '{"D00": "crack", "D10": "crack", "D20": "crack", "D40": "pothole"}' \
        --augment pothole --balance-by images --target-ratio 1.0 --max-box-ratio 1.25 --max-copies 2

1. Merge: every split is relabelled with --map (old class -> new class; null drops the class). Boxes of one new
   class that now cover the same region (IoU >= --dedup-iou) are merged into their union.
2. Balance (train only): augmented copies of images that contain the --augment class are added until that class
   reaches --target-ratio x the largest other class, counted in images (--balance-by images) or boxes. Only images
   without any other class are copied, so the other classes do not grow; with --balance-by boxes, images where the
   class has more boxes than all other classes together are used after those. Copies stop early if the class
   would exceed --max-box-ratio x the other class in boxes, and no image gets more than --max-copies.
   Each copy gets a geometric change (horizontal flip and/or a zoom crop that never cuts a box) plus colour,
   blur/noise and JPEG-quality changes. val/ and test/ are never augmented, so scores stay comparable.
3. Optional --max-bg-fraction: train images without any box are dropped at random until they are at most that
   share of train.

Writes {train,val,test}/{images,labels}, data.yaml, stats.md, augment_log.csv, samples_aug.jpg.
Needs numpy and Pillow.
"""
import argparse
import csv
import json
import math
import os
import random
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps

SPLITS = ("train", "val", "test")
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")
PALETTE = [(255, 60, 60), (200, 90, 255), (0, 220, 255), (255, 210, 0), (60, 220, 60)]


# --------------------------------------------------------------------------- reading
def read_names(yaml_path: Path) -> dict:
    """Class names from an Ultralytics data.yaml (dict or list form)."""
    try:
        import yaml
        names = yaml.safe_load(open(yaml_path))["names"]
    except ImportError:  # tiny fallback for the "names:\n  0: x" form this project writes
        names, on = {}, False
        for line in open(yaml_path):
            if line.startswith("names:"):
                on = True
            elif on and line.startswith((" ", "\t")) and ":" in line:
                k, v = line.split(":", 1)
                names[int(k)] = v.strip().strip("'\"")
            elif on:
                break
    return dict(enumerate(names)) if isinstance(names, list) else {int(k): v for k, v in names.items()}


def read_labels(p: Path) -> list:
    """[(cls, xc, yc, w, h)] normalised; a missing file means no boxes."""
    if not p.exists():
        return []
    out = []
    for line in p.read_text().splitlines():
        v = line.split()
        if len(v) >= 5:
            out.append((int(float(v[0])), *map(float, v[1:5])))
    return out


def label_text(boxes) -> str:
    return "".join(f"{c} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n" for c, xc, yc, w, h in boxes)


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def to_xyxy(b):
    c, xc, yc, w, h = b
    return c, xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2


def to_yolo(c, x1, y1, x2, y2):
    return c, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1


# --------------------------------------------------------------------------- merge
def build_map(names: dict, mapping: dict):
    """Old id -> new id (None = drop) and the new names, in the order they first appear in `mapping`."""
    new_names = []
    for v in mapping.values():
        if v is not None and v not in new_names:
            new_names.append(v)
    old2new = {}
    for i, n in names.items():
        key = n if n in mapping else n.split("_")[0]
        if key not in mapping:
            raise SystemExit(f"class '{n}' (id {i}) is not in --map; map it to a new class or to null")
        old2new[i] = None if mapping[key] is None else new_names.index(mapping[key])
    return old2new, new_names


def merge_boxes(boxes, old2new, dedup_iou=0.7):
    """Relabel, then merge boxes of one new class that overlap with IoU >= dedup_iou into their union."""
    cur = [(old2new[c], x1, y1, x2, y2) for c, x1, y1, x2, y2 in map(to_xyxy, boxes) if old2new.get(c) is not None]
    merged = 0
    changed = True
    while changed:
        changed = False
        for i in range(len(cur)):
            for j in range(i + 1, len(cur)):
                if cur[i][0] == cur[j][0] and iou(cur[i][1:], cur[j][1:]) >= dedup_iou:
                    a, b = cur[i], cur[j]
                    cur[i] = (a[0], min(a[1], b[1]), min(a[2], b[2]), max(a[3], b[3]), max(a[4], b[4]))
                    cur.pop(j)
                    merged += 1
                    changed = True
                    break
            if changed:
                break
    return [to_yolo(*b) for b in cur], merged


# --------------------------------------------------------------------------- plan
def counts(labels: dict, nc: int):
    """Images containing each class, boxes of each class, background images."""
    img, box, bg = Counter(), Counter(), 0
    for bs in labels.values():
        cs = [b[0] for b in bs]
        if not cs:
            bg += 1
        box.update(cs)
        img.update(set(cs))
    return {"images": [img[c] for c in range(nc)], "boxes": [box[c] for c in range(nc)], "background": bg,
            "total": len(labels)}


def plan_copies(labels: dict, nc: int, target: int, by="images", ratio=1.0, max_box_ratio=1.25, max_copies=2, seed=0):
    """Which images to copy (list of stems, repeated for a 2nd copy). Greedy, seeded, explained in the module doc."""
    st = counts(labels, nc)
    img, box = list(st["images"]), list(st["boxes"])
    others = [c for c in range(nc) if c != target]
    if not others:
        return [], "only one class: nothing to balance"
    rng = random.Random(seed)
    alone = [s for s, bs in labels.items() if bs and all(b[0] == target for b in bs)]
    # a copy of an image that also holds other classes grows those too: only worth it for boxes, and only if the
    # target class dominates the image (for images it would add one image to both sides)
    mixed = [s for s, bs in labels.items() if by == "boxes" and s not in alone
             and 2 * sum(b[0] == target for b in bs) > len(bs)]
    rng.shuffle(alone)
    rng.shuffle(mixed)
    metric = img if by == "images" else box

    def done():
        return metric[target] >= ratio * max(metric[c] for c in others)
    plan, why = [], "every candidate image has its maximum number of copies"
    for _ in range(max_copies):
        for s in alone + mixed:
            if done():
                return plan, f"{by} ratio reached {ratio}"
            bs = labels[s]
            add = Counter(b[0] for b in bs)
            if max_box_ratio and box[target] + add[target] > max_box_ratio * max(box[c] + add[c] for c in others):
                why = f"stopped at the box limit ({max_box_ratio} x the other class)"
                continue
            plan.append(s)
            for c in add:
                img[c] += 1
                box[c] += add[c]
    return plan, ("target reached" if done() else why)


# --------------------------------------------------------------------------- augment
def pick_crop(boxes_px, W, H, rng, target, tries=60, smin=0.70, smax=0.90, keep=0.8):
    """A zoom window (same aspect as the image) that cuts no box: every box of `target` stays (>= `keep` inside),
    every other box is >= `keep` inside or fully outside. None if no such window is found."""
    for _ in range(tries):
        s = rng.uniform(smin, smax)
        cw, ch = W * s, H * s
        x0, y0 = rng.uniform(0, W - cw), rng.uniform(0, H - ch)
        win = (x0, y0, x0 + cw, y0 + ch)
        ok = True
        for c, x1, y1, x2, y2 in boxes_px:
            area = max(1e-9, (x2 - x1) * (y2 - y1))
            vis = max(0.0, min(x2, win[2]) - max(x1, win[0])) * max(0.0, min(y2, win[3]) - max(y1, win[1])) / area
            if (0 < vis < keep) or (c == target and vis < keep):
                ok = False
                break
        if ok:
            return win
    return None


def augment(im: Image.Image, boxes_px, rng: random.Random, geo: str, target: int):
    """geo: 'flip', 'crop' or 'flip+crop'. Returns image, boxes (pixels), list of operations, JPEG quality."""
    W, H = im.size
    ops = []
    if "crop" in geo:
        win = pick_crop(boxes_px, W, H, rng, target)
        if win:
            sx, sy = W / (win[2] - win[0]), H / (win[3] - win[1])
            im = im.crop(tuple(int(round(v)) for v in win)).resize((W, H), Image.BICUBIC)
            nb = []
            for c, x1, y1, x2, y2 in boxes_px:
                a = (max(x1, win[0]), max(y1, win[1]), min(x2, win[2]), min(y2, win[3]))
                if a[2] > a[0] and a[3] > a[1]:
                    nb.append((c, (a[0] - win[0]) * sx, (a[1] - win[1]) * sy, (a[2] - win[0]) * sx, (a[3] - win[1]) * sy))
            boxes_px = nb
            ops.append(f"zoom{(win[2] - win[0]) / W:.2f}")
        elif "flip" not in geo:
            geo = "flip"   # no clean crop: flip instead, so every copy has a geometric change
    if "flip" in geo:
        im = ImageOps.mirror(im)
        boxes_px = [(c, W - x2, y1, W - x1, y2) for c, x1, y1, x2, y2 in boxes_px]
        ops.append("hflip")
    b, k, s = rng.uniform(0.75, 1.25), rng.uniform(0.75, 1.25), rng.uniform(0.7, 1.3)
    im = ImageEnhance.Color(ImageEnhance.Contrast(ImageEnhance.Brightness(im).enhance(b)).enhance(k)).enhance(s)
    ops.append(f"bright{b:.2f},contrast{k:.2f},sat{s:.2f}")
    u = rng.random()
    if u < 0.25:
        r = rng.uniform(0.4, 1.2)
        im = im.filter(ImageFilter.GaussianBlur(r))
        ops.append(f"blur{r:.1f}")
    elif u < 0.5:
        sd = rng.uniform(3, 8)
        a = np.asarray(im, np.float32) + np.random.default_rng(rng.randrange(1 << 30)).normal(0, sd, (H, W, 3))
        im = Image.fromarray(a.clip(0, 255).astype(np.uint8))
        ops.append(f"noise{sd:.1f}")
    q = rng.randint(70, 95)
    ops.append(f"jpeg{q}")
    return im, boxes_px, ops, q


# --------------------------------------------------------------------------- report
def stats_table(rows, names):
    L = ["| split | stage | images | no damage | " + " | ".join(f"images with {n}" for n in names) + " | "
         + " | ".join(f"{n} boxes" for n in names) + " |",
         "|---|---|---:|---:|" + "---:|" * (2 * len(names))]
    for sp, stage, st in rows:
        L.append(f"| {sp} | {stage} | {st['total']} | {st['background']} ({st['background'] / max(1, st['total']):.0%}) | "
                 + " | ".join(str(v) for v in st["images"]) + " | " + " | ".join(str(v) for v in st["boxes"]) + " |")
    return "\n".join(L)


def draw(im, boxes_px, names, tile):
    im = im.copy()
    d = ImageDraw.Draw(im)
    for c, x1, y1, x2, y2 in boxes_px:
        col = PALETTE[c % len(PALETTE)]
        d.rectangle([x1, y1, x2, y2], outline=col, width=4)
        d.text((x1 + 3, y1 + 2), names[c], fill=col)
    return im.resize((tile, tile))


def _place(src: Path, dst: Path):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


# --------------------------------------------------------------------------- main
def run(a):
    src, out = Path(a.src), Path(a.out)
    names = read_names(src / "data.yaml")
    old2new, new_names = build_map(names, json.loads(a.map))
    nc = len(new_names)
    if a.augment != "auto" and a.augment not in new_names:
        raise SystemExit(f"--augment {a.augment!r} is not one of the new classes {new_names}")
    if out.exists():
        shutil.rmtree(out)
    data, merged = {}, Counter()
    for sp in SPLITS:
        idir = src / sp / "images"
        if not idir.is_dir():
            continue
        imgs = sorted(p for p in idir.iterdir() if p.suffix.lower() in IMG_EXT)
        data[sp] = {}
        for p in imgs:
            bs, m = merge_boxes(read_labels(src / sp / "labels" / f"{p.stem}.txt"), old2new, a.dedup_iou)
            data[sp][p.stem] = (p, bs)
            merged[sp] += m
    rows = [(sp, "merged", counts({s: v[1] for s, v in d.items()}, nc)) for sp, d in data.items()]

    # plan the copies (train only)
    train = {s: v[1] for s, v in data["train"].items()}
    st = counts(train, nc)
    metric = st["images"] if a.balance_by == "images" else st["boxes"]
    target = new_names.index(a.augment) if a.augment != "auto" else int(np.argmin(metric))
    plan, why = plan_copies(train, nc, target, a.balance_by, a.target_ratio, a.max_box_ratio or None, a.max_copies, a.seed)

    # write val/test unchanged (labels merged), train originals, then the copies
    for sp, d in data.items():
        (out / sp / "images").mkdir(parents=True, exist_ok=True)
        (out / sp / "labels").mkdir(parents=True, exist_ok=True)
    dropped_bg = []
    if a.max_bg_fraction is not None:
        bg = sorted(s for s, bs in train.items() if not bs)
        n_obj = len(train) - len(bg) + len(plan)
        allow = int(math.floor(a.max_bg_fraction / max(1e-9, 1 - a.max_bg_fraction) * n_obj))
        if len(bg) > allow:
            dropped_bg = sorted(random.Random(a.seed).sample(bg, len(bg) - allow))
    drop = set(dropped_bg)
    for sp, d in data.items():
        for s, (p, bs) in d.items():
            if sp == "train" and s in drop:
                continue
            _place(p, out / sp / "images" / p.name)
            (out / sp / "labels" / f"{s}.txt").write_text(label_text(bs))
    rng = random.Random(a.seed + 1)
    log, seen, samples, aug_labels, first_geo = [], Counter(), [], {}, {}
    geos = ["flip", "crop", "flip+crop"]
    show = set(random.Random(a.seed + 2).sample(range(len(plan)), min(a.samples, len(plan))))
    for n_plan, s in enumerate(plan):
        p, bs = data["train"][s]
        k = seen[s] = seen[s] + 1
        with Image.open(p) as im0:
            im = ImageOps.exif_transpose(im0).convert("RGB")
        W, H = im.size
        px = [(c, x1 * W, y1 * H, x2 * W, y2 * H) for c, x1, y1, x2, y2 in map(to_xyxy, bs)]
        if k == 1:
            geo = first_geo[s] = rng.choice(geos)
        else:   # a different geometric change for each copy of the same image
            geo = geos[(geos.index(first_geo[s]) + k - 1) % 3]
        aim, apx, ops, q = augment(im, px, rng, geo, target)
        name = f"{s}_aug{k}"
        aim.save(out / "train" / "images" / f"{name}.jpg", quality=q)
        nb = [to_yolo(c, x1 / W, y1 / H, x2 / W, y2 / H) for c, x1, y1, x2, y2 in apx]
        (out / "train" / "labels" / f"{name}.txt").write_text(label_text(nb))
        aug_labels[name] = nb
        cnt = Counter(b[0] for b in nb)
        log.append({"image": name, "source": s, "ops": " ".join(ops), **{f"{n}_boxes": cnt[i] for i, n in enumerate(new_names)}})
        if n_plan in show:
            samples.append((im, px, aim, apx, name))

    # outputs
    (out / "data.yaml").write_text("train: train/images\nval: val/images\ntest: test/images\n"
                                   f"nc: {nc}\nnames:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(new_names)))
    with open(out / "augment_log.csv", "w", newline="") as fh:
        cols = ["image", "source", "ops"] + [f"{n}_boxes" for n in new_names]
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(log)
    final = {s: v[1] for s, v in data["train"].items() if s not in drop}
    final.update(aug_labels)
    rows.insert(1, ("train", "balanced", counts(final, nc)))
    st2 = rows[1][2]
    tn = new_names[target]
    oth = [c for c in range(nc) if c != target]
    rep = [f"# RDD2022 India, {nc} classes, train balanced", "",
           "Class map: " + ", ".join(f"{names[i]} -> {new_names[j] if j is not None else 'dropped'}" for i, j in old2new.items()),
           f"Boxes merged because two old classes covered the same region (IoU >= {a.dedup_iou}): "
           + ", ".join(f"{sp} {merged[sp]}" for sp in data), "",
           f"Augmented class: **{tn}**, balanced by {a.balance_by}, target ratio {a.target_ratio}, box limit "
           f"{a.max_box_ratio or 'none'}, at most {a.max_copies} copies per image. {len(plan)} augmented train images "
           f"from {len(set(plan))} source images ({why}).",
           f"Train ratio {tn} / {', '.join(new_names[c] for c in oth)}: images {st['images'][target]}/{max(st['images'][c] for c in oth)}"
           f" = {st['images'][target] / max(1, max(st['images'][c] for c in oth)):.2f} -> "
           f"{st2['images'][target] / max(1, max(st2['images'][c] for c in oth)):.2f}; boxes "
           f"{st['boxes'][target] / max(1, max(st['boxes'][c] for c in oth)):.2f} -> "
           f"{st2['boxes'][target] / max(1, max(st2['boxes'][c] for c in oth)):.2f}.",
           (f"Train images without damage dropped (--max-bg-fraction {a.max_bg_fraction}): {len(dropped_bg)}."
            if a.max_bg_fraction is not None else "Train images without damage: all kept."), "",
           stats_table(rows, new_names), "",
           "val and test are not augmented (only relabelled), so their scores stay comparable with other runs.",
           "Each augmented image is in `augment_log.csv` with its source image and the operations used; its name ends in "
           "`_augN`.", ""]
    (out / "stats.md").write_text("\n".join(rep))
    if samples:
        tile = 300
        sheet = Image.new("RGB", (4 * tile, ((len(samples) + 1) // 2) * tile), "white")
        for j, (im, px, aim, apx, name) in enumerate(samples):
            x, y = (j % 2) * 2 * tile, (j // 2) * tile
            sheet.paste(draw(im, px, new_names, tile), (x, y))
            t = draw(aim, apx, new_names, tile)
            ImageDraw.Draw(t).text((4, 4), name, fill=(255, 255, 0))
            sheet.paste(t, (x + tile, y))
        sheet.save(out / "samples_aug.jpg", quality=88)
    print("\n".join(rep))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", required=True, help="YOLO dataset folder with data.yaml and train/ val/ test/")
    ap.add_argument("--out", required=True)
    ap.add_argument("--map", default='{"D00": "crack", "D10": "crack", "D20": "crack", "D40": "pothole"}',
                    help="JSON old class (full name or code before '_') -> new class; null drops it")
    ap.add_argument("--dedup-iou", type=float, default=0.7)
    ap.add_argument("--augment", default="auto", help="new class to augment, or auto (the smaller one in train)")
    ap.add_argument("--balance-by", choices=["images", "boxes"], default="images")
    ap.add_argument("--target-ratio", type=float, default=1.0)
    ap.add_argument("--max-box-ratio", type=float, default=1.25, help="0 = no limit")
    ap.add_argument("--max-copies", type=int, default=2)
    ap.add_argument("--max-bg-fraction", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--samples", type=int, default=8, help="pairs (original, augmented) in samples_aug.jpg")
    run(ap.parse_args(argv))


if __name__ == "__main__":
    main()

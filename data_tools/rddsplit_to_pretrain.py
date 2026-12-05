#!/usr/bin/env python3
"""
Pretraining set (4 classes, no India) from a YOLO-format copy of RDD2022 that was re-split into train/val/test,
for example the Kaggle dataset whose folder is RDD_SPLIT/{train,val,test}/{images,labels} with file names
<Country>_<id>.jpg (China_Drone_, China_MotorBike_, Czech_, India_, Japan_, Norway_, United_States_).

The images and boxes are the official RDD2022 training data (Arya et al., Geoscience Data Journal 2024): the
image count per country over the three splits equals the official training set (Japan 10,506, Czech 2,829,
Norway 8,161, United_States 4,805, China 4,378 = Drone 2,401 + MotorBike 1,977, India 7,706).
Class ids in that copy:
    0 = D00 longitudinal crack, 1 = D10 transverse crack, 2 = D20 alligator crack, 4 = D40 pothole,
    3 = other marks (white-line / crosswalk blur, manholes, repairs ...), which are dropped.
Evidence for the mapping: Czech's per-id box counts in the train split, scaled to all Czech images
(983, 397, 182, 192 for ids 0, 1, 2, 4), agree with the official Czech XML annotations (D00 988, D10 399, D20 161,
D40 197) within sampling error; id 3 never occurs in
Czech, Norway or United_States; India id 4 matches the 3,187 official potholes. The script stops if id 3 shows
up in Czech, Norway or United_States, because the copy would then use a different mapping.

All three splits of the chosen countries are used: India is never included, so no India image is seen.
China_Drone (top-down UAV views) is left out by default. Large images are downscaled (longest side --max-side);
YOLO labels are normalised, so they stay valid.

    python data_tools/rddsplit_to_pretrain.py --root /kaggle/input/.../RDD_SPLIT --out /kaggle/working/pre
"""
from __future__ import annotations

import argparse
import random
import shutil
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

CLASS_MAP = {0: 0, 1: 1, 2: 2, 4: 3}       # id 3 (other marks) is dropped
NAMES = {0: "D00_longitudinal_crack", 1: "D10_transverse_crack", 2: "D20_alligator_crack", 3: "D40_pothole"}
DEFAULT = ["Japan", "Czech", "Norway", "United_States", "China_MotorBike"]
NO_OTHER_MARKS = ("Czech", "Norway", "United_States")   # countries whose official labels have no id-3 classes


def split_dirs(root: Path, splits) -> list[Path]:
    """<root>/<split> folders holding images/ and labels/, also one or two levels deeper (e.g. root/RDD_SPLIT/train)."""
    out = []
    for s in splits:
        for pat in (s, f"*/{s}", f"*/*/{s}"):
            hit = [d for d in sorted(root.glob(pat)) if (d / "images").is_dir() and (d / "labels").is_dir()]
            if hit:
                out.append(hit[0])
                break
    return out


def country_of(stem: str, countries) -> str | None:
    return next((c for c in countries if stem.startswith(c + "_")), None)


def save_image(src: Path, dst: Path, max_side: int):
    with Image.open(src) as im:
        W, H = im.size
        if max(W, H) <= max_side:
            shutil.copy2(src, dst)
            return
        s = max_side / max(W, H)
        im.convert("RGB").resize((round(W * s), round(H * s)), Image.BILINEAR).save(dst, quality=92)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="folder holding train/ val/ test/ (or one level above, e.g. RDD_SPLIT)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--countries", nargs="*", default=DEFAULT)
    ap.add_argument("--splits", nargs="*", default=["train", "val", "test"])
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--max-side", type=int, default=1280)
    ap.add_argument("--background-frac", type=float, default=0.3,
                    help="keep this fraction of images without any of the 4 classes (hard negatives)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if "India" in a.countries:
        raise SystemExit("India must not be in a pretraining set for a model evaluated on RDD2022-India")
    root, out = Path(a.root), Path(a.out)
    dirs = split_dirs(root, a.splits)
    if not dirs:
        raise SystemExit(f"no {'/'.join(a.splits)} folders with images/ and labels/ under {root}")
    rng = random.Random(a.seed)
    raw, kept, items = Counter(), Counter(), []
    for d in dirs:
        print("reading", d)
        for lp in sorted((d / "labels").glob("*.txt")):
            c = country_of(lp.stem, a.countries)
            if c is None:
                continue
            ip = next((d / "images" / f"{lp.stem}{e}" for e in (".jpg", ".jpeg", ".png")
                       if (d / "images" / f"{lp.stem}{e}").exists()), None)
            if ip is None:
                continue
            lines = []
            for ln in lp.read_text().splitlines():
                p = ln.split()
                if len(p) != 5:
                    continue
                k = int(float(p[0]))
                raw[(c, k)] += 1
                if k in CLASS_MAP:
                    lines.append(" ".join([str(CLASS_MAP[k])] + p[1:]))
            if not lines and rng.random() > a.background_frac:
                continue
            items.append((c, ip, lines))
    bad = {c: raw[(c, 3)] for c in NO_OTHER_MARKS if raw[(c, 3)]}
    if bad or any(k not in (0, 1, 2, 3, 4) for _, k in raw):
        raise SystemExit(f"unexpected class ids {sorted({k for _, k in raw})} (id 3 in {bad}): this copy does not use "
                         "the 0=D00 1=D10 2=D20 3=other 4=D40 mapping; check it before using it")
    if not items:
        raise SystemExit(f"no images of {a.countries} under {root}")
    rng.shuffle(items)
    n_val = int(len(items) * a.val_frac)
    jobs = []
    for k, (c, ip, lines) in enumerate(items):
        split = "val" if k < n_val else "train"
        (out / split / "images").mkdir(parents=True, exist_ok=True)
        (out / split / "labels").mkdir(parents=True, exist_ok=True)
        (out / split / "labels" / f"{ip.stem}.txt").write_text("".join(l + "\n" for l in lines))
        jobs.append((ip, out / split / "images" / f"{ip.stem}.jpg"))
        kept[(split, "images")] += 1
        kept[(split, c)] += 1
        for l in lines:
            kept[(split, NAMES[int(l.split()[0])][:3])] += 1
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(lambda j: save_image(*j, a.max_side), jobs))
    (out / "data.yaml").write_text(f"path: {out.resolve()}\ntrain: train/images\nval: val/images\nnc: 4\nnames:\n"
                                   + "".join(f"  {k}: {v}\n" for k, v in NAMES.items()))
    print("boxes per (country, source id):", dict(sorted(raw.items())))
    for k in sorted(kept):
        print(k, kept[k])
    print("wrote", out / "data.yaml")


if __name__ == "__main__":
    main()

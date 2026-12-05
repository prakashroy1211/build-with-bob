#!/usr/bin/env python3
"""
Convert the official multi-country RDD2022 release (Pascal VOC XML) into a 4-class YOLO dataset for
*pretraining*, excluding India by default so that no India validation/test image can leak in.

Accepted input layouts (country folders may sit one or more levels below --root):
    RDD2022 (figshare / CRDDC'2022 release):  <Country>/train/images/*.jpg, <Country>/train/annotations/xmls/*.xml
    RDD2020 (train.zip -> train/<Country>.zip): <Country>/images/*.jpg,       <Country>/annotations/xmls/*.xml
Countries: China_Drone, China_MotorBike, Czech, India, Japan, Norway, United_States (RDD2020: Czech, India, Japan).
Only D00, D10, D20, D40 are kept (other codes such as D43/D44/D50/Repair are dropped, so painted-marking
classes can never be merged into potholes).  Large images (Norway is 3650 x 2044) are downscaled so the
longest side is at most --max-side; YOLO labels are normalised, so they stay valid.

    python data_tools/rdd2022_to_yolo.py --root /kaggle/input/rdd2022/RDD2022 --out /kaggle/working/rdd2022_pre \
        --countries Japan Czech United_States China_MotorBike --val-frac 0.05
Then pretrain, and fine-tune on India starting from that checkpoint:
    python scripts/run_experiment.py --data /kaggle/working/rdd2022_pre/data.yaml --arch lint --assign tal \
        --epochs 40 --test-split val --name pre_lint
    python scripts/run_experiment.py --data /kaggle/working/RDD_clean/data.yaml --arch lint --assign tal \
        --weights runs_lint/pre_lint/weights/best.pt --name lint__tal_pre__s0__640
"""
from __future__ import annotations

import argparse
import random
import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

from PIL import Image

KEEP = {"D00": 0, "D10": 1, "D20": 2, "D40": 3}
NAMES = {0: "D00_longitudinal_crack", 1: "D10_transverse_crack", 2: "D20_alligator_crack", 3: "D40_pothole"}
ALL = ["China_Drone", "China_MotorBike", "Czech", "India", "Japan", "Norway", "United_States"]


def parse_xml(p: Path):
    r = ET.parse(p).getroot()
    size = r.find("size")
    W, H = int(float(size.find("width").text)), int(float(size.find("height").text))
    boxes = []
    for o in r.findall("object"):
        name = (o.find("name").text or "").strip()
        if name not in KEEP:
            continue
        b = o.find("bndbox")
        x1, y1, x2, y2 = (float(b.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        boxes.append((KEEP[name], (x1 + x2) / 2 / W, (y1 + y2) / 2 / H, (x2 - x1) / W, (y2 - y1) / H))
    return W, H, boxes


def find_country(root: Path, country: str) -> tuple[Path, Path] | None:
    """(xml folder, image folder) of a country's labelled images, directly under root or nested.

    Accepts the RDD2022 layout <Country>/train/{images,annotations/xmls} and the RDD2020 layout
    <Country>/{images,annotations/xmls} (RDD2020 train.zip -> train/<Country>.zip); macOS '__MACOSX' copies are ignored."""
    for pattern in (f"{country}/train/annotations/xmls", f"{country}/annotations/xmls",
                    f"**/{country}/train/annotations/xmls", f"**/{country}/annotations/xmls"):
        for xd in sorted(root.glob(pattern)):
            if "__MACOSX" in xd.parts or not xd.is_dir():
                continue
            idir = xd.parent.parent / "images"
            if idir.is_dir():
                return xd, idir
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="folder containing the country folders")
    ap.add_argument("--out", required=True)
    ap.add_argument("--countries", nargs="*", default=[c for c in ALL if c != "India"])
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--max-side", type=int, default=1280)
    ap.add_argument("--background-frac", type=float, default=0.3,
                    help="keep this fraction of images without any of the 4 classes (hard negatives)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if "India" in a.countries:
        print("WARNING: India is included. Do not use this set for pretraining a model evaluated on RDD2022-India.")
    rng = random.Random(a.seed)
    out = Path(a.out)
    stats = Counter()
    items = []
    for c in a.countries:
        found = find_country(Path(a.root), c)
        if found is None:
            print(f"skip {c}: no {c}/train/annotations/xmls or {c}/annotations/xmls under {a.root}")
            continue
        xd, idir = found
        print(f"{c}: {xd}")
        for xp in sorted(xd.glob("*.xml")):
            if xp.name.startswith("._"):
                continue
            ip = next((idir / f"{xp.stem}{e}" for e in (".jpg", ".jpeg", ".png") if (idir / f"{xp.stem}{e}").exists()),
                      None)
            if ip is None:
                continue
            W, H, boxes = parse_xml(xp)
            if not boxes and rng.random() > a.background_frac:
                continue
            items.append((c, ip, W, H, boxes))
    if not items:
        raise SystemExit(f"no RDD2022 images found under {a.root} for {a.countries}; expected "
                         "<root>/<Country>/train/images and <root>/<Country>/train/annotations/xmls")
    rng.shuffle(items)
    n_val = int(len(items) * a.val_frac)
    for k, (c, ip, W, H, boxes) in enumerate(items):
        split = "val" if k < n_val else "train"
        (out / split / "images").mkdir(parents=True, exist_ok=True)
        (out / split / "labels").mkdir(parents=True, exist_ok=True)
        stem = f"{c}_{ip.stem}"
        dst = out / split / "images" / f"{stem}.jpg"
        if max(W, H) > a.max_side:
            with Image.open(ip) as im:
                im = im.convert("RGB")
                s = a.max_side / max(W, H)
                im.resize((round(W * s), round(H * s)), Image.BILINEAR).save(dst, quality=92)
        else:
            shutil.copy2(ip, dst)
        (out / split / "labels" / f"{stem}.txt").write_text(
            "".join(f"{b[0]} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f} {b[4]:.6f}\n" for b in boxes))
        stats[(split, "images")] += 1
        for b in boxes:
            stats[(split, NAMES[b[0]][:3])] += 1
    (out / "data.yaml").write_text(f"path: {out.resolve()}\ntrain: train/images\nval: val/images\nnc: 4\nnames:\n"
                                   + "".join(f"  {k}: {v}\n" for k, v in NAMES.items()))
    for k in sorted(stats):
        print(k, stats[k])
    print("wrote", out / "data.yaml")


if __name__ == "__main__":
    main()

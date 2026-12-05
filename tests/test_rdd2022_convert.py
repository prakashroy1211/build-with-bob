"""RDD2022 -> YOLO pretraining set: nested country folders are found, India is excluded, empty input fails loudly."""
import subprocess
import sys
from pathlib import Path

import pytest

PIL = pytest.importorskip("PIL")
from PIL import Image  # noqa: E402

SCRIPT = Path(__file__).resolve().parents[1] / "data_tools" / "rdd2022_to_yolo.py"
XML = ("<annotation><size><width>600</width><height>600</height></size>"
       "<object><name>{n}</name><bndbox><xmin>100</xmin><ymin>100</ymin><xmax>200</xmax><ymax>160</ymax></bndbox>"
       "</object></annotation>")


def _country(root, country, n, name="D40"):
    for i in range(n):
        (root / country / "train" / "images").mkdir(parents=True, exist_ok=True)
        (root / country / "train" / "annotations" / "xmls").mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (600, 600)).save(root / country / "train" / "images" / f"{country}_{i:06d}.jpg")
        (root / country / "train" / "annotations" / "xmls" / f"{country}_{i:06d}.xml").write_text(XML.format(n=name))


def test_nested_layout_and_india_excluded(tmp_path):
    src = tmp_path / "in"
    _country(src, "Japan", 4)                        # directly under root
    _country(src / "RDD2022_Czech", "Czech", 3)      # zip extracted into an extra folder
    _country(src, "India", 2)
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, str(SCRIPT), "--root", str(src), "--out", str(out),
                        "--countries", "Japan", "Czech", "--val-frac", "0"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    imgs = sorted(p.name for p in (out / "train" / "images").glob("*.jpg"))
    assert len(imgs) == 7 and not any("India" in n for n in imgs)
    lab = (out / "train" / "labels" / imgs[0].replace(".jpg", ".txt")).read_text().split()
    assert lab[0] == "3"                             # D40 -> class 3


def test_rdd2020_layout_and_macosx_skipped(tmp_path):
    # RDD2020 train.zip: <Country>/{images,annotations/xmls} (no train/ level), plus macOS "._" junk files
    src = tmp_path / "in"
    for i in range(3):
        (src / "Czech" / "images").mkdir(parents=True, exist_ok=True)
        (src / "Czech" / "annotations" / "xmls").mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (600, 600)).save(src / "Czech" / "images" / f"Czech_{i:06d}.jpg")
        (src / "Czech" / "annotations" / "xmls" / f"Czech_{i:06d}.xml").write_text(XML.format(n="D10"))
    (src / "Czech" / "annotations" / "xmls" / "._Czech_000000.xml").write_bytes(b"\x00\x05\x16\x07")
    (src / "__MACOSX" / "Czech" / "annotations" / "xmls").mkdir(parents=True)
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, str(SCRIPT), "--root", str(src), "--out", str(out),
                        "--countries", "Czech", "--val-frac", "0"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    labs = sorted((out / "train" / "labels").glob("*.txt"))
    assert len(labs) == 3 and labs[0].read_text().split()[0] == "1"   # D10 -> class 1


def test_no_images_fails(tmp_path):
    r = subprocess.run([sys.executable, str(SCRIPT), "--root", str(tmp_path), "--out", str(tmp_path / "o"),
                        "--countries", "Japan"], capture_output=True, text=True)
    assert r.returncode != 0 and "no RDD2022 images" in r.stderr

"""YOLO-format RDD2022 re-split -> pretraining set: India and China_Drone excluded, ids mapped, big images shrunk."""
import subprocess
import sys
from pathlib import Path

import pytest

PIL = pytest.importorskip("PIL")
from PIL import Image  # noqa: E402

SCRIPT = Path(__file__).resolve().parents[1] / "data_tools" / "rddsplit_to_pretrain.py"


def _img(root, split, stem, ids, size=(600, 600)):
    (root / split / "images").mkdir(parents=True, exist_ok=True)
    (root / split / "labels").mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size).save(root / split / "images" / f"{stem}.jpg")
    (root / split / "labels" / f"{stem}.txt").write_text("".join(f"{i} 0.5 0.5 0.1 0.1\n" for i in ids))


def _run(src, out, *extra):
    return subprocess.run([sys.executable, str(SCRIPT), "--root", str(src), "--out", str(out), "--val-frac", "0",
                           "--background-frac", "0", *extra], capture_output=True, text=True)


def test_mapping_exclusions_and_resize(tmp_path):
    src = tmp_path / "ds" / "RDD_SPLIT"                       # found one level below --root
    _img(src, "train", "Czech_000001", [0, 1, 4])
    _img(src, "val", "Japan_000002", [3, 2])                  # id 3 (other marks) dropped
    _img(src, "test", "Norway_000003", [4], size=(3650, 2044))
    _img(src, "train", "Japan_000004", [3])                   # only other marks -> no target box -> skipped
    _img(src, "train", "India_000005", [4])
    _img(src, "train", "China_Drone_000006", [0])
    _img(src, "train", "China_MotorBike_000007", [1])
    out = tmp_path / "out"
    r = _run(tmp_path / "ds", out)
    assert r.returncode == 0, r.stderr
    labs = {p.stem: p.read_text().split("\n")[:-1] for p in (out / "train" / "labels").glob("*.txt")}
    assert set(labs) == {"Czech_000001", "Japan_000002", "Norway_000003", "China_MotorBike_000007"}
    assert [l.split()[0] for l in labs["Czech_000001"]] == ["0", "1", "3"]
    assert [l.split()[0] for l in labs["Japan_000002"]] == ["2"]
    with Image.open(out / "train" / "images" / "Norway_000003.jpg") as im:
        assert max(im.size) == 1280


def test_other_id_in_czech_stops(tmp_path):
    _img(tmp_path / "s", "train", "Czech_000001", [3])
    r = _run(tmp_path / "s", tmp_path / "o")
    assert r.returncode != 0 and "mapping" in r.stderr


def test_india_refused(tmp_path):
    _img(tmp_path / "s", "train", "India_000001", [0])
    r = _run(tmp_path / "s", tmp_path / "o", "--countries", "India")
    assert r.returncode != 0

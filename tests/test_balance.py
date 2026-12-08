"""Class merge and train-only balancing (data_tools/rdd_balance.py)."""
import random
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("PIL")
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data_tools"))
import rdd_balance as rb  # noqa: E402

NAMES = {0: "D00_longitudinal_crack", 1: "D10_transverse_crack", 2: "D20_alligator_crack", 3: "D40_pothole"}
MAP = {"D00": "crack", "D10": "crack", "D20": "crack", "D40": "pothole"}


def test_build_map():
    old2new, new = rb.build_map(NAMES, MAP)
    assert new == ["crack", "pothole"] and old2new == {0: 0, 1: 0, 2: 0, 3: 1}
    old2new, new = rb.build_map(NAMES, {"D00": "crack", "D10": None, "D20": "crack", "D40_pothole": "pothole"})
    assert old2new == {0: 0, 1: None, 2: 0, 3: 1}
    with pytest.raises(SystemExit):
        rb.build_map(NAMES, {"D00": "crack"})


def test_merge_boxes():
    old2new, _ = rb.build_map(NAMES, MAP)
    boxes = [(0, 0.5, 0.5, 0.2, 0.2), (2, 0.51, 0.5, 0.2, 0.2),   # D00 + D20 on the same region -> one crack box
             (3, 0.52, 0.5, 0.2, 0.2),                           # pothole on it: other class, kept
             (1, 0.1, 0.1, 0.05, 0.05)]                          # separate crack
    out, merged = rb.merge_boxes(boxes, old2new, 0.7)
    assert merged == 1 and sorted(b[0] for b in out) == [0, 0, 1]
    big = max((b for b in out if b[0] == 0), key=lambda b: b[3])
    assert big[1] == pytest.approx(0.505) and big[3] == pytest.approx(0.21)   # union of the two


def _labels():
    L = {}
    for k in range(30):
        L[f"c{k}"] = [(0, 0.5, 0.5, 0.1, 0.1)]                         # crack only
    for k in range(10):
        L[f"p{k}"] = [(1, 0.5, 0.5, 0.1, 0.1)]                         # pothole only
    for k in range(5):
        L[f"m{k}"] = [(1, 0.3, 0.3, 0.1, 0.1), (1, 0.6, 0.6, 0.1, 0.1), (0, 0.8, 0.8, 0.1, 0.1)]   # pothole-dominated
    for k in range(5):
        L[f"x{k}"] = [(1, 0.3, 0.3, 0.1, 0.1), (0, 0.6, 0.6, 0.1, 0.1), (0, 0.8, 0.8, 0.1, 0.1)]   # crack-dominated
    for k in range(20):
        L[f"b{k}"] = []
    return L


def test_plan_images_only_pothole_only_images():
    L = _labels()   # images: crack 40, pothole 20
    plan, why = rb.plan_copies(L, 2, 1, "images", 1.2, None, 2, seed=0)  # needs 48 pothole images: not reachable
    assert set(plan) <= {f"p{k}" for k in range(10)} and len(plan) == 20   # 10 pothole-only images x 2 copies
    assert "maximum" in why
    plan, _ = rb.plan_copies(L, 2, 1, "images", 0.6, None, 2, seed=0)      # 20 + n >= 0.6 * 40 -> n = 4
    assert len(plan) == 4 and len(set(plan)) == 4


def test_plan_boxes_cap_and_dominant():
    L = _labels()   # boxes: crack 30 + 5 + 10 = 45, pothole 10 + 10 + 5 = 25
    plan, why = rb.plan_copies(L, 2, 1, "boxes", 1.0, None, 2, seed=0)
    assert not any(s.startswith(("x", "c", "b")) for s in plan)            # never crack-dominated or crack-only
    st = rb.counts({**L, **{f"{s}_{i}": L[s] for i, s in enumerate(plan)}}, 2)
    assert st["boxes"][1] >= st["boxes"][0] and "reached" in why
    plan, why = rb.plan_copies(L, 2, 1, "boxes", 2.0, 1.1, 5, seed=0)       # limit stops it first
    st = rb.counts({**L, **{f"{s}_{i}": L[s] for i, s in enumerate(plan)}}, 2)
    assert st["boxes"][1] <= 1.1 * st["boxes"][0] and "limit" in why


def test_augment_geometry():
    W = H = 200
    a = np.zeros((H, W, 3), np.uint8)
    a[50:80, 20:60] = 255                                       # the pothole
    im = Image.fromarray(a)
    boxes = [(1, 20, 50, 60, 80), (0, 120, 150, 190, 190)]
    out, nb, ops, q = rb.augment(im, boxes, random.Random(0), "flip", 1)
    assert "hflip" in ops and nb[0][1:] == (140, 50, 180, 80)
    for seed in range(20):
        out, nb, ops, q = rb.augment(im, boxes, random.Random(seed), "crop", 1)
        assert out.size == (W, H) and any(c == 1 for c, *_ in nb)
        for c, x1, y1, x2, y2 in nb:
            assert -1e-6 <= x1 < x2 <= W + 1e-6 and -1e-6 <= y1 < y2 <= H + 1e-6
        if any(o.startswith("zoom") for o in ops):                 # the white block is still inside its box
            g = np.asarray(out.convert("L"), np.float32)
            c, x1, y1, x2, y2 = next(b for b in nb if b[0] == 1)
            inside = g[int(y1) + 2:int(y2) - 2, int(x1) + 2:int(x2) - 2].mean()
            assert inside > 150


def _yolo(root: Path):
    rng = np.random.default_rng(0)
    for sp, n in (("train", 24), ("val", 6), ("test", 6)):
        (root / sp / "images").mkdir(parents=True)
        (root / sp / "labels").mkdir(parents=True)
        for k in range(n):
            s = f"{sp}{k:02d}"
            Image.fromarray(rng.integers(0, 255, (96, 96, 3), dtype=np.uint8)).save(root / sp / "images" / f"{s}.jpg")
            lab = ("0 0.5 0.5 0.2 0.2\n" if k % 3 == 0 else "") + ("3 0.3 0.3 0.15 0.15\n" if k % 4 == 0 else "") \
                + ("2 0.7 0.7 0.2 0.2\n1 0.7 0.7 0.2 0.2\n" if k % 5 == 1 else "")
            (root / sp / "labels" / f"{s}.txt").write_text(lab)
    (root / "data.yaml").write_text("train: train/images\nval: val/images\ntest: test/images\nnc: 4\nnames:\n"
                                    + "".join(f"  {k}: {v}\n" for k, v in NAMES.items()))


def test_run_end_to_end(tmp_path):
    _yolo(tmp_path / "src")
    rb.main(["--src", str(tmp_path / "src"), "--out", str(tmp_path / "out"), "--augment", "pothole",
             "--max-box-ratio", "0", "--max-bg-fraction", "0.3", "--samples", "2"])
    out = tmp_path / "out"
    assert "nc: 2" in (out / "data.yaml").read_text() and "  1: pothole" in (out / "data.yaml").read_text()
    for sp in ("val", "test"):                                   # never augmented, nothing dropped
        assert len(list((out / sp / "images").iterdir())) == 6
        assert not list((out / sp / "images").glob("*_aug*"))
    aug = sorted((out / "train" / "images").glob("*_aug*.jpg"))
    assert aug and all((out / "train" / "labels" / f"{p.stem}.txt").exists() for p in aug)
    for p in (out / "train" / "labels").glob("*.txt"):
        for line in p.read_text().splitlines():
            c, *v = line.split()
            assert c in ("0", "1") and all(0 <= float(x) <= 1.0001 for x in v)
    lab = (out / "val" / "labels" / "val01.txt").read_text().split("\n")
    assert sum(1 for l in lab if l.startswith("0 ")) == 1        # D20 + D10 on one region -> one crack box
    tr = list((out / "train" / "labels").glob("*.txt"))
    bg = sum(1 for p in tr if not p.read_text().strip())
    assert bg <= 0.3 * len(tr) + 1
    assert (out / "stats.md").exists() and (out / "augment_log.csv").exists() and (out / "samples_aug.jpg").exists()

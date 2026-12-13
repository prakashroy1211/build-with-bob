"""Tests for scripts/pf_yolo.py: the perspective-foveated warp, box mapping, warped data, fast AP vs pycocotools,
the paired bootstrap, and reuse of a comparison run."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import pf_yolo as pf  # noqa: E402
import yolo_compare as yc  # noqa: E402
from test_yolo_compare import FakeApi  # noqa: E402

NAMES = {0: "crack", 1: "pothole"}


def street_labels(tmp_path, n_img=60, seed=0):
    """Label folder that looks like the data: small boxes near y=0.7, x=0.5; big boxes near the bottom."""
    rng = np.random.default_rng(seed)
    d = tmp_path / "train" / "labels"
    d.mkdir(parents=True)
    for i in range(n_img):
        rows = []
        for _ in range(3):
            rows.append((rng.integers(0, 2), np.clip(rng.normal(0.5, 0.1), 0.1, 0.9), np.clip(rng.normal(0.7, 0.05), 0.5, 0.9),
                         rng.uniform(0.03, 0.08), rng.uniform(0.03, 0.08)))                        # small
        rows.append((1, rng.uniform(0.2, 0.8), rng.uniform(0.82, 0.9), rng.uniform(0.2, 0.3), rng.uniform(0.15, 0.2)))  # big
        (d / f"img{i}.txt").write_text("".join(f"{c} {x:.5f} {y:.5f} {w:.5f} {h:.5f}\n" for c, x, y, w, h in rows))
    (d / "img0_aug1.txt").write_text("0 0.5 0.1 0.02 0.02\n" * 50)   # oversampling copy: must be ignored
    return d


def test_fit_warp_shape_and_strength(tmp_path):
    d = street_labels(tmp_path)
    w = pf.fit_warp(d, "xy", max_mag_y=2.0, max_mag_x=1.5, min_mag=0.35)
    for f in (w.fx, w.fy):
        assert f[0] == pytest.approx(0) and f[-1] == pytest.approx(1)
        assert np.all(np.diff(f) > 0)                                   # strictly monotone: invertible
    assert w.meta["y"]["max_mag"] == pytest.approx(2.0, abs=1e-6)
    assert w.meta["x"]["max_mag"] == pytest.approx(1.5, abs=1e-6)
    assert w.meta["y"]["min_mag"] >= 0.35 - 1e-9
    assert 0.6 < w.meta["y"]["peak_at"] < 0.8                           # magnifies where the small boxes are
    assert w.meta["n_small_boxes"] == 180                               # the _aug copy is left out
    t, m = w.magnification("y")
    assert m[np.argmin(abs(t - 0.1))] < 1 < m[np.argmin(abs(t - 0.7))]  # sky compressed, road band magnified
    y = pf.fit_warp(d, "y")
    assert np.allclose(y.fx, y.gx, atol=1e-6) and not np.allclose(y.fy, y.gy, atol=1e-6)
    assert pf.fit_warp(d, "none").is_identity
    w2 = pf.SeparableWarp.from_json(w.to_json())
    assert np.allclose(w2.fy, w.fy, atol=1e-6) and w2.key() == w.key() and w2.meta["mode"] == "xy"
    strong = pf.fit_warp(d, "xy", max_mag_y=10, max_mag_x=10, min_mag=0.35)   # floor wins over the target
    assert strong.meta["y"]["min_mag"] == pytest.approx(0.35, abs=1e-6) and strong.meta["y"]["max_mag"] < 10


def test_box_round_trip_and_magnification(tmp_path):
    w = pf.fit_warp(street_labels(tmp_path), "xy")
    rows = [(0, 0.5, 0.7, 0.04, 0.03), (1, 0.2, 0.9, 0.3, 0.15), (0, 0.9, 0.45, 0.15, 0.1)]
    warped = w.warp_yolo(rows)
    px = [[(x - bw / 2) * 720, (y - bh / 2) * 720, (x + bw / 2) * 720, (y + bh / 2) * 720] for _, x, y, bw, bh in warped]
    back = w.unwarp_xyxy(px, 720, 720, 720, 720)
    orig = [[(x - bw / 2) * 720, (y - bh / 2) * 720, (x + bw / 2) * 720, (y + bh / 2) * 720] for _, x, y, bw, bh in rows]
    assert np.allclose(back, orig, atol=1e-3)
    assert warped[0][3] * warped[0][4] > 1.5 * rows[0][3] * rows[0][4]   # the small box near (0.5, 0.7) grows
    bm = pf.box_magnification(w, rows)
    assert bm["small"]["n"] == 1 and bm["small"]["mean"] > 1.2


def test_image_warp_matches_box_warp_and_torch_grid(tmp_path):
    cv2 = pytest.importorskip("cv2")
    torch = pytest.importorskip("torch")
    w = pf.fit_warp(street_labels(tmp_path), "xy")
    img = np.zeros((720, 720, 3), np.uint8)
    x1, y1, x2, y2 = 330, 480, 390, 530
    img[y1:y2, x1:x2] = 255
    out = w.warp_image(img)
    ys, xs = np.where(out[:, :, 0] > 127)
    (_, xc, yc_, bw, bh), = w.warp_yolo([(0, (x1 + x2) / 2 / 720, (y1 + y2) / 2 / 720, (x2 - x1) / 720, (y2 - y1) / 720)])
    exp = np.array([(xc - bw / 2) * 720, (yc_ - bh / 2) * 720, (xc + bw / 2) * 720, (yc_ + bh / 2) * 720])
    got = np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
    assert np.abs(got - exp).max() <= 1.5                                # pixels and labels agree
    assert (got[2] - got[0]) > (x2 - x1)                                 # and the box really is larger
    # the same warp as a layer (grid_sample) gives the same image as cv2.remap
    t = torch.from_numpy(img).permute(2, 0, 1)[None].float()
    g = torch.nn.functional.grid_sample(t, w.torch_grid(720, 720), mode="bilinear", padding_mode="border", align_corners=False)
    assert np.abs(g[0].permute(1, 2, 0).numpy() - out.astype(np.float32)).mean() < 1.0
    small = w.warp_image(img, out_size=(640, 640))                       # warp and resize in one step
    assert small.shape == (640, 640, 3)
    assert pf.SeparableWarp.identity().warp_image(img) is img


def test_warp_dataset(tmp_path):
    cv2 = pytest.importorskip("cv2")
    root = tmp_path / "data"
    for split in ("train", "val", "test"):
        (root / split / "images").mkdir(parents=True)
        (root / split / "labels").mkdir(parents=True)
        for i in range(2):
            cv2.imwrite(str(root / split / "images" / f"{split}{i}.jpg"), np.full((720, 720, 3), 90, np.uint8))
            (root / split / "labels" / f"{split}{i}.txt").write_text("0 0.5 0.7 0.05 0.04\n1 0.3 0.88 0.3 0.2\n")
    (root / "data.yaml").write_text("path: .\ntrain: train/images\nval: val/images\ntest: test/images\nnc: 2\n"
                                    "names:\n  0: crack\n  1: pothole\n")
    lab = root / "train" / "labels"
    for i in range(30):   # enough small boxes to fit
        (lab / f"x{i}.txt").write_text("0 0.5 0.7 0.05 0.04\n")
    w = pf.fit_warp(lab, "xy")
    y = pf.warp_dataset(root / "data.yaml", tmp_path / "warped", w, workers=2, log=lambda *a: None)
    d = pf._yaml(y)
    assert d["nc"] == 2 and d["names"] == {0: "crack", 1: "pothole"}
    rows = [tuple(map(float, ln.split())) for ln in (tmp_path / "warped/val/labels/val0.txt").read_text().splitlines()]
    assert np.allclose(rows, [(c, *b) for c, *b in w.warp_yolo([(0, 0.5, 0.7, 0.05, 0.04), (1, 0.3, 0.88, 0.3, 0.2)])], atol=1e-5)
    assert cv2.imread(str(tmp_path / "warped/test/images/test1.jpg")).shape == (720, 720, 3)
    items = yc.split_items(y, "val")                                     # the evaluation reader accepts it
    assert len(items) == 2 and len(items[0]["boxes"]) == 2
    assert pf.warp_dataset(root / "data.yaml", tmp_path / "warped", w, log=lambda *a: None) == y   # done once


def random_case(seed=0, n_img=40):
    rng = np.random.default_rng(seed)
    items, preds = [], {}
    for i in range(n_img):
        boxes = []
        for _ in range(rng.integers(0, 5)):
            s = rng.choice([15, 40, 120])
            x, y = rng.uniform(0, 600), rng.uniform(0, 600)
            boxes.append((int(rng.integers(0, 2)), x, y, x + s * rng.uniform(0.6, 1.4), y + s * rng.uniform(0.6, 1.4)))
        P = []
        for c, x1, y1, x2, y2 in boxes:
            if rng.random() < 0.8:
                j = rng.normal(0, 3, 4)
                P.append((c if rng.random() < 0.9 else 1 - c, float(rng.uniform(0.2, 1)), [x1 + j[0], y1 + j[1], x2 + j[2], y2 + j[3]]))
        for _ in range(rng.integers(0, 4)):
            x, y, s = rng.uniform(0, 600), rng.uniform(0, 600), rng.choice([10, 30, 100])
            P.append((int(rng.integers(0, 2)), float(rng.uniform(0, 0.7)), [x, y, x + s, y + s]))
        items.append({"file": f"{i}.jpg", "stem": str(i), "W": 720, "H": 720, "boxes": boxes})
        preds[str(i)] = P
    return items, preds


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_fast_ap_equals_pycocotools(seed):
    pytest.importorskip("pycocotools")
    items, preds = random_case(seed)
    m = yc.coco_size_metrics(items, preds, NAMES)
    assert pf.fast_ap(pf.match_records(items, preds, NAMES)) == pytest.approx(m["coco"]["all"]["AP50"], abs=1e-9)
    small_px2 = 0.01 * 720 * 720
    got = pf.fast_ap(pf.match_records(items, preds, NAMES, (0.0, small_px2)))
    assert got == pytest.approx(m["relative"]["small"]["AP50"], abs=1e-9)
    got = pf.fast_ap(pf.match_records(items, preds, NAMES, (0.0, 32.0 ** 2)))
    assert got == pytest.approx(m["coco"]["small"]["AP50"], abs=1e-9)


def test_paired_bootstrap():
    items, preds = random_case(3, n_img=60)
    same = pf.paired_bootstrap(items, preds, preds, NAMES, 5184, n=50)
    assert same["AP50"]["diff"] == 0 and same["AP50"]["ci95"] == [0.0, 0.0]
    worse = {k: [p for j, p in enumerate(v) if j % 2] for k, v in preds.items()}   # drop half the detections
    r = pf.paired_bootstrap(items, worse, preds, NAMES, 5184, n=200)
    assert r["AP50"]["diff"] > 0 and r["AP50"]["ci95"][0] > 0 and r["AP50"]["p_B_not_better"] < 0.05
    assert r["AP50"]["A"] < r["AP50"]["B"]


def test_preds_round_trip(tmp_path):
    _, preds = random_case(4, n_img=5)
    pf.save_preds(preds, tmp_path / "p.json.gz")
    back = pf.load_preds(tmp_path / "p.json.gz")
    assert set(back) == set(preds)
    for k in preds:
        for (c, s, b), (c2, s2, b2) in zip(preds[k], back[k]):
            assert c == c2 and abs(s - s2) < 1e-5 and np.allclose(b, b2, atol=0.06)


def test_import_compare_run(tmp_path):
    api = FakeApi(tmp_path / "hub")
    src_dir = tmp_path / "hub" / "me" / "cmp" / "yolo11n_s0"
    (src_dir / "weights").mkdir(parents=True)
    (src_dir / "weights" / "best.pt").write_bytes(b"w")
    (src_dir / "results.csv").write_text("epoch,time\n1,10\n")
    (src_dir / "args.yaml").write_text("patience: 30\nimgsz: 640\n")
    (src_dir / "train_done.json").write_text(json.dumps({"epochs_planned": 100, "imgsz": 640, "batch": 32, "seed": 0}))
    src = yc.HubSync(api, "me/cmp", tmp_path / "w")
    want = {"epochs": 100, "imgsz": 640, "batch": 32, "seed": 0, "patience": 30}
    dst = tmp_path / "runs" / "base_s0"
    assert pf.import_compare_run(src, "yolo11n_s0", dst, want, log=lambda *a: None)
    assert (dst / "weights" / "best.pt").read_bytes() == b"w"
    assert json.loads((dst / "train_done.json").read_text())["copied_from"] == "me/cmp/yolo11n_s0"
    assert yc.run_status("base_s0", dst, set()) == "trained"
    other = tmp_path / "runs" / "base_s1"
    assert not pf.import_compare_run(src, "yolo11n_s0", other, {**want, "imgsz": 736}, log=lambda *a: None)
    assert not pf.import_compare_run(src, "yolov8n_s0", other, want, log=lambda *a: None)   # not in the repo
    assert not other.exists() or not (other / "weights" / "best.pt").exists()

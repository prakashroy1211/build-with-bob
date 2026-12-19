"""Tests of scripts/pgz_yolo.py (PGZ-YOLO: perspective-guided zoom).

A fake detector finds painted rectangles (white = class 0, red = class 1). Its score grows with the rectangle's size
at the detector's input resolution, as a real detector's does for small objects, so zooming in raises the score."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
cv2 = pytest.importorskip("cv2")
torch = pytest.importorskip("torch")
import pgz_yolo as pgz  # noqa: E402


# ----------------------------------------------------------------------------------------------- fake detector
class _Boxes:
    def __init__(self, rows):
        a = torch.tensor(np.asarray(rows, np.float32).reshape(-1, 6))
        self.cls, self.conf, self.xyxy = a[:, 0], a[:, 1], a[:, 2:6]

    def __len__(self):
        return len(self.cls)


class _Res:
    def __init__(self, rows):
        self.boxes = _Boxes(rows)


class FakeModel:
    """Finds axis-aligned painted rectangles; score = clip(side at input resolution / 60, 0.05, 0.95)."""

    def __init__(self):
        self.calls = []

    def predict(self, imgs, conf=0.001, imgsz=640, max_det=300, device=None, verbose=False, batch=1, **kw):
        self.calls.append(len(imgs))
        out = []
        for im in imgs:
            H, W = im.shape[:2]
            scale = imgsz / max(H, W)
            rows = []
            for cls, mask in ((0, (im > 200).all(2)), (1, (im[:, :, 2] > 200) & (im[:, :, 0] < 50))):
                n, _, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
                for x, y, w, h, a in st[1:]:
                    s = float(np.clip(min(w, h) * scale / 60.0, 0.05, 0.95))
                    if s >= conf:
                        rows.append((cls, s, x, y, x + w, y + h))
            rows.sort(key=lambda r: -r[1])
            out.append(_Res(rows[:max_det]))
        return out


def _paint(W, H, rects):
    im = np.full((H, W, 3), 60, np.uint8)
    for c, x1, y1, x2, y2 in rects:
        im[y1:y2, x1:x2] = (255, 255, 255) if c == 0 else (0, 0, 255)
    return im


def _items(tmp, specs):
    items = []
    for k, (W, H, rects) in enumerate(specs):
        p = tmp / f"img{k}.png"
        cv2.imwrite(str(p), _paint(W, H, rects))
        items.append({"file": str(p), "stem": p.stem, "W": W, "H": H, "boxes": [(c, *map(float, b)) for c, *b in rects]})
    return items


# ----------------------------------------------------------------------------------------------- windows and prior
def test_grid_windows_cover_every_small_box():
    w = pgz.grid_windows(0.5)
    assert w.shape == (9, 4)
    assert np.allclose(w[0], [0, 0, 0.5, 0.5]) and np.allclose(w[-1], [0.5, 0.5, 1, 1])
    assert pgz.grid_windows(0.4).shape == (16, 4)
    rng = np.random.default_rng(0)
    for _ in range(300):   # any box up to a quarter of the side lies wholly inside some window
        s = rng.uniform(0.01, 0.25, 2)
        x, y = rng.uniform(0, 1 - s[0]), rng.uniform(0, 1 - s[1])
        b = np.array([[x, y, x + s[0], y + s[1]]])
        assert any(pgz._inside(b, win, 1.0, 1.0)[0] for win in w)


def test_inside_does_not_shrink_image_borders():
    win = (0, 0, 50, 50)
    assert pgz._inside([[0, 0, 10, 10]], win, 100, 100, margin=3)[0]        # on the image border: kept
    assert not pgz._inside([[40, 10, 49, 20]], win, 100, 100, margin=3)[0]  # at the inner border: cut
    assert pgz._inside([[40, 10, 46, 20]], win, 100, 100, margin=3)[0]


def test_window_prior():
    w = pgz.grid_windows(0.5)
    rows = [(0, 0.5, 0.7, 0.05, 0.05)] * 3 + [(0, 0.1, 0.1, 0.05, 0.05)] + [(1, 0.5, 0.5, 0.5, 0.5)]  # last: not small
    p = pgz.window_prior(rows, w)
    assert p.shape == (9,)
    assert p[7] == pytest.approx(0.75)     # bottom-middle window holds 3 of the 4 small boxes
    assert p[0] == pytest.approx(0.25)
    assert pgz.window_prior([], w).sum() == 0


# ----------------------------------------------------------------------------------------------- training crops
def test_crop_labels():
    rows = [(0, 0.3, 0.3, 0.1, 0.1), (1, 0.5, 0.25, 0.2, 0.1), (0, 0.9, 0.9, 0.05, 0.05)]
    lab = pgz.crop_labels(rows, (0.0, 0.0, 0.5, 0.5), min_visible=0.3)
    assert len(lab) == 2                       # the third box is outside
    c, x, y, w, h = lab[0]
    assert (c, x, y, w, h) == pytest.approx((0, 0.6, 0.6, 0.2, 0.2))
    c, x, y, w, h = lab[1]                     # half visible: clipped to the crop
    assert (c, x, y, w, h) == pytest.approx((1, 0.9, 0.5, 0.2, 0.2))
    assert len(pgz.crop_labels(rows, (0.0, 0.0, 0.5, 0.5), min_visible=0.6)) == 1


def test_plan_crops_hold_the_small_boxes():
    rng = np.random.default_rng(1)
    rows = [(0, 0.2, 0.7, 0.04, 0.03), (1, 0.8, 0.6, 0.05, 0.05), (0, 0.5, 0.9, 0.6, 0.2)]
    for _ in range(50):
        wins = pgz.plan_crops(rows, rng, crop=0.5, jitter=0.25, max_crops=2)
        assert 1 <= len(wins) <= 2
        small = pgz._yolo_to_xyxy(np.array(rows[:2]))
        held = np.zeros(2, bool)
        for w in wins:
            assert 0 <= w[0] < w[2] <= 1 + 1e-9 and 0 <= w[1] < w[3] <= 1 + 1e-9
            held |= pgz._inside(small, w, 1.0, 1.0)
        assert held.all()
    pool = np.array([[0.5, 0.7]])
    bg = [pgz.plan_crops([(0, 0.5, 0.5, 0.5, 0.5)], rng, bg_prob=1.0, prior_pool=pool) for _ in range(20)]
    assert all(len(b) == 1 for b in bg)
    assert pgz.plan_crops([], rng, bg_prob=0.0, prior_pool=pool) == []


def _yolo_dataset(root: Path, n=8, size=200):
    rng = np.random.default_rng(0)
    for split in ("train", "val", "test"):
        (root / split / "images").mkdir(parents=True)
        (root / split / "labels").mkdir(parents=True)
        for k in range(n):
            rects = [(0, 90, 130, 100, 138)] if k % 2 == 0 else [(1, 20, 20, 120, 110)]
            x = int(rng.integers(0, 40))
            rects = [(c, x1 + x, y1, x2 + x, y2) for c, x1, y1, x2, y2 in rects]
            stem = f"{split}{k}" + ("_aug" if k == n - 1 else "")
            cv2.imwrite(str(root / split / "images" / f"{stem}.jpg"), _paint(size, size, rects))
            (root / split / "labels" / f"{stem}.txt").write_text("".join(
                f"{c} {(x1 + x2) / 2 / size} {(y1 + y2) / 2 / size} {(x2 - x1) / size} {(y2 - y1) / size}\n"
                for c, x1, y1, x2, y2 in rects))
    (root / "data.yaml").write_text("train: train/images\nval: val/images\ntest: test/images\nnc: 2\n"
                                    "names:\n  0: crack\n  1: pothole\n")
    return root / "data.yaml"


def test_make_zoom_dataset(tmp_path):
    data = _yolo_dataset(tmp_path / "d")
    out = pgz.make_zoom_dataset(data, tmp_path / "z", crop=0.5, bg_prob=1.0, seed=3, workers=2, log=lambda *a: None)
    import yaml
    y = yaml.safe_load(out.read_text())
    assert isinstance(y["train"], list) and len(y["train"]) == 2
    assert Path(y["val"]).is_dir() and Path(y["test"]).is_dir()
    imgs = sorted((tmp_path / "z" / "train_zoom" / "images").glob("*.jpg"))
    assert imgs and not any("_aug" in p.stem for p in imgs)
    info = json.loads((tmp_path / "z" / "zoom.json").read_text())
    assert info["n_crops"] == len(imgs) and info["n_crops_with_small"] == 4 and info["mean_zoom"] > 1.5
    for p in imgs:   # each label is inside its crop and matches the painted rectangle
        im = cv2.imread(str(p))
        lab = (tmp_path / "z" / "train_zoom" / "labels" / f"{p.stem}.txt").read_text().split()
        if not lab:
            continue
        c, x, yy, w, h = int(lab[0]), *map(float, lab[1:5])
        H, W = im.shape[:2]
        x1, y1, x2, y2 = (x - w / 2) * W, (yy - h / 2) * H, (x + w / 2) * W, (yy + h / 2) * H
        assert 0 <= x1 < x2 <= W + 0.5 and 0 <= y1 < y2 <= H + 0.5
        inner = im[int(y1) + 2:int(y2) - 2, int(x1) + 2:int(x2) - 2]
        assert inner.size and (inner.mean(axis=(0, 1)) > 150).any()
    # deterministic, and a finished copy is reused
    labels1 = {p.name: p.read_text() for p in (tmp_path / "z" / "train_zoom" / "labels").glob("*.txt")}
    pgz.make_zoom_dataset(data, tmp_path / "z2", crop=0.5, bg_prob=1.0, seed=3, workers=2, log=lambda *a: None)
    labels2 = {p.name: p.read_text() for p in (tmp_path / "z2" / "train_zoom" / "labels").glob("*.txt")}
    assert labels1 == labels2
    t = (tmp_path / "z" / "zoom.json").stat().st_mtime
    pgz.make_zoom_dataset(data, tmp_path / "z", crop=0.5, bg_prob=1.0, seed=3, workers=2, log=lambda *a: None)
    assert (tmp_path / "z" / "zoom.json").stat().st_mtime == t


# ----------------------------------------------------------------------------------------------- selection and fusion
def test_select_windows_policies():
    w = pgz.grid_windows(0.5)
    prior = np.array([0, 0, 0, 0.1, 0.3, 0.1, 0.2, 0.4, 0.2])
    g = np.array([[0, 0.20, 20, 20, 30, 28],      # uncertain small box in the top-left window only
                  [0, 0.90, 300, 300, 400, 400]])   # confident large box: not a candidate
    base = {"K": 2, "tau": 0.15, "lam": 0.5}
    assert pgz.select_windows(g, 100, 100, w, prior, {**base, "policy": "none"}) == []
    assert pgz.select_windows(g, 100, 100, w, prior, {**base, "policy": "all"}) == list(range(9))
    assert pgz.select_windows(g, 100, 100, w, prior, {**base, "policy": "prior"}) == [7, 4]
    assert pgz.select_windows(g, 100, 100, w, prior, {**base, "policy": "cand"}) == [0]   # then gain 0 < tau
    assert pgz.select_windows(g, 100, 100, w, prior, {**base, "policy": "pgz"}) == [0, 7]
    assert pgz.select_windows(g, 100, 100, w, prior, {**base, "policy": "pgz", "K": 1}) == [0]
    assert pgz.select_windows(np.zeros((0, 6)), 100, 100, w, prior, {**base, "policy": "pgz", "tau": 0.5}) == []


def test_fuse_single_source_is_unchanged():
    d = np.array([[0, 0.3, 1, 1, 5, 5], [1, 0.8, 2, 2, 9, 9]], np.float32)
    out = pgz.fuse_image([(d, 1.0, None)], 100, 100)
    assert np.allclose(out, d[[1, 0]])


def test_fuse_coverage_aware_scores():
    W = H = 100
    win = (0, 0, 50, 50)
    glance = np.array([[0, 0.2, 10, 10, 20, 20],      # small, inside the window, confirmed by the zoom
                       [0, 0.6, 70, 70, 80, 80],      # outside every window: keeps its score
                       [1, 0.3, 30, 5, 40, 15]], np.float32)   # inside the window, not confirmed: lowered
    zoom = np.array([[0, 0.8, 10.4, 10.2, 20.4, 20.2]], np.float32)
    out = pgz.fuse_image([(glance, 1.0, None), (zoom, 2.0, win)], W, H)
    by = {(int(r[0]), int(r[2] // 10)): r for r in out}
    r = by[(0, 1)]
    assert r[1] == pytest.approx((0.2 + 2 * 0.8) / 3)
    assert r[2] == pytest.approx((0.2 * 10 + 1.6 * 10.4) / 1.8, abs=1e-4)
    assert by[(0, 7)][1] == pytest.approx(0.6)
    assert by[(1, 3)][1] == pytest.approx(0.3 / 3)
    # a large box is not "seen" by a zoom, so it is not lowered
    big = np.array([[0, 0.5, 2, 2, 48, 48]], np.float32)
    out = pgz.fuse_image([(big, 1.0, None), (np.zeros((0, 6), np.float32), 2.0, win)], W, H, zoom_max_area=0.03)
    assert out[0, 1] == pytest.approx(0.5)
    # two boxes of one source in one cluster: the weaker is absorbed
    dup = np.array([[0, 0.5, 10, 10, 20, 20], [0, 0.4, 10, 10, 20, 21]], np.float32)
    out = pgz.fuse_image([(dup, 1.0, None), (np.zeros((0, 6), np.float32), 1.0, None)], W, H)
    assert len(out) == 1 and out[0, 1] == pytest.approx(0.25)


def test_predict_raw_and_infer(tmp_path):
    # one small white square (low score at full view) and one large red block
    items = _items(tmp_path, [(400, 400, [(0, 250, 260, 262, 270), (1, 20, 20, 140, 120)]),
                              (400, 400, [(1, 200, 30, 330, 130)])])
    w = pgz.grid_windows(0.5)
    raw = pgz.predict_raw(FakeModel(), items, 400, None, w, flip=True, conf=0.001, win_conf=0.005, batch=2,
                          log=lambda *a: None)
    assert raw["g"].shape[1] == 7 and raw["w"].shape[1] == 8 and raw["f"].shape[1] == 7
    per = pgz.per_image(raw)
    g0 = per["g"][0]
    small_g = g0[g0[:, 0] == 0][0]
    assert small_g[2:] == pytest.approx([250, 260, 262, 270])
    assert per["f"][0][per["f"][0][:, 0] == 0][0][2:] == pytest.approx([250, 260, 262, 270])   # unflipped exactly
    zs = [d for d in per["w"][0] if len(d) and (d[:, 0] == 0).any()]
    assert zs and all(z[z[:, 0] == 0][0][2:] == pytest.approx([250, 260, 262, 270]) for z in zs)
    assert all(z[z[:, 0] == 0][0][1] > small_g[1] for z in zs)   # the zoom is more confident
    # the large red block is cut by inner window borders: no window keeps it whole except none -> dropped there
    for d in per["w"][1]:
        assert not len(d) or (d[:, 4] - d[:, 2] < 131).all()

    prior = np.array([0, 0, 0, 0, 0.2, 0, 0, 0.3, 0.0])
    p_none, st = pgz.infer(raw, prior, {"policy": "none"})
    assert st["passes_per_image"] == 1 and st["windows_per_image"] == 0
    p_pgz, st = pgz.infer(raw, prior, {"policy": "pgz", "K": 2})
    assert st["windows_per_image"] > 0
    s_none = [s for c, s, b in p_none["img0"] if c == 0][0]
    s_pgz = [s for c, s, b in p_pgz["img0"] if c == 0][0]
    assert s_pgz > s_none
    p_all, st = pgz.infer(raw, prior, {"policy": "all"})
    assert st["windows_per_image"] == 9
    p_fl, st = pgz.infer(raw, prior, {"policy": "none", "flip": True})
    assert st["passes_per_image"] == 2
    names = {0: "crack", 1: "pothole"}
    q = pgz.quick_scores(items, p_pgz, names, 0.01 * 400 * 400)
    assert q["AP50"] == pytest.approx(1.0) and q["AP50_small"] == pytest.approx(1.0)

    # save / load round trip
    pgz.save_raw(raw, tmp_path / "raw.npz")
    raw2 = pgz.load_raw(tmp_path / "raw.npz")
    p2, _ = pgz.infer(raw2, prior, {"policy": "pgz", "K": 2})
    assert p2 == p_pgz
    assert raw2["meta"]["flip"] is True


def test_pipeline_equals_cache_replay(tmp_path):
    items = _items(tmp_path, [(400, 300, [(0, 250, 200, 262, 210), (0, 40, 40, 52, 48), (1, 20, 150, 140, 280)]),
                              (400, 300, [(1, 200, 30, 330, 130)]), (400, 300, [])])
    w = pgz.grid_windows(0.5)
    prior = np.array([0, 0.1, 0, 0, 0.2, 0, 0.1, 0.3, 0.1])
    raw = pgz.predict_raw(FakeModel(), items, 400, None, w, flip=True, batch=3, log=lambda *a: None)
    for cfg in ({"policy": "none"}, {"policy": "pgz", "K": 2, "flip": True}, {"policy": "cand", "K": 1},
                {"policy": "prior", "K": 3, "w_zoom": 1.0}, {"policy": "all"}):
        preds, _ = pgz.infer(raw, prior, cfg)
        det = pgz.PGZDetector(FakeModel(), 400, w, prior, cfg, device=None)
        for it in items:
            out, _ = det(cv2.imread(it["file"]))
            want = np.array([[c, s, *b] for c, s, b in preds[it["stem"]]], np.float32).reshape(-1, 6)
            assert out.shape == want.shape
            assert np.allclose(out, want, atol=1e-4), cfg


def test_grid_and_keys():
    g = pgz.grid()
    assert len(g) == 2 + 3 * 3 * 2 + 2
    assert len({pgz.cfg_key(c) for c in g}) == len(g)
    assert pgz.cfg_key({"policy": "pgz"}) == pgz.cfg_key({"policy": "pgz", "K": 2})
    with pytest.raises(ValueError):
        pgz.infer_cfg({"policy": "zoomzoom"})
    assert "flip" in pgz.describe({"policy": "none", "flip": True})


def test_evaluate_config_and_summary(tmp_path):
    items = _items(tmp_path, [(400, 400, [(0, 250, 260, 262, 270), (1, 20, 20, 140, 120)]),
                              (400, 400, [(1, 200, 30, 330, 130), (0, 100, 300, 110, 309)])])
    w = pgz.grid_windows(0.5)
    raw = pgz.predict_raw(FakeModel(), items, 400, None, w, flip=False, batch=2, log=lambda *a: None)
    raws = {"val": raw, "test": raw}
    its = {"val": items, "test": items}
    m = pgz.evaluate_config("pgz_s0", "pgz", {"policy": "pgz", "K": 2}, its, raws, np.full(9, 0.1),
                            {0: "crack", 1: "pothole"}, tmp_path / "ev", log=lambda *a: None)
    assert (tmp_path / "ev" / "metrics.json").exists() and (tmp_path / "ev" / "preds_test.json.gz").exists()
    assert m["test"]["coco"]["coco"]["all"]["AP50"] == pytest.approx(1.0)
    row = pgz.summary_row(json.loads((tmp_path / "ev" / "metrics.json").read_text()),
                          speed={"gpu": {"ms_mean": 20.0}}, cost={"params_M": 2.4, "GFLOPs_per_pass": 7.0})
    assert row["experiment"] == "pgz" and row["seed"] == "0" and row["gpu_ms"] == 20.0
    assert row["GFLOPs_per_image"] == pytest.approx(7.0 * row["passes_per_image"])
    assert row["AP50_rel_small"] == pytest.approx(1.0)


def test_infer_without_windows(tmp_path):
    """A cache made with windows=[] (one glance + mirror, as KITE uses) replays without zoom windows."""
    assert pgz.windows_px([], 400, 400).shape == (0, 4)
    items = _items(tmp_path, [(400, 400, [(0, 250, 260, 262, 270)])])
    raw = pgz.predict_raw(FakeModel(), items, 400, None, [], flip=True, batch=2, log=lambda *a: None)
    preds, stats = pgz.infer(raw, None, {"policy": "none", "flip": True})
    assert set(preds) == {items[0]["stem"]} and stats["passes_per_image"] == 2.0

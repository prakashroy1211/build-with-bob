"""Tests of scripts/prism_yolo.py (PRISM-YOLO: perspective-aware re-scoring of integrated multi-view detections).

Fake detectors find painted rectangles (white = class 0, red = class 1) and also fire on grey patches (false alarms).
Their score grows with the rectangle's size at the detector's input resolution, so zooming in raises the score."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
cv2 = pytest.importorskip("cv2")
torch = pytest.importorskip("torch")
pytest.importorskip("sklearn")
import pgz_yolo as pgz  # noqa: E402
import prism_yolo as pr  # noqa: E402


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
    """score = clip(gain * side at input resolution / 60, 0.05, 0.95); grey patches give class-0 false alarms."""

    def __init__(self, gain=1.0, fa=0.3):
        self.gain, self.fa = gain, fa

    def predict(self, imgs, conf=0.001, imgsz=640, max_det=300, device=None, verbose=False, batch=1, **kw):
        out = []
        for im in imgs:
            H, W = im.shape[:2]
            scale = imgsz / max(H, W)
            rows = []
            grey = (np.abs(im.astype(int) - 150) < 20).all(2)
            for cls, mask, g in ((0, (im > 200).all(2), self.gain), (1, (im[:, :, 2] > 200) & (im[:, :, 0] < 50),
                                                                     self.gain), (0, grey, self.fa)):
                n, _, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
                for x, y, w, h, a in st[1:]:
                    s = float(np.clip(g * min(w, h) * scale / 60.0, 0.05, 0.95))
                    if s >= conf:
                        rows.append((cls, s, x, y, x + w, y + h))
            rows.sort(key=lambda r: -r[1])
            out.append(_Res(rows[:max_det]))
        return out


def _paint(W, H, rects):
    im = np.full((H, W, 3), 60, np.uint8)
    for c, x1, y1, x2, y2 in rects:
        im[y1:y2, x1:x2] = {0: (255, 255, 255), 1: (0, 0, 255), 9: (150, 150, 150)}[c]
    return im


def _items(tmp, specs):
    """specs: [(W, H, rects)]; class 9 rectangles are grey distractors (not in the ground truth)."""
    items = []
    for k, (W, H, rects) in enumerate(specs):
        p = tmp / f"img{k}.png"
        cv2.imwrite(str(p), _paint(W, H, rects))
        items.append({"file": str(p), "stem": p.stem, "W": W, "H": H,
                      "boxes": [(c, *map(float, b)) for c, *b in rects if c != 9]})
    return items


def _random_specs(n, seed=0, W=400, H=300):
    rng = np.random.default_rng(seed)
    specs = []
    for _ in range(n):
        rects = []
        for _ in range(int(rng.integers(1, 4))):
            c = int(rng.choice([0, 1, 9]))
            s = int(rng.integers(8, 40)) if c != 1 else int(rng.integers(30, 90))
            x, y = int(rng.integers(0, W - s - 1)), int(rng.integers(H // 3, H - s - 1))
            if all(x + s < a or x > b2 or y + s < b or y > d2 for _, a, b, b2, d2 in rects):
                rects.append((c, x, y, x + s, y + s))
        specs.append((W, H, rects))
    return specs


PRIOR = np.array([0, 0, 0, 0.1, 0.3, 0.1, 0.3, 0.6, 0.3])
ROWS = [(0, 0.5, 0.45, 0.03, 0.03)] * 20 + [(0, 0.5, 0.9, 0.2, 0.1)] * 20 + [(1, 0.5, 0.8, 0.2, 0.2)] * 10


def test_cfg_keys_and_describe():
    a = pr.prism_cfg({"members": ["n", "s"]})
    assert a["views"] == "pgz" and a["rescore"] == "gbdt" and a["gbdt"]["max_iter"] == pr.GBDT_DEFAULTS["max_iter"]
    b = {"members": ["n", "s"], "rescore": "none"}
    assert pr.cluster_key(a) == pr.cluster_key(b) and pr.cfg_key(a) != pr.cfg_key(b)
    assert pr.cluster_key(a) != pr.cluster_key({"members": ["n"]})
    for bad in ({"members": []}, {"members": ["n"], "views": "x"}, {"members": ["n"], "rescore": "x"},
                {"members": ["n"], "features": "x"}):
        with pytest.raises(ValueError):
            pr.prism_cfg(bad)
    assert "learned" in pr.describe(a) and "fusion" in pr.describe(b)
    g = pr.grid(["n", "s", "z"])
    assert len(g) == 7 * 2 * 2 and len({pr.cfg_key(c) for c in g}) == len(g)


def test_perspective_prior():
    p = pr.PerspectivePrior(ROWS, n_rows=10, grid=8)
    # a small crack high in the image is ordinary there; the same size near the bottom is unusually small
    z, res, d, ds = p.features(np.array([0, 0]), np.array([0.5, 0.5]), np.array([0.45, 0.9]),
                               np.log(np.array([0.0009, 0.0009])))
    assert abs(z[0]) < abs(z[1]) and z[1] < -1
    assert d[0] > p.features(np.array([0]), np.array([0.05]), np.array([0.05]), np.array([-7.0]))[2][0]
    assert ds[0] > ds[1]     # small boxes live near the middle row here
    z, *_ = p.features(np.array([5]), np.array([0.5]), np.array([0.5]), np.array([-5.0]))
    assert np.isnan(z[0])    # unknown class
    s = p.summary()
    assert set(s) == {0, 1} and len(s[0]["mean_log_area"]) == 10


def test_cluster_image_scores_and_coverage():
    W = H = 100
    win = (0, 0, 50, 50)
    g0 = np.array([[0, 0.2, 10, 10, 20, 20], [0, 0.6, 70, 70, 80, 80], [1, 0.3, 30, 5, 40, 15]], np.float32)
    g1 = np.array([[0, 0.4, 10.5, 10, 20.5, 20], [0, 0.35, 11, 10, 21, 20]], np.float32)  # the 2nd is a duplicate
    z0 = np.array([[0, 0.8, 10.4, 10.2, 20.4, 20.2]], np.float32)
    src = [(g0, 0, "g", 1.0, None), (g1, 1, "g", 1.0, None), (z0, 0, "z", 2.0, win)]
    cl = pr.cluster_image(src, W, H)
    assert len(cl["cls"]) == 3 and np.all(np.diff(cl["heur"]) <= 1e-9)
    k = int(np.where((cl["cls"] == 0) & (cl["box"][:, 0] < 50))[0][0])
    assert cl["S"][k].tolist() == pytest.approx([0.2, 0.4, 0.8])
    assert cl["heur"][k] == pytest.approx((0.2 + 0.4 + 1.6) / 4)
    assert cl["seen"][k].all() and np.all(cl["iou"][k] > 0.8)
    far = int(np.where(cl["box"][:, 0] > 60)[0][0])          # outside the window: only the glances saw it
    assert cl["seen"][far].tolist() == [True, True, False] and cl["heur"][far] == pytest.approx(0.3)
    assert np.isnan(cl["iou"][far, 1])
    pot = int(np.where(cl["cls"] == 1)[0][0])                 # inside the window, not confirmed by the zoom
    assert cl["heur"][pot] == pytest.approx(0.3 / 4)
    assert len(pr.cluster_image(src, W, H, max_clusters=2)["cls"]) == 2
    e = pr.cluster_image([(np.zeros((0, 6)), 0, "g", 1.0, None)], W, H)
    assert len(e["cls"]) == 0 and e["S"].shape == (0, 1)


def test_label_clusters_greedy():
    box = np.array([[10, 10, 20, 20], [11, 10, 21, 20], [50, 50, 60, 60], [10, 10, 20, 20]], float)
    cls = np.array([0, 0, 0, 1])
    gt = [(0, 10, 10, 20, 20), (0, 80, 80, 90, 90)]
    y, q = pr.label_clusters(cls, box, gt)
    assert y.tolist() == [1, 0, 0, 0] and q[0] == pytest.approx(1.0)
    assert pr.label_clusters(cls, box, [])[0].sum() == 0


def test_image_features():
    W = H = 100
    win = (0, 0, 50, 50)
    g0 = np.array([[0, 0.5, 10, 10, 20, 20], [0, 0.3, 11, 12, 19, 22], [1, 0.4, 10, 10, 20, 20]], np.float32)
    src = [(g0, 0, "g", 1.0, None), (np.zeros((0, 6), np.float32), 0, "f", 1.0, None),
           (np.zeros((0, 6), np.float32), 0, "z", 1.0, win)]
    cl = pr.cluster_image(src, W, H, fuse_iou=0.7)
    persp = pr.PerspectivePrior(ROWS)
    F = pr.image_features(cl, src, 1, W, H, persp, pgz.grid_windows(0.5), PRIOR)
    names = pr.feature_names(1)
    assert F.shape == (3, len(names))
    col = {n: F[:, i] for i, n in enumerate(names)}
    assert col["rank"].tolist() == [0, 1, 2] and col["img_max"][0] == pytest.approx(cl["heur"][0])
    weak0 = int(np.where((cl["cls"] == 0) & (cl["heur"] < cl["heur"].max()))[0][0])
    assert col["dup_iou"][weak0] > 0.3 and col["contain"][weak0] > 0.5      # a fragment of the stronger box
    assert col["other_iou"][0] == pytest.approx(1.0)                            # a pothole box at the same place
    assert col["frac_found"][0] == pytest.approx(1 / 3)                          # seen by g, f and the zoom
    assert np.isfinite(col["m0_z"]).all() and col["m0_z"][0] == 0.0
    assert col["prior"][0] == pytest.approx(0.0) or col["prior"][0] >= 0
    full = pr.feature_columns(names, "full")
    assert len(full) == len(names)
    for fs, gone in (("no_persp", "cy"), ("no_agree", "m0_g"), ("no_context", "dup_iou")):
        cols = [names[i] for i in pr.feature_columns(names, fs)]
        assert gone not in cols and "heur" in cols


@pytest.fixture(scope="module")
def cached(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("prism")
    items = _items(tmp, _random_specs(40, seed=1))
    w = pgz.grid_windows(0.5)
    raws = [pgz.predict_raw(FakeModel(gain), items, 400, None, w, flip=True, batch=8, log=lambda *a: None)
            for gain in (1.0, 0.7)]
    return items, w, raws


def test_build_split_and_settings(cached):
    items, w, raws = cached
    persp = pr.PerspectivePrior(ROWS)
    names = {0: "crack", 1: "pothole"}
    cfg = {"members": ["a", "b"], "views": "pgz", "folds": 4, "gbdt": {"max_iter": 30, "min_samples_leaf": 5}}
    D = pr.build_split(raws, w, PRIOR, persp, cfg, items)
    assert D["X"].shape == (len(D["heur"]), len(pr.feature_names(2)))
    assert D["y"].sum() > 5 and (D["y"] == 0).sum() > 5
    assert D["windows_per_image"] > 0 and len(D["small"]) == len(D["heur"])
    with pytest.raises(ValueError):
        pr.build_split(raws, w, PRIOR, persp, cfg, items[::-1])
    out = pr.run_setting(cfg, D, D)
    assert set(out["preds_val"]) == {it["stem"] for it in items}
    for p in (out["preds_val"], out["preds_test"]):
        for stem, P in p.items():
            assert all(0 <= s <= 1 for _, s, _ in P) and P == sorted(P, key=lambda t: -t[1])
    small = 0.01 * 400 * 300
    q_gb = pgz.quick_scores(items, out["preds_test"], names, small)   # in-sample: the model has seen these labels
    q_none = pgz.quick_scores(items, pr.run_setting({**cfg, "rescore": "none"}, D, D)["preds_test"], names, small)
    assert q_gb["AP50"] >= q_none["AP50"] - 1e-9
    oof = pr.cross_fit(D, pr.prism_cfg(cfg))
    assert oof.shape == D["heur"].shape and np.all((oof >= 0) & (oof <= 1))
    f = pr.image_folds(40, 4, 0)
    assert sorted(np.bincount(f).tolist()) == [10, 10, 10, 10]
    # a single member, glance only: one cluster per glance box, scores unchanged
    D1 = pr.build_split(raws[:1], w, PRIOR, persp, {"members": ["a"], "views": "glance"}, items)
    p1 = pr.run_setting({"members": ["a"], "views": "glance", "rescore": "none"}, D1)["preds_val"]
    g0 = pgz.infer(raws[0], PRIOR, {"policy": "none"})[0]
    for stem in g0:
        assert sorted(round(s, 5) for _, s, _ in p1[stem]) == sorted(round(s, 5) for _, s, _ in g0[stem])
    c = pr.cost_of(cfg, D["windows_per_image"], {"a": 7.0, "b": 20.0})
    assert c["passes_per_image"] == pytest.approx(2 * (2 + D["windows_per_image"]))
    assert c["GFLOPs_per_image"] == pytest.approx(27.0 * (2 + D["windows_per_image"]))


def test_pipeline_equals_cache_replay(cached):
    items, w, raws = cached
    items, raws_s = items[:6], []
    for r in raws:   # the cached passes of the first 6 images
        keep = lambda a: a[a[:, 0] < 6]
        raws_s.append({**{k: r[k] for k in ("windows", "meta")}, "stems": r["stems"][:6], "W": r["W"][:6],
                       "H": r["H"][:6], "g": keep(r["g"]), "f": keep(r["f"]), "w": keep(r["w"])})
    persp = pr.PerspectivePrior(ROWS)
    for cfg in ({"members": ["a", "b"], "views": "pgz", "rescore": "none"},
                {"members": ["a", "b"], "views": "all", "rescore": "gbdt", "folds": 2,
                 "gbdt": {"max_iter": 10, "min_samples_leaf": 2}},
                {"members": ["a"], "views": "glance", "rescore": "none"}):
        nm = len(cfg["members"])
        D = pr.build_split(raws_s[:nm], w, PRIOR, persp, cfg, items)
        out = pr.run_setting(cfg, D, D)
        det = pr.PRISMDetector([FakeModel(1.0), FakeModel(0.7)][:nm], [400] * nm, w, PRIOR, persp, cfg,
                               rescorer=out["model"], device=None)
        for it in items:
            got, _ = det(cv2.imread(it["file"]))
            want = np.array([[c, s, *b] for c, s, b in out["preds_test"][it["stem"]]], np.float32).reshape(-1, 6)
            assert got.shape == want.shape, cfg
            assert np.allclose(got, want, atol=1e-4), cfg


def test_evaluate_preds_and_summary(cached, tmp_path):
    items, w, raws = cached
    persp = pr.PerspectivePrior(ROWS)
    cfg = pr.prism_cfg({"members": ["a", "b"], "views": "flip", "rescore": "none"})
    D = pr.build_split(raws, w, PRIOR, persp, cfg, items)
    out = pr.run_setting(cfg, D, D)
    stats = {**pr.cost_of(cfg, D["windows_per_image"], {"a": 7.0, "b": 20.0}),
             "windows_per_image": D["windows_per_image"], "share_zoomed": D["share_zoomed"]}
    m = pr.evaluate_preds("prism_s0", "prism", cfg, {"val": out["preds_val"], "test": out["preds_test"]},
                          {"val": items, "test": items}, {0: "crack", 1: "pothole"}, tmp_path / "ev", stats,
                          log=lambda *a: None)
    assert (tmp_path / "ev" / "preds_val.json.gz").exists()
    row = pr.summary_row(json.loads((tmp_path / "ev" / "metrics.json").read_text()), {"gpu": {"ms_mean": 30.0}}, 12.0)
    assert row["GFLOPs_per_image"] == pytest.approx(stats["GFLOPs_per_image"])
    assert row["passes_per_image"] == pytest.approx(4.0) and row["gpu_ms"] == 30.0
    assert 0 < m["test"]["coco"]["coco"]["all"]["AP50"] <= 1

"""Tests of scripts/sparc_yolo.py (SPARC-YOLO: a scale-specialist, perspective-aware routed committee).

The fake detectors of test_prism_yolo find painted rectangles and fire on grey patches (false alarms)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
cv2 = pytest.importorskip("cv2")
torch = pytest.importorskip("torch")
import pgz_yolo as pgz  # noqa: E402
import prism_yolo as pr  # noqa: E402
import sparc_yolo as sp  # noqa: E402
from test_prism_yolo import PRIOR, ROWS, FakeModel, _items, _random_specs  # noqa: E402

NAMES = {0: "crack", 1: "pothole"}


@pytest.fixture(scope="module")
def cached(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("sparc")
    items = _items(tmp, _random_specs(48, seed=3))
    w = pgz.grid_windows(0.5)
    raws = [pgz.predict_raw(FakeModel(gain, fa), items, 400, None, w, flip=True, batch=8, log=lambda *a: None)
            for gain, fa in ((1.0, 0.3), (0.7, 0.6))]
    persp = pr.PerspectivePrior(ROWS)
    return items, w, raws, persp, sp.gate_edges(ROWS, persp)


def test_cfg_grid_and_keys():
    edges = {"persp": [-0.4, 0.4], "size": [-6.0, -4.0]}
    a = sp.sparc_cfg({"members": ["n", "s"], "gate_edges": edges})
    assert a["fusion"] == "persp" and a["rescore"] == "none" and a["views"] == "pgz"
    b = sp.sparc_cfg({**a, "fusion": "uniform"})
    assert sp.cluster_key(a) == sp.cluster_key(b) and sp.cfg_key(a) != sp.cfg_key(b)
    for bad in ({"members": ["n"], "fusion": "x"}, {"members": ["n"], "fusion": "persp"}, {"members": []}):
        with pytest.raises(ValueError):
            sp.sparc_cfg(bad)
    assert "perspective-routed" in sp.describe(a) and "uniform" in sp.describe(b)
    g = sp.grid(["n", "s", "z"], ("flip", "pgz"), ("uniform", "persp"), {"gate_edges": edges})
    assert len(g) == 7 * 2 * 2 and len({sp.cfg_key(c) for c in g}) == len(g)


def test_gate_edges_and_bins(cached):
    *_, persp, edges = cached
    assert len(edges["persp"]) == 2 and len(edges["size"]) == 2
    assert edges["persp"][0] < edges["persp"][1] and edges["size"][0] < edges["size"][1]
    z = np.array([-5.0, 0.0, 5.0, np.nan])
    b = sp.gate_bins("persp", [-0.5, 0.5], np.zeros(4), z)
    assert b.tolist() == [0, 1, 2, 1]
    assert sp.gate_bins("size", [-6, -4], np.array([-7.0, -5.0, -1.0]), None).tolist() == [0, 1, 2]
    assert sp.gate_bins("global", [], np.zeros(3), None).tolist() == [0, 0, 0]


def test_uniform_is_prism_fusion_and_objective_is_exact(cached):
    items, w, raws, persp, edges = cached
    cfg = {"members": ["a", "b"], "views": "pgz", "fusion": "uniform", "gate_edges": edges}
    D = sp.build_split(raws, w, PRIOR, persp, cfg, items, NAMES)
    assert D["A"].shape == (len(D["heur"]), 2) and D["y"].sum() > 10 and (~D["y"]).sum() > 10
    assert np.allclose(D["A"].sum(1) / D["C"].sum(1), D["heur"])           # the sums give PRISM's fused score
    assert np.allclose(sp.route_scores(D, sp.fit_router(D, cfg)), D["heur"])
    out = sp.run_setting(cfg, D, D)
    Dp = pr.build_split(raws, w, PRIOR, persp, {**cfg, "rescore": "none"}, items)
    want = pr.run_setting({**sp.sparc_cfg(cfg), "rescore": "none"}, Dp, Dp)["preds_test"]
    assert out["preds_test"] == want
    # the fast fixed-label objective equals the COCO-style evaluation for the ranking the labels came from
    small = 0.01 * 400 * 300
    q = pgz.quick_scores(items, out["preds_val"], NAMES, small)
    f = sp.FastObjective(D).scores(D["heur"])
    assert f["AP50"] == pytest.approx(q["AP50"], abs=1e-9)
    assert f["AP50_small"] == pytest.approx(q["AP50_small"], abs=1e-9)
    assert out["val_fast"]["score"] == pytest.approx(f["score"])


def _toy(n_img=200, seed=0):
    """Clusters where member 0 knows the truth for small-for-their-row boxes (z < 0) and member 1 for the others."""
    rng = np.random.default_rng(seed)
    k = 6
    img = np.repeat(np.arange(n_img), k)
    n = len(img)
    y = rng.random(n) < 0.3
    z = rng.normal(0, 1.5, n)
    good = np.clip(0.5 + 0.35 * np.where(y, 1, -1) + rng.normal(0, 0.15, n), 0, 1)
    noise = rng.random(n)
    A = np.c_[np.where(z < 0, good, noise), np.where(z < 0, noise, good)]
    C = np.ones((n, 2))
    cls = rng.integers(0, 2, n)
    ngt = np.zeros((n_img, 2), int)
    for i, c, t in zip(img, cls, y):
        ngt[i, c] += int(t)
    small = z < 0
    return {"img": img, "cls": cls, "box": np.zeros((n, 4)), "heur": A.mean(1), "A": A, "C": C, "la": z - 5,
            "z": z, "y": y, "gt_small": y & small, "det_small": small, "classes": [0, 1], "ngt": ngt,
            "ngt_small": np.array([[int(((img == i) & (cls == c) & y & small).sum()) for c in (0, 1)]
                                   for i in range(n_img)]), "n_images": n_img,
            "stems": [f"i{i}" for i in range(n_img)], "members": ["a", "b"]}


def test_fit_router_learns_who_to_trust():
    D = _toy()
    edges = {"persp": [-0.01, 0.01], "size": [-5.6, -4.4]}
    base = {"members": ["a", "b"], "gate_edges": edges, "folds": 4}
    obj = sp.FastObjective(D)
    uni = obj(D["heur"])
    p = sp.fit_router(D, {**base, "fusion": "persp"})
    w = np.array(p["w"])
    assert w[0, 0] > w[1, 0] and w[1, 2] > w[0, 2]         # each member trusted where it knows best
    assert p["fit_score"] == pytest.approx(obj(sp.route_scores(D, p))) and p["fit_score"] > uni + 0.05
    pg = sp.fit_router(D, {**base, "fusion": "global"})
    assert len(pg["w"][0]) == 1 and obj(sp.route_scores(D, pg)) < p["fit_score"]
    # out-of-fold scores: still better than uniform, every cluster scored once, one weight set per fold
    oof, fits = sp.cross_fit(D, {**base, "fusion": "persp"})
    assert oof.shape == D["heur"].shape and len(fits) == 4 and obj(oof) > uni + 0.03
    rows = sp.router_table(p)
    assert len(rows) == 2 * 3 + 3 and rows[0]["bin"] == "smaller than usual"


def test_fold_fit_ignores_held_out_images():
    D = _toy(80)
    cfg = {"members": ["a", "b"], "gate_edges": {"persp": [-0.01, 0.01]}, "fusion": "persp"}
    imgs = np.arange(40)
    p1 = sp.fit_router(D, cfg, imgs)
    D2 = {**D, "A": D["A"].copy()}
    D2["A"][D["img"] >= 40] = np.random.default_rng(9).random((int((D["img"] >= 40).sum()), 2))
    assert sp.fit_router(D2, cfg, imgs)["w"] == p1["w"]


def test_pipeline_equals_cache_replay(cached):
    items, w, raws, persp, edges = cached
    items, raws_s = items[:8], []
    for r in raws:
        keep = lambda a: a[a[:, 0] < 8]
        raws_s.append({**{k: r[k] for k in ("windows", "meta")}, "stems": r["stems"][:8], "W": r["W"][:8],
                       "H": r["H"][:8], "g": keep(r["g"]), "f": keep(r["f"]), "w": keep(r["w"])})
    for cfg in ({"members": ["a", "b"], "views": "pgz", "fusion": "persp", "folds": 2},
                {"members": ["a", "b"], "views": "flip", "fusion": "size", "folds": 2},
                {"members": ["a"], "views": "glance", "fusion": "uniform"}):
        cfg = {**cfg, "gate_edges": edges}
        nm = len(cfg["members"])
        D = sp.build_split(raws_s[:nm], w, PRIOR, persp, cfg, items, NAMES)
        out = sp.run_setting(cfg, D, D)
        det = sp.SPARCDetector([FakeModel(1.0, 0.3), FakeModel(0.7, 0.6)][:nm], [400] * nm, w, PRIOR, persp, cfg,
                               router=out["router"], device=None)
        for it in items:
            got, _ = det(cv2.imread(it["file"]))
            want = np.array([[c, s, *b] for c, s, b in out["preds_test"][it["stem"]]], np.float32).reshape(-1, 6)
            assert got.shape == want.shape, cfg
            assert np.allclose(got, want, atol=1e-4), cfg


def test_evaluate_preds_writes_router(cached, tmp_path):
    items, w, raws, persp, edges = cached
    cfg = sp.sparc_cfg({"members": ["a", "b"], "views": "flip", "fusion": "persp", "gate_edges": edges, "folds": 3})
    D = sp.build_split(raws, w, PRIOR, persp, cfg, items, NAMES)
    out = sp.run_setting(cfg, D, D)
    stats = {**pr.cost_of(cfg, D["windows_per_image"], {"a": 7.0, "b": 14.0}),
             "windows_per_image": D["windows_per_image"], "share_zoomed": D["share_zoomed"]}
    m = sp.evaluate_preds("sparc_s0", "sparc", cfg, {"val": out["preds_val"], "test": out["preds_test"]},
                          {"val": items, "test": items}, NAMES, tmp_path / "ev", stats, out["router"],
                          log=lambda *a: None)
    saved = json.loads((tmp_path / "ev" / "metrics.json").read_text())
    assert saved["config_key"] == sp.cfg_key(cfg) and "out-of-fold" in saved["val_note"]
    assert json.loads((tmp_path / "ev" / "router.json").read_text())["fusion"] == "persp"
    row = pr.summary_row(saved, None, 5.0)
    assert row["passes_per_image"] == pytest.approx(4.0) and row["GFLOPs_per_image"] == pytest.approx(42.0)
    assert 0 < m["test"]["coco"]["coco"]["all"]["AP50"] <= 1

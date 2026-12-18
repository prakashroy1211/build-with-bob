"""Tests of scripts/granite.py (GRANITE: granularity-aware, resolution-graded transformer + CNN committee).

The high-resolution RF-DETR stage reuses hydra_detr's training (tested in test_hydra_detr.py and by the CPU run of
the notebook); here: the nesting relations and their suppression, the fast scoring against pf_yolo's COCO matching,
the fitting on validation, the memory fallbacks and the size-routed committee search."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import granite as gr  # noqa: E402
import hydra_detr as hd  # noqa: E402
import pf_yolo as pf  # noqa: E402
import sparc_yolo as sp  # noqa: E402

NAMES = {0: "crack", 1: "pothole"}


# ----------------------------------------------------------------------------------------------- nesting
def test_nest_flags_inside_and_holds():
    cls = [0, 0, 0, 1]
    score = [0.9, 0.5, 0.3, 0.8]
    box = [[0, 0, 100, 100],      # strong, large
           [10, 10, 40, 40],      # inside the large one, weaker  -> inside
           [200, 200, 220, 220],  # alone
           [10, 10, 40, 40]]      # same place as box 1 but another class: no relation
    inside, holds = gr.nest_flags(cls, score, box, tau=0.8, ratio=1.5)
    assert inside.tolist() == [False, True, False, False]
    assert holds.tolist() == [False, False, False, False]
    # the other way round: the small box is the stronger one, so the large one holds it
    inside, holds = gr.nest_flags([0, 0], [0.4, 0.9], [[0, 0, 100, 100], [10, 10, 40, 40]])
    assert inside.tolist() == [False, False] and holds.tolist() == [True, False]


def test_nest_flags_need_size_ratio_and_cover():
    # two boxes of almost the same size: not nested (that is NMS's business)
    inside, holds = gr.nest_flags([0, 0], [0.9, 0.5], [[0, 0, 100, 100], [0, 0, 95, 95]], tau=0.8, ratio=1.5)
    assert not inside.any() and not holds.any()
    # the small box is only half covered: not inside
    inside, _ = gr.nest_flags([0, 0], [0.9, 0.5], [[0, 0, 100, 100], [80, 80, 120, 120]], tau=0.8, ratio=1.5)
    assert not inside.any()
    # equal scores: the earlier box counts as the stronger one, deterministically
    inside, holds = gr.nest_flags([0, 0], [0.5, 0.5], [[0, 0, 100, 100], [10, 10, 40, 40]])
    assert inside.tolist() == [False, True] and holds.tolist() == [False, False]


def test_nest_suppress_scales_and_resorts_without_cascades():
    preds = {"a": [(0, 0.9, [0, 0, 100, 100]), (0, 0.8, [10, 10, 40, 40]), (0, 0.7, [12, 12, 30, 30])],
             "b": [(1, 0.5, [0, 0, 10, 10])], "c": []}
    same = gr.nest_suppress(preds, {"beta_in": 1.0, "beta_hold": 1.0})
    assert same == {k: list(v) for k, v in preds.items()}
    out = gr.nest_suppress(preds, {"tau": 0.8, "ratio": 1.5, "beta_in": 0.5, "beta_hold": 1.0})
    s = {tuple(b): sc for _, sc, b in out["a"]}
    assert s[(0.0, 0.0, 100.0, 100.0)] == pytest.approx(0.9)
    assert s[(10.0, 10.0, 40.0, 40.0)] == pytest.approx(0.4)
    assert s[(12.0, 12.0, 30.0, 30.0)] == pytest.approx(0.35)       # inside both; multiplied once, not twice
    assert [d[1] for d in out["a"]] == sorted([d[1] for d in out["a"]], reverse=True)
    assert out["b"] == preds["b"] and out["c"] == []
    h = gr.nest_suppress(preds, {"tau": 0.8, "ratio": 1.5, "beta_in": 1.0, "beta_hold": 0.5})
    # the large box holds weaker boxes only, so it keeps its score; nothing else holds anything
    assert {tuple(b): sc for _, sc, b in h["a"]} == {tuple(b): sc for _, sc, b in preds["a"]}


# ----------------------------------------------------------------------------------------------- fast scoring
def _random_split(seed, n=40):
    rng = np.random.default_rng(seed)
    items, preds = [], {}
    for i in range(n):
        W = H = 720
        gts = []
        for _ in range(rng.integers(0, 5)):
            w, h = rng.uniform(10, 300, 2)
            x, y = rng.uniform(0, W - w), rng.uniform(0, H - h)
            gts.append((int(rng.integers(0, 2)), x, y, x + w, y + h))
        P = []
        for c, x1, y1, x2, y2 in gts:                      # noisy copies of the labels, some nested parts
            if rng.random() < 0.8:
                j = rng.normal(0, 8, 4)
                P.append((c, float(rng.uniform(0.3, 1)), [x1 + j[0], y1 + j[1], x2 + j[2], y2 + j[3]]))
            if rng.random() < 0.5:
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                P.append((c, float(rng.uniform(0.1, 0.9)), [cx - 5, cy - 5, cx + 5 + (x2 - x1) / 4, cy + 5]))
        for _ in range(rng.integers(0, 6)):                # background
            w, h = rng.uniform(10, 200, 2)
            x, y = rng.uniform(0, W - w), rng.uniform(0, H - h)
            P.append((int(rng.integers(0, 2)), float(rng.uniform(0, 0.7)), [x, y, x + w, y + h]))
        P.sort(key=lambda t: -t[1])
        stem = f"im{i}"
        items.append({"stem": stem, "W": W, "H": H, "boxes": gts})
        preds[stem] = P
    return items, preds


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_fast_score_matches_pf_matching(seed):
    items, preds = _random_split(seed)
    small = 0.01 * 720 * 720
    T = gr.det_table(items, preds, NAMES, small)
    f = gr.fast_score(T)
    assert f["AP50"] == pytest.approx(pf.fast_ap(pf.match_records(items, preds, NAMES)), abs=1e-9)
    assert f["AP50_small"] == pytest.approx(pf.fast_ap(pf.match_records(items, preds, NAMES, (0.0, small))), abs=1e-9)
    assert f["score"] == pytest.approx(0.5 * (f["AP50"] + f["AP50_small"]))


def test_fit_nest_learns_to_demote_nested_false_boxes():
    # every label is a large box; detectors also fire strongly on parts inside it: the parts are false
    items, preds = [], {}
    rng = np.random.default_rng(3)
    for i in range(60):
        x, y = rng.uniform(0, 400, 2)
        big = [x, y, x + 200, y + 150]
        items.append({"stem": f"im{i}", "W": 720, "H": 720, "boxes": [(0, *big)]})
        s_big = float(rng.uniform(0.3, 0.9))
        parts = [(0, float(rng.uniform(0.2, 0.95) * s_big), [x + 10, y + 10, x + 60, y + 50]),
                 (0, float(rng.uniform(0.2, 0.95) * s_big), [x + 100, y + 60, x + 160, y + 120])]
        bg = [(0, float(rng.uniform(0.2, 0.6)), [600, 600, 700, 700])]
        preds[f"im{i}"] = sorted([(0, s_big, big)] + parts + bg, key=lambda t: -t[1])
    small = 0.01 * 720 * 720
    T = gr.det_table(items, preds, {0: "crack"}, small)
    f = gr.fit_nest(T)
    assert f["params"]["beta_in"] < 1.0
    assert f["fitted_score"] > f["plain"]["score"]
    exact = pf.fast_ap(pf.match_records(items, gr.nest_suppress(preds, f["params"]), {0: "crack"}))
    assert exact > pf.fast_ap(pf.match_records(items, preds, {0: "crack"}))
    assert len(f["tried"]) == len(gr.nest_grid())
    cf = gr.cross_fit_nest(items, preds, {0: "crack"}, small, folds=3)
    assert set(cf) == {"plain", "out_of_fold", "folds"} and len(cf["folds"]) == 3
    assert cf["out_of_fold"]["AP50"] >= cf["plain"]["AP50"]


def test_fit_nest_keeps_the_plain_committee_without_nesting():
    items, preds = _random_split(5, n=10)
    preds = {k: [d for d in v if d is v[0]] for k, v in preds.items()}     # one box per image: nothing nests
    T = gr.det_table(items, preds, NAMES, 0.01 * 720 * 720)
    f = gr.fit_nest(T)
    assert f["params"] == gr.NEST_DEFAULTS
    assert gr.params_key(f["params"]) == gr.params_key(None)


# ----------------------------------------------------------------------------------------------- recipe and memory
def test_hr_extra_is_a_valid_rfdetr_train_config(tmp_path):
    e = gr.hr_extra()
    assert e["lr_scheduler"] == "cosine" and e["expanded_scales"] is False
    rfconfig = pytest.importorskip("rfdetr.config")
    rfconfig.TrainConfig(dataset_dir=str(tmp_path), output_dir=str(tmp_path), lr=5e-5, epochs=12, **e)


def test_memory_plans_keep_the_images_per_step():
    plans = gr.memory_plans(4, 4)
    assert [(p["batch"], p["grad_accum"], p["checkpointing"]) for p in plans] == \
        [(4, 4, False), (2, 8, False), (1, 16, False), (1, 16, True)]
    assert all(p["batch"] * p["grad_accum"] == 16 for p in plans)
    assert gr.memory_plans(1, 16)[-1] == {"batch": 1, "grad_accum": 16, "checkpointing": True}


def test_is_oom_and_tail_log():
    assert gr.is_oom("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB")
    assert gr.is_oom("RuntimeError: CUDA error: out of memory")
    assert not gr.is_oom("RuntimeError: the multi-GPU training stopped with exit code 1")
    seen = []
    t = gr.TailLog(n=3, out=seen.append)
    for k in range(5):
        t(f"line {k}")
    assert seen == [f"line {k}" for k in range(5)]
    assert t.text() == "line 2\nline 3\nline 4"


def test_rf_model_passes_model_settings():
    rfdetr = pytest.importorskip("rfdetr")   # noqa: F841
    m = hd.rf_model("nano", 320, None, device="cpu", gradient_checkpointing=True)
    assert m.model_config.gradient_checkpointing is True and m.model_config.resolution == 320


# ----------------------------------------------------------------------------------------------- committee search
def _base(fusion="global", calibrate=False):
    cfg = sp.sparc_cfg({"members": ["a", "b", "c", "rf"], "views": "flip", "fusion": fusion,
                        "gate_edges": {"size": [-6.0, -4.5], "persp": [-0.5, 0.5]}})
    return {"cfg": cfg, "calibrate": calibrate}


def test_routed_search_tries_size_routing_and_drops():
    calls = []

    def score(s):
        m, fu = tuple(s["cfg"]["members"]), s["cfg"]["fusion"]
        calls.append((m, fu, s["calibrate"]))
        v = 0.50 + 0.02 * ("hr" in m) + 0.004 * (fu == "global") + 0.008 * (fu == "size") - 0.001 * len(m)
        v += 0.01 * ("b" not in m and "hr" in m)             # b hurts once hr is in
        return {"score": v}

    best, tried = gr.routed_search(score, _base(), "hr", log=lambda *a: None)
    assert calls[0] == (("a", "b", "c", "rf"), "global", False)      # the reference, as chosen before
    assert calls[1] == (("hr",), "uniform", False)
    assert {c[1] for c in calls[2:5]} == {"uniform", "global", "size"}
    assert best["cfg"]["fusion"] == "size" and "hr" in best["cfg"]["members"] and "b" not in best["cfg"]["members"]
    assert not best["calibrate"]
    keys = [hd.setting_key(t) for t, _ in tried]
    assert len(keys) == len(set(keys))


def test_routed_search_keeps_alignment_and_the_reference_when_nothing_helps():
    best, _ = gr.routed_search(lambda s: {"score": 0.6 if "hr" not in s["cfg"]["members"] else 0.5},
                               _base("global", True), "hr", log=lambda *a: None)
    assert best["cfg"]["members"] == ["a", "b", "c", "rf"] and best["calibrate"]
    assert best["cfg"]["fusion"] == "global"


def test_nest_choice_follows_the_out_of_fold_check():
    p = {"tau": 0.9, "ratio": 1.25, "beta_in": 1.0, "beta_hold": 0.4}
    better = {"plain": {"AP50": 0.50, "AP50_small": 0.40}, "out_of_fold": {"AP50": 0.51, "AP50_small": 0.40}}
    worse = {"plain": {"AP50": 0.50, "AP50_small": 0.40}, "out_of_fold": {"AP50": 0.51, "AP50_small": 0.38}}
    used, on = gr.nest_choice(p, better)
    assert on and used == p
    used, on = gr.nest_choice(p, worse)
    assert not on and used == gr.NEST_DEFAULTS
    used, on = gr.nest_choice(p, better, tol=0.01)          # a gain of 0.005 is not above a tolerance of 0.01
    assert not on
    preds = {"a": [(0, 0.9, [0.0, 0.0, 100.0, 100.0]), (0, 0.5, [10.0, 10.0, 20.0, 20.0])]}
    assert gr.nest_suppress(preds, gr.NEST_DEFAULTS) == preds   # "off" changes nothing

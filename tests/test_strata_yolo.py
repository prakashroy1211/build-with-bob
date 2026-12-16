"""Tests of scripts/strata_yolo.py (STRATA-YOLO: committee self-training with stratified pseudo-labels and
scale-adaptive consensus), and of the small additions it needs in prism_yolo, sparc_yolo and pgz_yolo.

The fake detectors of test_prism_yolo find painted rectangles (score grows with the rectangle's size) and fire on
grey patches (false alarms)."""
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
cv2 = pytest.importorskip("cv2")
torch = pytest.importorskip("torch")
yaml = pytest.importorskip("yaml")
import pgz_yolo as pgz  # noqa: E402
import prism_yolo as pr  # noqa: E402
import sparc_yolo as sp  # noqa: E402
import strata_yolo as st  # noqa: E402
from test_prism_yolo import PRIOR, ROWS, FakeModel, _items, _random_specs  # noqa: E402

NAMES = {0: "crack", 1: "pothole"}
TEACHERS = ((1.0, 0.3), (0.7, 0.6))


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("strata")
    (tmp / "val").mkdir()
    (tmp / "pool").mkdir()
    val = _items(tmp / "val", _random_specs(60, seed=5))
    pool = _items(tmp / "pool", _random_specs(16, seed=9))
    w = pgz.grid_windows(0.5)
    persp = pr.PerspectivePrior(ROWS)
    edges = sp.gate_edges(ROWS, persp)
    cfg = sp.sparc_cfg({"members": ["a", "b"], "views": "flip", "fusion": "uniform", "gate_edges": edges})
    raws_v = [pgz.predict_raw(FakeModel(g, f), val, 400, None, w, flip=True, batch=8, log=lambda *a: None)
              for g, f in TEACHERS]
    raws_p = [pgz.predict_raw(FakeModel(g, f), pool, 400, None, [], flip=True, batch=8, log=lambda *a: None)
              for g, f in TEACHERS]
    Dv = sp.build_split(raws_v, w, PRIOR, persp, cfg, val, NAMES)
    Dp = sp.build_split(raws_p, w, PRIOR, persp, cfg)
    return {"tmp": tmp, "val": val, "pool": pool, "w": w, "persp": persp, "edges": edges, "cfg": cfg,
            "raws_v": raws_v, "raws_p": raws_p, "Dv": Dv, "Dp": Dp}


# ----------------------------------------------------------------------------------------------- additions elsewhere
def test_scale_adaptive_consensus_merges_small_boxes_only():
    W = H = 720
    small = [np.array([[0, 0.6, 100, 100, 120, 120]], np.float32), np.array([[0, 0.4, 104, 104, 124, 124]], np.float32)]
    large = [np.array([[0, 0.6, 100, 100, 300, 300]], np.float32), np.array([[0, 0.4, 140, 140, 340, 340]], np.float32)]
    for boxes, merged in ((small, True), (large, False)):
        src = [(boxes[0], 0, "g", 1.0, None), (boxes[1], 1, "g", 1.0, None)]
        plain = pr.cluster_image(src, W, H)
        same = pr.cluster_image(src, W, H, fuse_iou_small=None)
        for k in plain:
            np.testing.assert_array_equal(plain[k], same[k])
        assert len(plain["cls"]) == 2                                   # IoU 0.47 < 0.55: split
        sac = pr.cluster_image(src, W, H, fuse_iou_small=0.4)
        assert len(sac["cls"]) == (1 if merged else 2)
        if merged:
            assert sac["heur"][0] == pytest.approx(0.5)                 # both members agree: the mean
            assert sac["heur"][0] > plain["heur"].max() * 0.8


def test_sparc_settings_carry_the_threshold(setup):
    a = setup["cfg"]
    b = sp.sparc_cfg({**a, "fuse_iou_small": 0.4})
    assert sp.cluster_key(a) != sp.cluster_key(b) and sp.cfg_key(a) != sp.cfg_key(b)
    assert sp.cluster_key(a) == pr.cluster_key(a)                       # unchanged without it
    assert "IoU 0.4" in sp.describe(b) and "IoU" not in sp.describe(a)
    D = sp.build_split(setup["raws_v"], setup["w"], PRIOR, setup["persp"], b, setup["val"], NAMES)
    assert len(D["heur"]) <= len(setup["Dv"]["heur"])


def test_cache_without_windows_gives_the_same_clusters(setup):
    raws = [pgz.predict_raw(FakeModel(g, f), setup["val"][:12], 400, None, [], flip=True, batch=8,
                            log=lambda *a: None) for g, f in TEACHERS]
    assert len(raws[0]["w"]) == 0 and len(raws[0]["windows"]) == 0
    full = [{**r, "g": r["g"][r["g"][:, 0] < 12], "f": r["f"][r["f"][:, 0] < 12], "w": r["w"][r["w"][:, 0] < 12],
             "stems": r["stems"][:12], "W": r["W"][:12], "H": r["H"][:12]} for r in setup["raws_v"]]
    a = sp.build_split(raws, setup["w"], PRIOR, setup["persp"], setup["cfg"])
    b = sp.build_split(full, setup["w"], PRIOR, setup["persp"], setup["cfg"])
    for k in ("cls", "box", "heur", "A", "C"):
        np.testing.assert_allclose(a[k], b[k])
    with pytest.raises(Exception):   # zoom views need the windows
        sp.build_split(raws, setup["w"], PRIOR, setup["persp"], {**setup["cfg"], "views": "all"})


# ----------------------------------------------------------------------------------------------- pool
def test_extract_pool_and_items(tmp_path):
    img = cv2.imencode(".jpg", np.full((30, 40, 3), 90, np.uint8))[1].tobytes()
    z = tmp_path / "off.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("RDD/India/test/images/India_000001.jpg", img)
        zf.writestr("RDD/India/test/images/India_000002.JPG", img)
        zf.writestr("RDD/India/train/images/India_000003.jpg", img)
        zf.writestr("__MACOSX/RDD/India/test/images/._India_000001.jpg", b"x")
        zf.writestr("RDD/India/test/images/notes.txt", b"x")
    files = st.extract_pool(z, tmp_path / "pool")
    assert [f.name for f in files] == ["India_000001.jpg", "India_000002.JPG"]
    assert st.extract_pool(z, tmp_path / "pool") == files              # again: nothing changes
    items = st.pool_items(files)
    assert [it["stem"] for it in items] == ["India_000001", "India_000002"]
    assert items[0]["W"] == 40 and items[0]["H"] == 30 and items[0]["boxes"] == []


def test_near_duplicates_are_left_out(tmp_path):
    rng = np.random.default_rng(0)
    base = rng.integers(0, 255, (120, 160, 3)).astype(np.uint8)
    base = cv2.GaussianBlur(base, (9, 9), 3)
    other = cv2.GaussianBlur(rng.integers(0, 255, (120, 160, 3)).astype(np.uint8), (9, 9), 3)
    near = np.clip(base.astype(int) + rng.integers(-6, 7, base.shape), 0, 255).astype(np.uint8)
    for name, im in (("ref", base), ("near", near), ("other", other)):
        cv2.imwrite(str(tmp_path / f"{name}.png"), im)
    mk = lambda n: {"file": str(tmp_path / f"{n}.png"), "stem": n}
    s = st.signatures([tmp_path / "near.png", tmp_path / "other.png", tmp_path / "ref.png"])
    assert np.allclose(np.linalg.norm(s, axis=1), 1, atol=1e-3)
    best, arg = st.near_duplicates(s[:2], s[2:])
    assert best[0] > 0.98 and best[1] < 0.5 and arg.tolist() == [0, 0]
    kept, dropped = st.filter_pool([mk("near"), mk("other")], [mk("ref")], 0.95)
    assert [it["stem"] for it in kept] == ["other"]
    assert dropped[0]["stem"] == "near" and dropped[0]["near"] == "ref" and dropped[0]["r"] > 0.98
    assert st.filter_pool([mk("other")], [], 0.95)[0] == [mk("other")]


# ----------------------------------------------------------------------------------------------- thresholds
def test_f1_threshold_is_the_brute_force_best():
    rng = np.random.default_rng(1)
    s = np.round(rng.random(80), 2)               # ties on purpose
    y = rng.random(80) < s
    n_gt = int(y.sum()) + 7
    t = st._f1_threshold(s, y, n_gt, 0.05, 0.95)
    f1 = lambda t: 2 * (y & (s >= t)).sum() / ((s >= t).sum() + n_gt)
    cands = [v for v in np.unique(s) if 0.05 <= v <= 0.95]
    assert f1(t) == pytest.approx(max(f1(v) for v in cands))
    assert st._f1_threshold(s, y, 0, 0.05, 0.95) is None
    assert st._f1_threshold(np.array([0.99]), np.array([True]), 1, 0.05, 0.95) is None


def test_stratified_thresholds_beat_one_threshold_in_every_stratum(setup):
    Dv, val, persp, edges = setup["Dv"], setup["val"], setup["persp"], setup["edges"]
    for kind in ("size", "persp"):
        T = st.choose_thresholds(Dv, val, persp, {"strata": kind}, edges)
        G = st.choose_thresholds(Dv, val, persp, {"strata": "class"}, edges)
        assert np.asarray(T["thr"]).shape == (len(Dv["classes"]), 3) and np.asarray(G["thr"]).shape[1] == 1
        qt = st.label_quality(Dv, val, T, persp, kind, edges, NAMES)
        qg = st.label_quality(Dv, val, G, persp, kind, edges, NAMES)
        assert len(qt) == len(Dv["classes"]) * 3 + 1 and qt[-1]["class"] == "all"
        f1 = lambda r: 0.0 if not r["pseudo-labels"] or not r["ground truth"] or not r["precision"] else \
            2 * r["precision"] * r["recall"] / (r["precision"] + r["recall"])
        for a, b in zip(qt[:-1], qg[:-1]):
            assert (a["class"], a["stratum"]) == (b["class"], b["stratum"])
            assert f1(a) >= f1(b) - 1e-9
    # the fake detectors score small rectangles low: the small stratum gets the lowest threshold (strata: tertiles of
    # the size of these images' cracks)
    rows = [(b[0], (b[1] + b[3]) / 2 / it["W"], (b[2] + b[4]) / 2 / it["H"], (b[3] - b[1]) / it["W"],
             (b[4] - b[2]) / it["H"]) for it in val for b in it["boxes"] if b[0] == 0]
    e = sp.gate_edges(rows, persp)
    T = st.choose_thresholds(Dv, val, persp, {"strata": "size"}, e)
    assert not any(T["fallback"][0]) and T["thr"][0][0] < T["thr"][0][2]
    G = st.choose_thresholds(Dv, val, persp, {"strata": "class"}, e)
    qt = st.label_quality(Dv, val, T, persp, "size", e, NAMES)
    qg = st.label_quality(Dv, val, G, persp, "size", e, NAMES)
    # one threshold per class must be low enough for the small cracks, so it lets in the false alarms of larger size
    assert qt[-1]["precision"] > qg[-1]["precision"] and qt[-1]["recall"] >= qg[-1]["recall"]


def test_keep_mask_and_fallback(setup):
    Dv = setup["Dv"]
    T = {"strata": "class", "edges": [], "classes": Dv["classes"], "thr": [[0.5]] * len(Dv["classes"])}
    np.testing.assert_array_equal(st.keep_mask(Dv, T), Dv["heur"] >= 0.5)
    T0 = {**T, "classes": [0], "thr": [[0.0]]}
    assert not st.keep_mask(Dv, T0)[Dv["cls"] == 1].any()               # an unknown class is never kept
    # a stratum without ground truth takes its class's threshold over all strata
    items = [{**it, "boxes": [b for b in it["boxes"] if (b[3] - b[1]) * (b[4] - b[2]) > 900]} for it in setup["val"]]
    D = sp.build_split(setup["raws_v"], setup["w"], PRIOR, setup["persp"], setup["cfg"], items, NAMES)
    T = st.choose_thresholds(D, items, setup["persp"], {"strata": "size"}, setup["edges"])
    G = st.choose_thresholds(D, items, setup["persp"], {"strata": "class"}, setup["edges"])
    assert T["fallback"][0][0] and T["thr"][0][0] == G["thr"][0][0]


def test_pseudo_labels(setup):
    Dp, raws = setup["Dp"], setup["raws_p"]
    T = st.choose_thresholds(setup["Dv"], setup["val"], setup["persp"], {"strata": "persp"}, setup["edges"])
    L = st.pseudo_labels(Dp, T, raws[0]["W"], raws[0]["H"], {"max_boxes": 50})
    assert list(L) == Dp["stems"]
    n = sum(len(v) for v in L.values())
    assert 0 < n <= int(st.keep_mask(Dp, T).sum())
    for v in L.values():
        for c, cx, cy, w, h in v:
            assert c in (0, 1) and 0 <= cx - w / 2 + 1e-6 and cx + w / 2 <= 1 + 1e-6 and w > 0 and h > 0
    one = st.pseudo_labels(Dp, T, raws[0]["W"], raws[0]["H"], {"max_boxes": 1})
    assert all(len(v) <= 1 for v in one.values())
    # the kept boxes are the image's strongest
    i = next(k for k, s in enumerate(Dp["stems"]) if L[s])
    m = st.keep_mask(Dp, T) & (Dp["img"] == i)
    r = np.where(m)[0][np.argmax(Dp["heur"][m])]
    W, H = raws[0]["W"][i], raws[0]["H"][i]
    assert one[Dp["stems"][i]][0][1] == pytest.approx((Dp["box"][r, 0] + Dp["box"][r, 2]) / 2 / W, abs=1e-5)
    rows = st.label_stats(L, setup["persp"], "persp", setup["edges"], [0, 1], NAMES)
    assert sum(r["pseudo-labels"] for r in rows) == n and rows[0]["class"] == "crack"
    with pytest.raises(ValueError):
        st.pl_cfg({"strata": "x"})
    k = st.pl_key({}, setup["cfg"], Dp["stems"], setup["edges"])
    assert k == st.pl_key({}, setup["cfg"], Dp["stems"][::-1], setup["edges"])
    assert k != st.pl_key({"strata": "class"}, setup["cfg"], Dp["stems"], setup["edges"])
    assert k != st.pl_key({}, setup["cfg"], Dp["stems"][1:], setup["edges"])


def test_teacher_cfg():
    sel = {"proposed": {"members": ["base_736", "s_736", "hr_1024"], "views": "flip", "fusion": "persp"}}
    c = st.teacher_cfg(sel, ["base_736", "hr_1024", "st_n"], {"fuse_iou": 0.55})
    assert c["members"] == ["base_736", "hr_1024"] and c["views"] == "flip" and c["fusion"] == "uniform"
    c = st.teacher_cfg(None, ["base_736", "s_736"], {})
    assert c["members"] == ["base_736", "s_736"] and c["views"] == "flip"


# ----------------------------------------------------------------------------------------------- student data
def test_write_student_data(setup, tmp_path):
    root = tmp_path / "data"
    for s in ("train", "val", "test"):
        (root / s / "images").mkdir(parents=True)
        (root / s / "labels").mkdir(parents=True)
        cv2.imwrite(str(root / s / "images" / f"{s}0.jpg"), np.zeros((20, 20, 3), np.uint8))
        (root / s / "labels" / f"{s}0.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    (root / "data.yaml").write_text("path: .\ntrain: train/images\nval: val/images\ntest: test/images\n"
                                    "names:\n  0: crack\n  1: pothole\n")
    pool = setup["pool"][:3]
    files = {it["stem"]: it["file"] for it in pool}
    labels = {pool[0]["stem"]: [[0, 0.5, 0.5, 0.1, 0.2]], pool[1]["stem"]: [],
              pool[2]["stem"]: [[1, 0.2, 0.3, 0.1, 0.1], [0, 0.6, 0.6, 0.2, 0.1]]}
    out = tmp_path / "student"
    y = st.write_student_data(root / "data.yaml", files, labels, out, "k1")
    d = yaml.safe_load(y.read_text())
    assert d["train"] == [str(out / "images"), str(root / "train" / "images")]
    assert d["val"] == str(root / "val" / "images") and d["test"] == str(root / "test" / "images")
    assert d["names"] == {0: "crack", 1: "pothole"}
    assert len(list((out / "images").iterdir())) == 3
    lab = (out / "labels" / f"pl_{pool[2]['stem']}.txt").read_text().splitlines()
    assert lab == ["1 0.200000 0.300000 0.100000 0.100000", "0 0.600000 0.600000 0.200000 0.100000"]
    assert (out / "labels" / f"pl_{pool[1]['stem']}.txt").read_text() == ""
    assert json.loads((out / "done.json").read_text()) == {"key": "k1", "images": 3, "boxes": 3}
    marker = out / "images" / "marker"
    marker.write_text("x")
    st.write_student_data(root / "data.yaml", files, labels, out, "k1")
    assert marker.exists()                                              # same key: reused
    st.write_student_data(root / "data.yaml", files, labels, out, "k2", {"keep_empty": False})
    assert not marker.exists() and len(list((out / "images").iterdir())) == 2
    from yolo_compare import split_items
    assert [it["stem"] for it in split_items(y, "val")] == ["val0"]
    try:
        from ultralytics.data.utils import check_det_dataset
    except ImportError:
        return
    info = check_det_dataset(str(y))
    assert len(info["train"]) == 2 and info["nc"] == 2

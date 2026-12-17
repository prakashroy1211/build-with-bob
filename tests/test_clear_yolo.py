"""Tests of scripts/clear_yolo.py (CLEAR-YOLO: diagnosis of the errors, label agreement between frames of the same
spot, the review package, corrected labels and the train + validation data)."""
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
cv2 = pytest.importorskip("cv2")
yaml = pytest.importorskip("yaml")
pytest.importorskip("pycocotools")
import clear_yolo as cl  # noqa: E402
import pf_yolo as pf  # noqa: E402
import yolo_compare as yc  # noqa: E402

NAMES = {0: "crack", 1: "pothole"}
SMALL = 0.01 * 400 * 400


def _it(stem, boxes, W=400, H=400, file=""):
    return {"file": file, "stem": stem, "W": W, "H": H, "boxes": [tuple(b) for b in boxes]}


# ----------------------------------------------------------------------------------------------- geometry, AP
def test_iou_mat_and_union_box():
    iou, ioa_a, ioa_b = cl.iou_mat([[0, 0, 10, 10]], [[0, 0, 10, 10], [5, 0, 15, 10], [0, 0, 20, 20], [50, 50, 60, 60]])
    np.testing.assert_allclose(iou[0], [1.0, 50 / 150, 0.25, 0.0])
    np.testing.assert_allclose(ioa_a[0], [1.0, 0.5, 1.0, 0.0])
    np.testing.assert_allclose(ioa_b[0], [1.0, 0.5, 0.25, 0.0])
    assert cl.union_box([[0, 5, 10, 10], [3, 0, 20, 8]]) == [0.0, 0.0, 20.0, 10.0]


def _random_case(seed, n=40):
    rng = np.random.default_rng(seed)
    items, preds = [], {}
    for i in range(n):
        boxes, P = [], []
        for _ in range(rng.integers(0, 4)):
            x, y = rng.uniform(0, 300, 2)
            w, h = rng.uniform(8, 90, 2)
            c = int(rng.integers(0, 2))
            boxes.append((c, x, y, x + w, y + h))
            if rng.random() < 0.8:
                j = rng.normal(0, 4, 4)
                P.append((c, float(rng.uniform(0.2, 1)), [x + j[0], y + j[1], x + w + j[2], y + h + j[3]]))
        for _ in range(rng.integers(0, 3)):
            x, y = rng.uniform(0, 300, 2)
            P.append((int(rng.integers(0, 2)), float(rng.uniform(0, 0.7)), [x, y, x + 30, y + 30]))
        items.append(_it(f"im{i}", boxes))
        preds[f"im{i}"] = P
    return items, preds


def test_coco_ap_matches_the_project_metrics_and_iou_sweep_is_monotone():
    items, preds = _random_case(0)
    m = yc.coco_size_metrics(items, preds, NAMES)
    a = cl.coco_ap(items, preds, NAMES, (0.5, 0.75))
    assert a[0.5]["AP"] == pytest.approx(m["coco"]["all"]["AP50"], abs=1e-9)
    assert a[0.75]["AP"] == pytest.approx(m["coco"]["all"]["AP75"], abs=1e-9)
    small = cl.coco_ap(items, preds, NAMES, (0.5,), (0.0, m and 0.01 * 400 * 400))
    assert small[0.5]["AP"] == pytest.approx(m["relative"]["small"]["AP50"], abs=1e-9)
    rows = cl.iou_sweep(items, preds, NAMES, SMALL)
    ap = [r["AP"] for r in rows]
    assert ap == sorted(ap, reverse=True) and [r["IoU"] for r in rows] == [0.1, 0.2, 0.3, 0.4, 0.5, 0.75]
    assert cl.coco_ap(items, {}, NAMES)[0.5]["AP"] == 0.0


# ----------------------------------------------------------------------------------------------- error types
def _typed_case():
    gt = [(0, 100, 100, 200, 140),    # 0 crack: matched (tp), then duplicated
          (0, 10, 10, 40, 40),        # 1 crack: a box of the other class on it
          (0, 220, 220, 300, 300),    # 2 crack: a small box inside it
          (1, 300, 20, 330, 50),      # 3 pothole: a big box holds it
          (1, 20, 300, 60, 340),      # 4 pothole: a box at IoU about 0.3
          (0, 150, 300, 190, 340)]    # 5 crack: only a pothole box at IoU about 0.3 near it
    P = [(0, 0.95, [100, 100, 200, 140]),     # tp
         (0, 0.90, [102, 101, 199, 141]),     # duplicate
         (1, 0.85, [10, 10, 40, 40]),         # wrong class
         (0, 0.80, [240, 240, 270, 270]),     # inside label 2
         (1, 0.75, [290, 10, 360, 70]),       # holds label 3
         (1, 0.70, [40, 310, 80, 350]),       # localisation (IoU 0.23)
         (1, 0.65, [150, 320, 190, 360]),     # other class, IoU 1/3 -> cls_loc
         (0, 0.60, [350, 350, 390, 390])]     # background
    return [_it("a", gt), _it("b", [])], {"a": P, "b": [(0, 0.5, [10, 10, 50, 50])]}


def test_det_types_name_every_error():
    items, preds = _typed_case()
    types, matched = cl.det_types(items, preds)
    assert [types["a"][k] for k in range(8)] == ["tp", "dup", "cls", "gran_inside", "gran_holds", "loc", "cls_loc",
                                                 "bg"]
    assert types["b"] == {0: "bg_empty"} and matched["a"] == {0}
    t2, _ = cl.det_types(items, preds, t=0.72)            # a threshold keeps the strongest ones only
    assert set(t2["a"]) == {0, 1, 2, 3, 4}
    t3, _ = cl.det_types(items, preds, max_det=1)          # pycocotools' cap is per image AND class
    assert set(t3["a"]) == {0, 2}


def test_error_breakdown_and_missed_label_types():
    items, preds = _typed_case()
    b = cl.error_breakdown(items, preds, 0.0, SMALL)
    assert b["TP"] == 1 and b["FP"] == 8 and b["FN"] == 5
    assert b["fp"] == {"dup": 1, "cls": 1, "gran_inside": 1, "gran_holds": 1, "loc": 1, "cls_loc": 1, "bg": 1,
                       "bg_empty": 1}
    assert b["fn"] == {"cls": 1, "gran": 2, "loc": 1, "missed": 1}
    assert b["fn_small"]["missed"] == 0 and b["fn_small"]["cls"] == 1   # label 1 (30 x 30) is small
    b2 = cl.error_breakdown(items, preds, 0.97, SMALL)
    assert b2["TP"] == 0 and b2["fn"]["below"] == 1                       # label 0 found below the threshold
    rows = cl.breakdown_rows(b)
    assert {r["what"] for r in rows} == {"false positive", "missed label"}


def test_oracle_table():
    items, preds = _random_case(1)
    rows = cl.oracle_table(items, preds, NAMES, SMALL)
    assert rows[0]["AP50"] == pytest.approx(pf.fast_ap(pf.match_records(items, preds, NAMES)))
    assert all(r["gain"] >= -1e-9 for r in rows[1:])
    perfect = rows[-1]
    types, _ = cl.det_types(items, preds)
    keep = cl.drop_types(preds, types, cl.ERROR_TYPES)
    assert all(types[s][k] == "tp" for s, P in preds.items() for k in range(len(P)) if P[k] in keep[s])
    assert perfect["AP50"] == pytest.approx(cl.coco_ap(items, keep, NAMES)[0.5]["AP"], abs=1e-6)


def test_gt_structure():
    items = [_it("a", [(0, 0, 0, 100, 100), (0, 10, 10, 40, 40), (1, 50, 50, 70, 70), (0, 200, 200, 220, 220)])]
    g = cl.gt_structure(items)
    assert g["boxes"] == 4 and g["nested_same_class"] == 2 and g["nested_other_class"] == 2
    assert g["per_class"][0] == {"boxes": 3, "nested_same_class": 2}


# ----------------------------------------------------------------------------------------------- tolerant F1
def test_tolerant_matching_merges_and_splits():
    parts = [(0, 100, 100, 132, 120), (0, 134, 100, 166, 120), (0, 168, 100, 200, 120)]   # three labels in a row
    items = [_it("m", parts), _it("s", [(0, 100, 200, 200, 220)])]
    preds = {"m": [(0, 0.9, [100, 100, 200, 120])],                    # one box over all three: a merge
             "s": [(0, 0.8, [100, 200, 149, 220]), (0, 0.7, [151, 200, 200, 220])]}   # two over one: a split
    n = cl.tolerant_counts(items, preds, 0.5, small_px2=SMALL)
    assert (n["gt"], n["det"], n["m_gt"], n["m_det"], n["merges"], n["splits"]) == (4, 3, 4, 3, 1, 1)
    s = cl.tolerant_scores(n)
    assert s["F1"] == 1.0 and s["R small"] == 1.0
    d, g = yc.match(items, preds)
    assert yc.at_threshold(d, g, 0.5, NAMES)["F1"] == 0.0                # the standard F1 sees only errors
    assert cl.tolerant_scores(cl.tolerant_counts(items, preds, 0.95))["F1"] == 0.0
    t, f = cl.best_tolerant_threshold(items, preds)
    assert f == 1.0 and t <= 0.7


def test_tolerant_matching_needs_the_union_to_fit():
    items = [_it("m", [(0, 100, 100, 120, 120), (0, 150, 150, 170, 170)])]
    preds = {"m": [(0, 0.9, [100, 100, 390, 390])]}                    # holds both, but mostly empty road
    n = cl.tolerant_counts(items, preds, 0.5)
    assert n["m_gt"] == 0 and n["merges"] == 0


# ----------------------------------------------------------------------------------------------- frame pairs
def _texture(seed, W=480, H=360):
    rng = np.random.default_rng(seed)
    img = cv2.GaussianBlur((rng.random((H, W)) * 255).astype(np.uint8), (0, 0), 1.2)
    for _ in range(150):
        x, y = int(rng.integers(0, W - 20)), int(rng.integers(0, H - 20))
        cv2.rectangle(img, (x, y), (x + int(rng.integers(4, 20)), y + int(rng.integers(4, 20))), int(rng.integers(0, 255)), -1)
    return img


def test_align_finds_a_shift_and_warp_boxes_follows_it():
    a = _texture(0)
    M = np.float32([[1, 0, 12], [0, 1, -7]])
    b = cv2.warpAffine(a, M, (a.shape[1], a.shape[0]), borderMode=cv2.BORDER_REFLECT)
    Hm, n = cl.align(a, b, band=(0.0, 1.0))
    assert Hm is not None and n >= 80
    np.testing.assert_allclose(Hm[:2, 2], [12, -7], atol=1.0)
    w = cl.warp_boxes([(1, 100, 100, 140, 130), (0, 470, 10, 520, 40)], Hm, 480, 360)
    assert len(w) == 1 and w[0][0] == 1                                  # the second one leaves the frame
    np.testing.assert_allclose(w[0][1:], [112, 93, 152, 123], atol=1.5)


def test_greedy_agree_and_near_pairs():
    A = [(0, 0, 0, 10, 10), (1, 20, 20, 30, 30)]
    B = [(0, 1, 1, 11, 11), (0, 20, 20, 30, 30)]
    assert cl.greedy_agree(A, B, 0.5) == 1 and cl.greedy_agree(A, [], 0.5) == 0
    rng = np.random.default_rng(0)
    s = rng.normal(size=(5, 64))
    s[3] = s[1] + 0.01 * rng.normal(size=64)
    s /= np.linalg.norm(s, axis=1, keepdims=True)
    pairs = cl.near_pairs(s, 0.97, chunk=2)
    assert [(i, j) for i, j, _ in pairs] == [(1, 3)]


def test_frame_pair_agreement(tmp_path):
    a = _texture(1, 480, 480)
    b = cv2.warpAffine(a, np.float32([[1, 0, 10], [0, 1, 0]]), (480, 480), borderMode=cv2.BORDER_REFLECT)
    c = _texture(2, 480, 480)
    for n, img in (("a", a), ("b", b), ("c", c)):
        cv2.imwrite(str(tmp_path / f"{n}.png"), img)
    items = [{"file": str(tmp_path / "a.png"), "stem": "a", "W": 480, "H": 480, "split": "train",
              "boxes": [(1, 100, 150, 160, 200), (0, 200, 250, 300, 280)]},
             {"file": str(tmp_path / "b.png"), "stem": "b", "W": 480, "H": 480, "split": "test",
              "boxes": [(1, 110, 150, 170, 200)]},                       # the crack was not labelled here
             {"file": str(tmp_path / "c.png"), "stem": "c", "W": 480, "H": 480, "split": "val", "boxes": []}]
    import strata_yolo as st
    sigs = st.signatures([it["file"] for it in items])
    r = cl.frame_pair_agreement(items, sigs, r_min=-1.0, log=None)    # every pair is a candidate; only a-b aligns
    s = r["summary"]
    assert s["candidate_pairs"] == 3 and s["aligned_pairs_with_labels"] == 1 and s["cross_split_candidates"] == 3
    p = r["pairs"][0]
    assert (p["a"], p["b"], p["boxes_a"], p["boxes_b"], p["matched@0.5"]) == ("a", "b", 2, 1, 1)
    assert s["agreement_F1@0.5"] == pytest.approx(2 / 3)
    assert p["move"] == pytest.approx(10, abs=1.5)                    # the camera "moved" 10 px: a nearly identical frame
    assert s["still_pairs"] == 1 and s["still_agreement_F1@0.5"] == pytest.approx(2 / 3)
    r = cl.frame_pair_agreement(items, sigs, r_min=-1.0, still_px=5, log=None)
    assert r["summary"]["still_pairs"] == 0 and r["summary"]["pairs"] == 1


# ----------------------------------------------------------------------------------------------- review
def _review_case(tmp_path):
    img = np.full((400, 400, 3), 128, np.uint8)
    cv2.imwrite(str(tmp_path / "x.jpg"), img)
    cv2.imwrite(str(tmp_path / "y.jpg"), img)
    cv2.imwrite(str(tmp_path / "z.jpg"), img)
    f = lambda s: str(tmp_path / f"{s}.jpg")
    items = [_it("x", [(0, 100, 100, 132, 120), (0, 134, 100, 166, 120), (0, 168, 100, 200, 120),
                       (1, 300, 300, 330, 330), (0, 20, 20, 60, 40)], file=f("x")),
             _it("y", [], file=f("y")), _it("z", [(1, 50, 50, 90, 90)], file=f("z"))]
    pa = {"x": [(0, 0.9, [100, 100, 200, 120]),          # holds labels 0, 1 and 2: GRANULARITY
                (0, 0.8, [250, 50, 290, 80]),            # nothing near: MISSING
                (0, 0.7, [300, 300, 330, 330]),          # a crack on the pothole label: CLASS
                (0, 0.6, [20, 20, 60, 40])],             # supports label 4
          "y": [(1, 0.9, [10, 10, 50, 50])],             # MISSING on an image without labels
          "z": [(1, 0.9, [50, 50, 90, 90])]}
    pb = {"x": [(0, 0.95, [101, 100, 201, 121]),         # the same GRANULARITY place: merged with a's
                (1, 0.9, [300, 300, 330, 330])],
          "y": [], "z": [(1, 0.9, [50, 50, 90, 90])]}
    return items, {"a": pa, "b": pb}, {"a": 0.5, "b": 0.5}


def test_suggestions_find_each_kind_and_merge_sources(tmp_path):
    items, P, T = _review_case(tmp_path)
    rows = cl.suggestions(items, P, T, NAMES, "test")
    kinds = [(r["image"], r["kind"]) for r in rows]
    assert kinds == [("x", "MISSING"), ("x", "GRANULARITY"), ("x", "CLASS"), ("y", "MISSING")]
    g = rows[1]
    assert g["gt_ids"] == "0;1;2" and g["sources"] == "a+b" and g["score"] == 0.95
    assert json.loads(g["gt_boxes"])[1] == [0, 134.0, 100.0, 166.0, 120.0]
    assert rows[2]["class"] == "crack" and rows[2]["gt_ids"] == "3"
    assert [r["id"] for r in rows] == ["test-0001", "test-0002", "test-0003", "test-0004"]
    assert set(cl.CSV_FIELDS) <= set(rows[0])
    # a label nothing supports
    P2 = {"a": {**P["a"], "x": P["a"]["x"][:3]}, "b": P["b"]}
    rows2 = cl.suggestions(items, P2, T, NAMES, "test")
    u = [r for r in rows2 if r["kind"] == "UNSUPPORTED"]
    assert len(u) == 1 and u[0]["gt_ids"] == "4" and u[0]["sources"] == "a+b"
    assert len(cl.suggestions(items, P2, T, NAMES, "test", max_rows=2)) == 2


def test_audit_rows_are_random_unflagged_images(tmp_path):
    items = [_it(f"i{k}", []) for k in range(30)]
    a = cl.audit_rows(items, {"i1", "i2"}, 5, "val", seed=3)
    b = cl.audit_rows(items, {"i1", "i2"}, 5, "val", seed=3)
    assert a == b and len(a) == 5 and not {"i1", "i2"} & {r["image"] for r in a}
    assert all(r["kind"] == "AUDIT" and r["id"].startswith("val-A") for r in a)
    assert len(cl.audit_rows(items[:3], {"i0"}, 10, "val")) == 2


def test_write_review_package(tmp_path):
    items, P, T = _review_case(tmp_path)
    rows = cl.suggestions(items, P, T, NAMES, "test") + cl.audit_rows(items, {"x", "y"}, 1, "test")
    page = cl.write_review(rows, items, NAMES, tmp_path / "rev", "CLEAR review: test labels",
                           filename="decisions_test.csv")
    assert page.exists() and len(list((tmp_path / "rev" / "tiles").glob("*.jpg"))) == len(rows)
    with open(tmp_path / "rev" / "suggestions.csv") as f:
        assert [r["id"] for r in csv.DictReader(f)] == [r["id"] for r in rows]
    h = page.read_text()
    assert "test-0001" in h and "<script>" in h and "Save decisions_test.csv" in h and '"decisions_test.csv"' in h
    if shutil.which("node"):
        js = h.split("<script>")[1].split("</script>")[0]
        (tmp_path / "p.js").write_text(js)
        assert subprocess.run(["node", "--check", str(tmp_path / "p.js")]).returncode == 0
    t = cv2.imread(str(tmp_path / "rev" / "tiles" / "test-0002.jpg"))
    assert t is not None and t.shape[1] > t.shape[0]


def _decide(path, answers):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "decision", "new_class", "note"])
        for row in answers:
            w.writerow(row)


def test_decisions_make_corrected_labels(tmp_path):
    items, P, T = _review_case(tmp_path)
    P2 = {"a": {**P["a"], "x": P["a"]["x"][:3]}, "b": P["b"]}
    rows = cl.suggestions(items, P2, T, NAMES, "test")
    ids = {r["kind"] + r["image"]: r["id"] for r in rows}
    _decide(tmp_path / "d.csv", [(ids["MISSINGx"], "no", "", ""), (ids["GRANULARITYx"], "replace", "", "one network"),
                                 (ids["CLASSx"], "Keep", "", ""), (ids["UNSUPPORTEDx"], "remove", "", "shadow"),
                                 (ids["MISSINGy"], "add", "crack", ""), ("test-9999", "add", "", ""), ("", "", "", "")])
    dec, problems = cl.read_decisions(tmp_path / "d.csv", rows)
    assert problems == ["line 7: unknown id 'test-9999'"]
    assert {r["id"]: r["decision"] for r in dec}[ids["CLASSx"]] == "keep"
    new, log, problems = cl.apply_decisions(items, dec, NAMES)
    assert problems == [] and len(log) == 3
    x = {b[1:]: b[0] for b in new[0]["boxes"]}
    assert (101.0, 100.0, 201.0, 121.0) in x and (20, 20, 60, 40) not in x and (300, 300, 330, 330) in x  # the stronger box
    assert len(new[0]["boxes"]) == 2
    assert new[1]["boxes"] == [(0, 10.0, 10.0, 50.0, 50.0)]              # added as crack, as the reviewer said
    assert new[2]["boxes"] == items[2]["boxes"]
    assert cl.change_summary(items, new) == {"images": 3, "images_changed": 2, "boxes_before": 6, "boxes_after": 4}
    assert items[0]["boxes"][0] == (0, 100, 100, 132, 120)              # the original items are not changed


def test_decisions_refuse_changed_labels_bad_answers_and_repeat_additions(tmp_path):
    items, P, T = _review_case(tmp_path)
    rows = cl.suggestions(items, P, T, NAMES, "test")
    g = next(r for r in rows if r["kind"] == "GRANULARITY")
    c = next(r for r in rows if r["kind"] == "CLASS")
    m = next(r for r in rows if r["kind"] == "MISSING" and r["image"] == "y")
    _decide(tmp_path / "d.csv", [(g["id"], "replace", "", ""), (c["id"], "remove", "", ""), (m["id"], "add", "", "")])
    dec, problems = cl.read_decisions(tmp_path / "d.csv", rows)
    assert len(problems) == 1 and "'remove' is not an answer for CLASS" in problems[0]
    moved = [dict(items[0], boxes=[(0, 90, 100, 132, 120)] + items[0]["boxes"][1:])] + items[1:]
    new, log, problems = cl.apply_decisions(moved, dec, NAMES)
    assert len(problems) == 1 and "not the ones that were reviewed" in problems[0]
    assert new[0]["boxes"] == moved[0]["boxes"] and new[1]["boxes"] == [(1, 10.0, 10.0, 50.0, 50.0)]
    twice = [dict(m, id="a", decision="add"), dict(m, id="b", decision="add", x1=11.0)]
    new, _, _ = cl.apply_decisions(items, twice, NAMES)
    assert len(new[1]["boxes"]) == 1
    rel = [dict(c, kind="UNSUPPORTED", decision="relabel")]
    new, _, problems = cl.apply_decisions(items, rel, NAMES)
    assert problems == [] and new[0]["boxes"][3][0] == 0                 # pothole -> the other class
    chg = [dict(c, decision="change")]
    assert cl.apply_decisions(items, chg, NAMES)[0][0]["boxes"][3][0] == 0
    bad = [dict(m, decision="add", new_class="manhole")]
    assert "unknown class" in cl.apply_decisions(items, bad, NAMES)[2][0]


# ----------------------------------------------------------------------------------------------- data, evaluation
def _dataset(tmp_path):
    root = tmp_path / "data"
    for split, n in (("train", 3), ("val", 2), ("test", 2)):
        (root / split / "images").mkdir(parents=True)
        (root / split / "labels").mkdir(parents=True)
        for k in range(n):
            cv2.imwrite(str(root / split / "images" / f"{split}{k}.jpg"), np.full((200, 300, 3), 100, np.uint8))
            (root / split / "labels" / f"{split}{k}.txt").write_text("0 0.5 0.5 0.2 0.1\n")
    (root / "data.yaml").write_text("train: train/images\nval: val/images\ntest: test/images\nnc: 2\n"
                                    "names:\n  0: crack\n  1: pothole\n")
    return root / "data.yaml"


def test_write_split_round_trip_and_trainval_yaml(tmp_path):
    y = _dataset(tmp_path)
    val = yc.split_items(y, "val")
    fixed = [dict(val[0], boxes=[(1, 30.0, 40.0, 90.0, 100.0)]), val[1]]
    img_dir = cl.write_split(fixed, tmp_path / "val_corrected")
    tv = cl.trainval_yaml(y, tmp_path / "tv" / "data.yaml", img_dir)
    d = yaml.safe_load(open(tv))
    assert d["train"] == [str(y.parent / "train/images"), str(img_dir)] and d["val"] == str(img_dir)
    assert d["test"] == str(y.parent / "test/images") and d["names"] == {0: "crack", 1: "pothole"}
    back = yc.split_items(tv, "val")
    assert [b[0] for b in back[0]["boxes"]] == [1]
    np.testing.assert_allclose(back[0]["boxes"][0][1:], [30, 40, 90, 100], atol=0.01)
    plain = yaml.safe_load(open(cl.trainval_yaml(y, tmp_path / "tv2.yaml")))
    assert plain["train"] == [str(y.parent / "train/images"), str(y.parent / "val/images")]
    assert cl.fixed_epochs({"best_epoch": 68}) == 68 and cl.fixed_epochs({"best_epoch": 4}) == 30
    assert cl.fixed_epochs(None) == 100


def test_evaluate_on_perfect_and_empty_predictions():
    items, _ = _random_case(2)
    perfect = {it["stem"]: [(c, 0.9, [x1, y1, x2, y2]) for c, x1, y1, x2, y2 in it["boxes"]] for it in items}
    r = cl.evaluate_on(items, perfect, NAMES, SMALL, 0.5, "original")
    assert r["AP50"] == pytest.approx(1.0) and r["F1"] == 1.0 and r["tolerant F1"] == 1.0 and r["labels"] == "original"
    assert {"AP50 small", "AR100 small", "R small", "tolerant R small", "AP50 crack", "AP50 pothole"} <= set(r)
    e = cl.evaluate_on(items, {}, NAMES, SMALL, 0.5)
    assert e["AP50"] == 0.0 and e["F1"] == 0.0
    assert cl.f1_threshold(items, perfect) == 0.9

#!/usr/bin/env python3
"""CLEAR-YOLO: Consistency-aware Labels, Evaluation And Retraining, for small road damage in Indian street-view
images.

Used by kaggle/CLEAR_YOLO_small_damage.ipynb, which carries this file and scripts/strata_yolo.py, sparc_yolo.py,
prism_yolo.py, pgz_yolo.py, pf_yolo.py and yolo_compare.py.

Why a new method, and why not a new detector (measured on the STRATA notebook's output, RDD2022 India, 2 classes,
test split, original pixels; "small" = under 1 % of the image area)
  * Five different methods (PF, PGZ, PRISM, SPARC, STRATA) all end near 0.52 AP50 and 0.40 small AP50.
  * The detectors FIND the damage: 92 % of the labelled boxes have a detection with IoU >= 0.5 among the top 100
    (85 % of the small ones). AP50 is low because the RANKING is judged against labels that disagree with themselves.
  * Half of the confident false positives (49 %) are the same damage boxed at another granularity: one box over a
    crack network where the label has several boxes, or the other way round. A third are boxes on places without a
    label (many on images with no label at all), and some of them are real, unlabelled damage.
  * Two nearly identical photos of the same spot (near-duplicate frames, aligned by a homography) have boxes that
    agree at box F1 0.54 only (IoU 0.5, 20 pairs); over all aligned pairs it is 0.33, alignment error included.
    No detector can predict which of two equally good boxes a labeller drew.
  * Removing every error from the ranking (an oracle that knows the test labels) gives 0.90 AP50: that is the
    ceiling of this test set, not a target a detector can reach.
  So the method is about the labels and the evaluation, plus the best detector trained on all labelled images.

The method
  1. Diagnose (no training): AP at IoU 0.1 ... 0.75, error types of every detection (TIDE-like, with two new
     granularity types: a box that holds a labelled box, a box that lies inside one), the oracle table (AP when one
     error type is removed), and a granularity-tolerant F1 (one-to-one IoU >= 0.5 matches first, then one detection
     over several labelled boxes, or several detections over one, when their union box has IoU >= 0.5 with it;
     in the spirit of DetEval's many-to-one matching for text detection).
  2. Measure the label noise directly: near-duplicate frames of the same spot, aligned by ORB features and a RANSAC
     homography, their boxes warped into one frame and compared (agreement F1).
  3. Model-assisted, bias-controlled review of the validation and test labels by a person, with written box rules:
     two detectors that differ (the one-pass baseline and the STRATA committee) suggest places where the labels may be
     wrong (MISSING damage, another GRANULARITY, an UNSUPPORTED label, a wrong CLASS); the reviewer sees the image,
     never the detector or its score, and decides by the rules. A random audit of images without any suggestion
     estimates the errors the detectors cannot point at. Every change is logged; the original labels stay the
     main result, the corrected labels are a second, clearly marked result.
  4. Every earlier setting is evaluated on the original and on the corrected labels with the same code, so the
     comparison stays fair; paired bootstrap on the test images.
  5. The final detector: the STRATA committee (chosen on validation by the STRATA notebook and frozen), with its
     trainable members retrained on train + validation for the number of epochs validation chose for them
     (no selection on seen data). The test split is used once.

Pieces
  iou_mat, union_box                                       geometry
  coco_ap, iou_sweep                                       pycocotools AP at any IoU thresholds and area range
  det_types, fn_types, error_breakdown, oracle_table        error types and the oracle
  gt_structure                                             how often labelled boxes nest
  tolerant_counts, tolerant_scores, best_tolerant_threshold the granularity-tolerant F1
  near_pairs, align, warp_boxes, greedy_agree,
  frame_pair_agreement                                     label agreement between frames of the same spot
  suggestions, audit_rows, review_tile, write_review        the review package (tiles, CSV, an HTML page)
  read_decisions, apply_decisions, write_split              the reviewer's decisions -> corrected labels
  evaluate_on, metric_row                                  every metric of one setting on one label set
  trainval_yaml, fixed_epochs                              the final training data and its epoch count
"""
import contextlib
import csv
import html
import io
import json
import os
import shutil
from pathlib import Path

import numpy as np

try:   # in the notebook, the helper files sit next to this one
    import pf_yolo as pf
    import yolo_compare as yc
except ImportError:   # pragma: no cover
    from scripts import pf_yolo as pf
    from scripts import yolo_compare as yc

ERROR_TYPES = ("dup", "cls", "gran_holds", "gran_inside", "loc", "cls_loc", "bg", "bg_empty")
TYPE_LABELS = {
    "tp": "true positive",
    "dup": "duplicate (the damage is already matched)",
    "cls": "wrong class",
    "gran_holds": "granularity: the box holds a labelled box",
    "gran_inside": "granularity: the box lies inside a labelled box",
    "loc": "localisation (0.1 <= IoU < 0.5)",
    "cls_loc": "wrong class and localisation",
    "bg": "background: no label near",
    "bg_empty": "background: image without any label",
}
FN_LABELS = {
    "below": "found, but below the threshold",
    "gran": "granularity (a kept box holds it or lies inside it)",
    "loc": "localisation (a kept box with 0.1 <= IoU < 0.5)",
    "cls": "wrong class (a kept box of the other class)",
    "missed": "missed (no box near)",
}
ORACLE_GROUPS = (
    ("granularity: box holds a labelled box", ("gran_holds",)),
    ("granularity: box inside a labelled box", ("gran_inside",)),
    ("granularity (both)", ("gran_holds", "gran_inside")),
    ("background: image without any label", ("bg_empty",)),
    ("background: no label near", ("bg",)),
    ("localisation", ("loc",)),
    ("wrong class", ("cls", "cls_loc")),
    ("duplicates", ("dup",)),
    ("all errors (perfect ranking)", ERROR_TYPES),
)
KINDS = ("MISSING", "GRANULARITY", "UNSUPPORTED", "CLASS", "AUDIT")
DECISIONS = {   # the answers a reviewer may give; the first ones change the labels
    "MISSING": ("add", "no", "unsure"),
    "GRANULARITY": ("replace", "keep", "unsure"),
    "UNSUPPORTED": ("remove", "relabel", "keep", "unsure"),
    "CLASS": ("change", "keep", "unsure"),
    "AUDIT": ("errors", "ok", "unsure"),
}
CHANGES = {"add", "replace", "remove", "relabel", "change"}
CSV_FIELDS = ("id", "split", "image", "kind", "class", "x1", "y1", "x2", "y2", "gt_ids", "gt_boxes", "sources",
              "score", "decision", "new_class", "note")
REVIEW_RULES = (
    ("P1", "One box per pothole: the whole hole, tight, its rim included."),
    ("P2", "One box per connected crack network (alligator or block cracking, a crack with its branches)."),
    ("P3", "A long single crack gets one box while it runs straight; split it where it bends sharply or where a gap "
           "of clean road at least as wide as the crack's box is short."),
    ("P4", "No box on patches, manholes, shadows, wet marks, tyre marks, oil, road markings or the road's edge."),
    ("P5", "Damage that is too far or too blurred to tell what it is gets no box; damage you can see clearly gets one, "
           "however small."),
    ("P6", "When unsure, choose 'unsure': the label stays as it is."),
)


# ----------------------------------------------------------------------------------------------- geometry
def iou_mat(A, B) -> tuple:
    """IoU, and intersection over the area of each A box (rows) and each B box (columns): three (len A, len B)
    arrays."""
    A, B = np.asarray(A, float).reshape(-1, 4), np.asarray(B, float).reshape(-1, 4)
    ix = np.clip(np.minimum(A[:, None, 2], B[None, :, 2]) - np.maximum(A[:, None, 0], B[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(A[:, None, 3], B[None, :, 3]) - np.maximum(A[:, None, 1], B[None, :, 1]), 0, None)
    inter = ix * iy
    aa = np.maximum((A[:, 2] - A[:, 0]) * (A[:, 3] - A[:, 1]), 1e-9)
    ab = np.maximum((B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1]), 1e-9)
    return inter / np.maximum(aa[:, None] + ab[None] - inter, 1e-9), inter / aa[:, None], inter / ab[None]


def union_box(B) -> list:
    B = np.asarray(B, float).reshape(-1, 4)
    return [float(B[:, 0].min()), float(B[:, 1].min()), float(B[:, 2].max()), float(B[:, 3].max())]


def _gt(it):
    G = it["boxes"]
    return (np.array([g[1:5] for g in G], float).reshape(-1, 4), np.array([int(g[0]) for g in G], int))


def _area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


# ----------------------------------------------------------------------------------------------- AP at any IoU
def coco_ap(items, preds, names, iou_thrs=(0.5,), area=None, max_det=100) -> dict:
    """pycocotools AP and recall (max_det detections per image) at each IoU threshold, for all objects or one area
    range (lo, hi) in px^2. Returns {thr: {AP, R, AP_class: {name: AP}}}."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    ids = {it["stem"]: i + 1 for i, it in enumerate(items)}
    anns, k = [], 0
    for it in items:
        for c, x1, y1, x2, y2 in it["boxes"]:
            k += 1
            anns.append({"id": k, "image_id": ids[it["stem"]], "category_id": int(c) + 1,
                         "bbox": [x1, y1, x2 - x1, y2 - y1], "area": (x2 - x1) * (y2 - y1), "iscrowd": 0})
    dets = [{"image_id": ids[s], "category_id": int(c) + 1, "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]],
             "score": float(sc)} for s, P in preds.items() if s in ids for c, sc, b in P]
    thrs = [float(t) for t in iou_thrs]
    if not anns or not dets:
        return {t: {"AP": 0.0, "R": 0.0, "AP_class": {}} for t in thrs}
    gt = COCO()
    gt.dataset = {"images": [{"id": i} for i in ids.values()], "annotations": anns,
                  "categories": [{"id": int(c) + 1, "name": n} for c, n in names.items()]}
    with contextlib.redirect_stdout(io.StringIO()):
        gt.createIndex()
        E = COCOeval(gt, gt.loadRes(dets), "bbox")
        E.params.iouThrs = np.array(thrs)
        E.params.maxDets = [1, 10, max_det]
        E.params.areaRng = [list(area)] if area is not None else [[0.0, 1e18]]
        E.params.areaRngLbl = ["x"]
        E.evaluate()
        E.accumulate()
    prec, rec = E.eval["precision"], E.eval["recall"]   # [T, R, K, A, M], [T, K, A, M]
    out = {}
    for t, thr in enumerate(thrs):
        p, r = prec[t, :, :, 0, -1], rec[t, :, 0, -1]
        per = {}
        for ki, n in enumerate(names.values()):
            q = prec[t, :, ki, 0, -1]
            per[n] = float(q[q > -1].mean()) if (q > -1).any() else float("nan")
        out[thr] = {"AP": float(p[p > -1].mean()) if (p > -1).any() else float("nan"),
                    "R": float(r[r > -1].mean()) if (r > -1).any() else float("nan"), "AP_class": per}
    return out


def iou_sweep(items, preds, names, small_px2, thrs=(0.1, 0.2, 0.3, 0.4, 0.5, 0.75)) -> list:
    """AP and recall (top 100) over all objects and small objects at each IoU threshold: how much of the gap to a
    perfect score is about WHERE the box is drawn, not WHETHER the damage is found."""
    a = coco_ap(items, preds, names, thrs)
    s = coco_ap(items, preds, names, thrs, (0.0, small_px2))
    return [{"IoU": t, "AP": a[t]["AP"], "AP small": s[t]["AP"], "recall (top 100)": a[t]["R"],
             "recall small (top 100)": s[t]["R"]} for t in a]


# ----------------------------------------------------------------------------------------------- error types
def det_types(items, preds, t=0.0, max_det=100) -> tuple:
    """The type of every detection with score >= t (the top max_det per image and class), COCO-style greedy matching at
    IoU 0.5 by score. Returns (types {stem: {index in preds[stem]: type}}, matched {stem: set of GT indices})."""
    types, matched = {}, {}
    for it in items:
        s = it["stem"]
        gb, gc = _gt(it)
        P, per_cls = [], {}
        for k, p in sorted(((k, p) for k, p in enumerate(preds.get(s, [])) if p[1] >= t), key=lambda x: -x[1][1]):
            per_cls[int(p[0])] = per_cls.get(int(p[0]), 0) + 1
            if per_cls[int(p[0])] <= max_det:      # pycocotools keeps the top max_det per image and class
                P.append((k, p))
        used, ty = set(), {}
        for k, (c, sc, b) in P:
            if len(gb):
                iou, ioa_d, ioa_g = (x[0] for x in iou_mat([b], gb))
            else:
                iou = ioa_d = ioa_g = np.zeros(0)
            same = gc == int(c)
            cand = [j for j in np.argsort(-iou, kind="stable") if same[j] and j not in used and iou[j] >= 0.5]
            if cand:
                used.add(int(cand[0]))
                ty[k] = "tp"
            elif not len(gb):
                ty[k] = "bg_empty"
            elif (same & (iou >= 0.5)).any():
                ty[k] = "dup"
            elif ((~same) & (iou >= 0.5)).any():
                ty[k] = "cls"
            elif (same & (ioa_g >= 0.7) & (iou >= 0.05)).any():
                ty[k] = "gran_holds"
            elif (same & (ioa_d >= 0.7) & (iou >= 0.05)).any():
                ty[k] = "gran_inside"
            elif (same & (iou >= 0.1)).any():
                ty[k] = "loc"
            elif ((~same) & (iou >= 0.1)).any():
                ty[k] = "cls_loc"
            else:
                ty[k] = "bg"
        types[s], matched[s] = ty, used
    return types, matched


def fn_types(items, preds, t, matched, small_px2=None) -> dict:
    """The type of every labelled box not matched at threshold t: {stem: {GT index: (type, small)}}."""
    out = {}
    for it in items:
        s = it["stem"]
        P = preds.get(s, [])
        kept = [p for p in P if p[1] >= t]
        r = {}
        for j, (gc, *gb) in enumerate(it["boxes"]):
            if j in matched.get(s, set()):
                continue
            small = small_px2 is not None and _area(gb) < small_px2
            same_all = [p[2] for p in P if int(p[0]) == gc]
            same_kept = [p[2] for p in kept if int(p[0]) == gc]
            other_kept = [p[2] for p in kept if int(p[0]) != gc]
            if same_all and iou_mat(same_all, [gb])[0].max() >= 0.5:
                typ = "below"
            elif same_kept and (lambda m: ((m[0][:, 0] >= 0.05) & ((m[1][:, 0] >= 0.7) | (m[2][:, 0] >= 0.7))).any())(
                    iou_mat(same_kept, [gb])):
                typ = "gran"
            elif same_kept and iou_mat(same_kept, [gb])[0].max() >= 0.1:
                typ = "loc"
            elif other_kept and iou_mat(other_kept, [gb])[0].max() >= 0.5:
                typ = "cls"
            else:
                typ = "missed"
            r[j] = (typ, small)
        out[s] = r
    return out


def error_breakdown(items, preds, t, small_px2) -> dict:
    """Counts at confidence t: TP, false positives by type, missed labelled boxes by type (and how many are small)."""
    types, matched = det_types(items, preds, t, max_det=10 ** 6)
    fp, n_tp = {}, 0
    for ty in types.values():
        for v in ty.values():
            if v == "tp":
                n_tp += 1
            else:
                fp[v] = fp.get(v, 0) + 1
    fn, fn_small = {}, {}
    for r in fn_types(items, preds, t, matched, small_px2).values():
        for typ, small in r.values():
            fn[typ] = fn.get(typ, 0) + 1
            fn_small[typ] = fn_small.get(typ, 0) + int(small)
    n_fp, n_fn = sum(fp.values()), sum(fn.values())
    p = n_tp / max(n_tp + n_fp, 1)
    r = n_tp / max(n_tp + n_fn, 1)
    return {"t": t, "TP": n_tp, "FP": n_fp, "FN": n_fn, "P": p, "R": r, "F1": 2 * p * r / max(p + r, 1e-12),
            "fp": fp, "fn": fn, "fn_small": fn_small}


def breakdown_rows(b) -> list:
    """error_breakdown as table rows."""
    rows = [{"what": "false positive", "type": TYPE_LABELS[k], "count": v, "share": v / max(b["FP"], 1),
             "small": None} for k, v in sorted(b["fp"].items(), key=lambda x: -x[1])]
    rows += [{"what": "missed label", "type": FN_LABELS[k], "count": v, "share": v / max(b["FN"], 1),
              "small": b["fn_small"].get(k, 0)} for k, v in sorted(b["fn"].items(), key=lambda x: -x[1])]
    return rows


def drop_types(preds, types, kinds) -> dict:
    kinds = set(kinds)
    return {s: [p for k, p in enumerate(P) if types.get(s, {}).get(k, "out") not in kinds] for s, P in preds.items()}


def oracle_table(items, preds, names, small_px2, groups=ORACLE_GROUPS) -> list:
    """AP50 and small AP50 when one error type is taken out of the ranking (at every score). Uses the test labels:
    an upper bound that shows where the lost points are, never a result."""
    types, _ = det_types(items, preds, 0.0)
    q = lambda P: (pf.fast_ap(pf.match_records(items, P, names)),
                   pf.fast_ap(pf.match_records(items, P, names, (0.0, small_px2))))
    a0, s0 = q(preds)
    rows = [{"removed": "nothing (the real result)", "AP50": a0, "AP50 small": s0, "gain": 0.0, "gain small": 0.0}]
    for label, kinds in groups:
        a, s = q(drop_types(preds, types, kinds))
        rows.append({"removed": label, "AP50": a, "AP50 small": s, "gain": a - a0, "gain small": s - s0})
    return rows


def gt_structure(items) -> dict:
    """How often a labelled box is nested in (or holds) another labelled box (>= 70 % of the smaller one, IoU < 0.5)
    of the same class or of the other class, or overlaps a box of the same class."""
    n = nest_same = nest_other = overlap_same = 0
    per = {}
    for it in items:
        gb, gc = _gt(it)
        if not len(gb):
            continue
        iou, ioa_a, ioa_b = iou_mat(gb, gb)
        for j in range(len(gb)):
            others = np.arange(len(gb)) != j
            same, other = (gc == gc[j]) & others, (gc != gc[j]) & others
            nested = (np.maximum(ioa_a[j], ioa_b[j]) >= 0.7) & (iou[j] < 0.5)
            ns = bool((nested & same).any())
            n += 1
            nest_same += ns
            nest_other += bool((nested & other).any())
            overlap_same += bool(((iou[j] > 0) & same).any())
            c = per.setdefault(int(gc[j]), [0, 0])
            c[0] += 1
            c[1] += ns
    return {"boxes": n, "nested_same_class": nest_same, "nested_other_class": nest_other,
            "overlap_same_class": overlap_same, "per_class": {k: {"boxes": v[0], "nested_same_class": v[1]}
                                                               for k, v in sorted(per.items())}}


# ----------------------------------------------------------------------------------------------- tolerant F1
def tolerant_counts(items, preds, t, ioa=0.5, small_px2=None) -> dict:
    """Granularity-tolerant matching at confidence t. 1: one-to-one, IoU >= 0.5, same class, by score. 2 (merge): an
    unmatched detection over >= 2 unmatched labels of its class (each >= ioa inside it) whose union box has IoU >= 0.5
    with it. 3 (split): >= 2 unmatched detections over one unmatched label (each >= ioa inside it) whose union box has
    IoU >= 0.5 with it. Each label and detection is used once. small_px2: also count the small labels."""
    n = {"gt": 0, "det": 0, "m_gt": 0, "m_det": 0, "splits": 0, "merges": 0, "gt_small": 0, "m_gt_small": 0}
    for it in items:
        G = [(int(g[0]), list(g[1:5])) for g in it["boxes"]]
        P = [(int(p[0]), list(p[2])) for p in sorted(preds.get(it["stem"], []), key=lambda q: -q[1]) if p[1] >= t]
        small = [small_px2 is not None and _area(b) < small_px2 for _, b in G]
        n["gt"] += len(G)
        n["det"] += len(P)
        n["gt_small"] += sum(small)
        ug, ud = set(), set()
        if G and P:
            pb, gb = np.array([b for _, b in P]), np.array([b for _, b in G])
            iou, ioa_d, ioa_g = iou_mat(pb, gb)      # rows: detections, columns: labels
            pc, gc = np.array([c for c, _ in P]), np.array([c for c, _ in G])
            same = pc[:, None] == gc[None]
            for k in range(len(P)):                   # 1. one-to-one
                cand = [j for j in np.argsort(-iou[k], kind="stable") if same[k, j] and j not in ug and iou[k, j] >= 0.5]
                if cand:
                    ug.add(int(cand[0]))
                    ud.add(k)
            for k in range(len(P)):                   # 2. one detection over several labels
                if k in ud:
                    continue
                S = [j for j in range(len(G)) if same[k, j] and j not in ug and ioa_g[k, j] >= ioa]
                if len(S) >= 2 and yc._iou(P[k][1], union_box(gb[S])) >= 0.5:
                    ug.update(S)
                    ud.add(k)
                    n["merges"] += 1
            for j in range(len(G)):                   # 3. several detections over one label
                if j in ug:
                    continue
                S = [k for k in range(len(P)) if same[k, j] and k not in ud and ioa_d[k, j] >= ioa]
                if len(S) >= 2 and yc._iou(G[j][1], union_box(pb[S])) >= 0.5:
                    ud.update(S)
                    ug.add(j)
                    n["splits"] += 1
        n["m_gt"] += len(ug)
        n["m_det"] += len(ud)
        n["m_gt_small"] += sum(1 for j in ug if small[j])
    return n


def tolerant_scores(n) -> dict:
    p = n["m_det"] / n["det"] if n["det"] else 0.0
    r = n["m_gt"] / n["gt"] if n["gt"] else 0.0
    return {"P": p, "R": r, "F1": 2 * p * r / (p + r) if p + r else 0.0,
            "R small": n["m_gt_small"] / n["gt_small"] if n["gt_small"] else float("nan"),
            "splits": n["splits"], "merges": n["merges"]}


def best_tolerant_threshold(items, preds, grid=None) -> tuple:
    """The confidence (on a grid) that maximises the tolerant F1 of a labelled split, and that F1."""
    grid = np.round(np.arange(0.04, 0.6, 0.01), 3) if grid is None else grid
    best = max((tolerant_scores(tolerant_counts(items, preds, float(t)))["F1"], -float(t)) for t in grid)
    return -best[1], best[0]


# ----------------------------------------------------------------------------------------------- frame pairs
def near_pairs(sigs, r_min=0.97, chunk=1024) -> list:
    """All pairs (i, j, r), i < j, of signatures (strata_yolo.signatures) with correlation r >= r_min."""
    out = []
    sigs = np.asarray(sigs, np.float32)
    for a in range(0, len(sigs), chunk):
        R = sigs[a:a + chunk] @ sigs.T
        ii, jj = np.where(R >= r_min)
        for i, j in zip(ii, jj):
            if a + i < j:
                out.append((int(a + i), int(j), float(R[i, j])))
    return out


def align(img_a, img_b, band=(0.25, 0.72), n_features=3000, ransac_px=4.0) -> tuple:
    """Homography from grey image a to grey image b (ORB features in the band of rows that holds the road and the
    scene, not the sky or the car's bonnet; cross-checked matches; RANSAC). Returns (H or None, inliers)."""
    import cv2
    if img_a is None or img_b is None:
        return None, 0
    orb = cv2.ORB_create(n_features)
    ka, da = orb.detectAndCompute(img_a, _band_mask(img_a, band))
    kb, db = orb.detectAndCompute(img_b, _band_mask(img_b, band))
    if da is None or db is None or len(ka) < 30 or len(kb) < 30:
        return None, 0
    m = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, db)
    if len(m) < 30:
        return None, 0
    A = np.float32([ka[x.queryIdx].pt for x in m])
    B = np.float32([kb[x.trainIdx].pt for x in m])
    Hm, inl = cv2.findHomography(A, B, cv2.RANSAC, ransac_px)
    if Hm is None or inl is None:
        return None, 0
    return Hm, int(inl.sum())


def _band_mask(img, band):
    mask = np.zeros(img.shape[:2], np.uint8)
    mask[int(band[0] * img.shape[0]):int(band[1] * img.shape[0]), :] = 255
    return mask


def warp_boxes(boxes, Hm, W, H, min_visible=0.7) -> list:
    """Boxes (cls, x1, y1, x2, y2) mapped by homography Hm (the bounding box of the 4 warped corners), clipped to the
    W x H frame; a box with less than min_visible of its warped area inside the frame is left out."""
    import cv2
    out = []
    for c, x1, y1, x2, y2 in boxes:
        pts = np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]]).reshape(-1, 1, 2)
        q = cv2.perspectiveTransform(pts, np.asarray(Hm, np.float64)).reshape(-1, 2)
        bx = [q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()]
        cl = [max(bx[0], 0), max(bx[1], 0), min(bx[2], W), min(bx[3], H)]
        a = _area(bx)
        if a > 0 and _area(cl) / a >= min_visible:
            out.append((int(c), *[float(v) for v in cl]))
    return out


def greedy_agree(A, B, thr=0.5) -> int:
    """Greedy one-to-one matches between box lists A and B (cls, x1, y1, x2, y2) of the same class at IoU >= thr."""
    if not A or not B:
        return 0
    iou = iou_mat([x[1:] for x in A], [x[1:] for x in B])[0]
    iou[np.array([x[0] for x in A])[:, None] != np.array([x[0] for x in B])[None, :]] = 0
    n = 0
    while iou.size:
        i, j = np.unravel_index(np.argmax(iou), iou.shape)
        if iou[i, j] < thr:
            break
        n += 1
        iou[i, :] = 0
        iou[:, j] = 0
    return n


def frame_pair_agreement(items, sigs, r_min=0.97, min_inliers=80, det_tol=0.6, thrs=(0.5, 0.3, 0.1),
                         still_px=15.0, read=None, log=print) -> dict:
    """Label agreement between near-duplicate frames of the same spot. items: [{stem, file, W, H, boxes, split}];
    sigs: their signatures. A pair counts when the frames correlate >= r_min, align with >= min_inliers RANSAC
    inliers and a scale change |det(A) - 1| <= det_tol, and at least one of them has a label. Only boxes visible in
    both frames are compared. One homography cannot align the near road and the far background once the camera has
    moved forward, so over all pairs the agreement mixes label noise with alignment error. 'move' is how far the
    homography moves a road point (image centre, 80 % of the height); the pairs with move < still_px (nearly
    identical frames) measure the label noise almost alone. Returns {pairs, summary}."""
    import cv2
    read = read or (lambda f: cv2.imread(str(f), cv2.IMREAD_GRAYSCALE))
    cand = near_pairs(sigs, r_min)
    rows, cache = [], {}

    def img(i):
        if i not in cache:
            if len(cache) > 64:
                cache.pop(next(iter(cache)))
            cache[i] = read(items[i]["file"])
        return cache[i]

    for i, j, r in cand:
        A, B = items[i], items[j]
        if not A["boxes"] and not B["boxes"]:
            continue
        Hm, n_in = align(img(i), img(j))
        if Hm is None or n_in < min_inliers or abs(np.linalg.det(Hm[:2, :2]) - 1) > det_tol:
            continue
        Hinv = np.linalg.inv(Hm)
        Aw = warp_boxes(A["boxes"], Hm, B["W"], B["H"])           # a's boxes that are visible in b, in b's pixels
        Bv = [b for b in B["boxes"] if warp_boxes([b], Hinv, A["W"], A["H"])]   # b's boxes visible in a
        p = Hm @ np.array([A["W"] / 2, 0.8 * A["H"], 1.0])
        move = float(np.hypot(p[0] / p[2] - A["W"] / 2, p[1] / p[2] - 0.8 * A["H"]))
        row = {"a": A["stem"], "b": B["stem"], "split_a": A.get("split"), "split_b": B.get("split"), "r": round(r, 4),
               "inliers": n_in, "move": round(move, 1), "boxes_a": len(Aw), "boxes_b": len(Bv)}
        for t in thrs:
            row[f"matched@{t:g}"] = greedy_agree(Aw, Bv, t)
        rows.append(row)
    summ = {"candidate_pairs": len(cand),
            "cross_split_candidates": sum(items[i].get("split") != items[j].get("split") for i, j, _ in cand)}
    still = [r for r in rows if r["move"] < still_px]
    for tag, rs in (("", rows), ("still_", still)):
        na, nb = sum(r["boxes_a"] for r in rs), sum(r["boxes_b"] for r in rs)
        summ.update({f"{tag}pairs": len(rs), f"{tag}boxes_a": na, f"{tag}boxes_b": nb,
                     f"{tag}one_frame_empty": sum(1 for r in rs if (r["boxes_a"] == 0) != (r["boxes_b"] == 0))})
        for t in thrs:
            summ[f"{tag}agreement_F1@{t:g}"] = 2 * sum(r[f"matched@{t:g}"] for r in rs) / max(na + nb, 1)
    summ["aligned_pairs_with_labels"] = summ["pairs"]
    summ["still_px"] = still_px
    if log:
        log(f"{len(cand)} near-duplicate pairs (r >= {r_min}); {len(rows)} aligned pairs with labels, "
            f"{len(still)} of them nearly identical frames (a road point moves < {still_px:g} px)")
        for tag, what in (("still_", "nearly identical frames"), ("", "all aligned pairs (includes alignment error)")):
            log(f"  {what}: " + ", ".join(f"agreement F1 at IoU {t:g}: {summ[f'{tag}agreement_F1@{t:g}']:.3f}"
                                          for t in thrs))
    return {"pairs": rows, "summary": summ}


# ----------------------------------------------------------------------------------------------- review package
def suggestions(items, preds_by_source, thr_by_source, names, split, low=0.02, support_iou=0.3, max_rows=None) -> list:
    """Places where the labels of a split may be wrong, suggested by several detectors (sources) at their own
    F1-best confidences (chosen on validation):
      MISSING      a kept detection with no label near it (background error)
      GRANULARITY  a kept detection that holds labelled boxes or lies inside one (gt_ids: those labels)
      CLASS        a kept detection on a label of the other class (IoU >= 0.5)
      UNSUPPORTED  a label that no source supports: no detection of its class with IoU >= support_iou scores
                   >= low (at any threshold)
    Suggestions of different sources for the same place are merged. Rows are dicts with CSV_FIELDS (decision,
    new_class and note empty), ordered by image; max_rows keeps the strongest ones."""
    by_key = {}
    srcs = list(preds_by_source)
    for it in items:
        s = it["stem"]
        gb, gc = _gt(it)
        for src in srcs:
            P = preds_by_source[src].get(s, [])
            t = thr_by_source[src]
            types, _ = det_types([it], {s: P}, t, max_det=10 ** 6)
            for k, ty in types[s].items():
                c, sc, b = P[k]
                c = int(c)
                if ty in ("bg", "bg_empty"):
                    kind, ids = "MISSING", []
                elif ty in ("gran_holds", "gran_inside"):
                    iou, ioa_d, ioa_g = (x[0] for x in iou_mat([b], gb))
                    ids = [int(j) for j in np.where((gc == c) & (iou >= 0.05) & ((ioa_g >= 0.7) | (ioa_d >= 0.7)))[0]]
                    kind = "GRANULARITY"
                elif ty == "cls":
                    iou = iou_mat([b], gb)[0][0]
                    ids = [int(j) for j in np.where((gc != c) & (iou >= 0.5))[0]]
                    kind = "CLASS"
                else:
                    continue
                _add_suggestion(by_key, s, kind, c, b, ids, src, float(sc))
        for j, (c, *b) in enumerate(it["boxes"]):
            best = 0.0
            for src in srcs:
                P = [p for p in preds_by_source[src].get(s, []) if int(p[0]) == int(c)]
                if P:
                    iou = iou_mat([p[2] for p in P], [b])[0][:, 0]
                    sc = np.array([p[1] for p in P])[iou >= support_iou]
                    best = max(best, float(sc.max()) if sc.size else 0.0)
            if best < low:
                _add_suggestion(by_key, s, "UNSUPPORTED", int(c), b, [j], "+".join(srcs), 1.0 - best)
    rows = [r for v in by_key.values() for r in v]
    if max_rows is not None and len(rows) > max_rows:
        rows = sorted(rows, key=lambda r: -r["score"])[:max_rows]
    order = {it["stem"]: i for i, it in enumerate(items)}
    rows.sort(key=lambda r: (order[r["image"]], KINDS.index(r["kind"]), -r["score"]))
    gt_of = {it["stem"]: it["boxes"] for it in items}
    out = []
    for n, r in enumerate(rows, 1):
        G = gt_of[r["image"]]
        out.append({"id": f"{split}-{n:04d}", "split": split, "image": r["image"], "kind": r["kind"],
                    "class": names[r["cls"]], **{k: round(float(v), 1) for k, v in zip(("x1", "y1", "x2", "y2"), r["box"])},
                    "gt_ids": ";".join(str(j) for j in r["gt_ids"]),
                    "gt_boxes": json.dumps([[int(G[j][0])] + [round(float(v), 1) for v in G[j][1:5]] for j in r["gt_ids"]]),
                    "sources": "+".join(sorted(r["sources"])), "score": round(r["score"], 4),
                    "decision": "", "new_class": "", "note": ""})
    return out


def _add_suggestion(by_key, stem, kind, c, b, ids, src, score):
    """Merge a suggestion into an existing one of the same image, kind, class and labels with IoU >= 0.7."""
    rows = by_key.setdefault(stem, [])
    for r in rows:
        if r["kind"] == kind and r["cls"] == c and sorted(r["gt_ids"]) == sorted(ids) and yc._iou(r["box"], b) >= 0.7:
            r["sources"].add(src)
            if score > r["score"]:
                r["score"], r["box"] = score, [float(v) for v in b]
            return
    rows.append({"image": stem, "kind": kind, "cls": c, "box": [float(v) for v in b], "gt_ids": list(ids),
                 "sources": {src}, "score": score})


def audit_rows(items, exclude, n, split, seed=0, start=1) -> list:
    """n random images with no suggestion (AUDIT rows): the reviewer checks the whole image against the rules. They
    estimate how many label errors the detectors cannot point at."""
    pool = sorted(it["stem"] for it in items if it["stem"] not in set(exclude))
    rng = np.random.default_rng(seed)
    pick = sorted(rng.choice(len(pool), size=min(n, len(pool)), replace=False).tolist()) if pool else []
    return [{"id": f"{split}-A{k:03d}", "split": split, "image": pool[i], "kind": "AUDIT", "class": "", "x1": "",
             "y1": "", "x2": "", "y2": "", "gt_ids": "", "gt_boxes": "[]", "sources": "random", "score": "",
             "decision": "", "new_class": "", "note": ""} for k, i in enumerate(pick, start)]


GREEN, ORANGE, GREY = (60, 170, 60), (0, 140, 255), (60, 60, 60)


def review_tile(img, row, boxes, names, side=360):
    """One review picture (BGR): left, the whole image with every label (thin green, numbered) and the place in
    question; right, a close-up of the place: the labels in question thick green, the suggested box thick orange.
    The detector and its score are not shown."""
    import cv2
    H, W = img.shape[:2]
    ids = [int(j) for j in str(row["gt_ids"]).split(";") if j != ""]
    sug = [float(row[k]) for k in ("x1", "y1", "x2", "y2")] if row["kind"] not in ("AUDIT", "UNSUPPORTED") else None
    focus = [boxes[j][1:5] for j in ids] + ([sug] if sug else [])
    if focus:
        u = union_box(focus)
        cx, cy = (u[0] + u[2]) / 2, (u[1] + u[3]) / 2
        half = max(u[2] - u[0], u[3] - u[1]) * 0.8 + 40
        half = min(max(half, 90.0), max(W, H) / 2)
        crop = [int(max(0, cx - half)), int(max(0, cy - half)), int(min(W, cx + half)), int(min(H, cy + half))]
    else:
        crop = [0, 0, W, H]

    def draw(canvas, sx, sy, ox, oy, thick, scale):
        tags = []
        for j, (c, *b) in enumerate(boxes):
            p1 = (int((b[0] - ox) * sx), int((b[1] - oy) * sy))
            p2 = (int((b[2] - ox) * sx), int((b[3] - oy) * sy))
            hot = j in ids
            cv2.rectangle(canvas, p1, p2, GREEN, thick if hot else 1)
            tags.append((f"{j}{str(names.get(int(c), c))[0]}", p1, hot))
        for text, p1, hot in tags:    # label numbers last, white on green, so boxes never hide them
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
            x = min(max(p1[0], 0), canvas.shape[1] - tw - 4)
            y = min(max(p1[1], th + 4), canvas.shape[0] - 2)
            cv2.rectangle(canvas, (x, y - th - 4), (x + tw + 4, y), (30, 110, 30) if hot else GREEN, -1)
            cv2.putText(canvas, text, (x + 2, y - 3), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
        if sug:
            cv2.rectangle(canvas, (int((sug[0] - ox) * sx), int((sug[1] - oy) * sy)),
                          (int((sug[2] - ox) * sx), int((sug[3] - oy) * sy)), ORANGE, thick)

    full = cv2.resize(img, (side, int(side * H / W)), interpolation=cv2.INTER_AREA)
    s = side / W
    draw(full, s, s, 0, 0, 2, 0.42)
    if focus:
        cv2.rectangle(full, (int(crop[0] * s), int(crop[1] * s)), (int(crop[2] * s), int(crop[3] * s)), GREY, 1)
    cw, ch = crop[2] - crop[0], crop[3] - crop[1]
    zs = side / max(cw, ch)
    zoom = cv2.resize(img[crop[1]:crop[3], crop[0]:crop[2]], (max(int(cw * zs), 1), max(int(ch * zs), 1)),
                      interpolation=cv2.INTER_CUBIC)
    draw(zoom, zs, zs, crop[0], crop[1], 3, 0.55)
    h = max(full.shape[0], zoom.shape[0])
    pad = lambda a: np.vstack([a, np.full((h - a.shape[0], a.shape[1], 3), 255, np.uint8)])
    return np.hstack([pad(full), np.full((h, 8, 3), 255, np.uint8), pad(zoom)])


def write_csv(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def write_review(rows, items, names, out_dir, title, quality=80, filename="decisions.csv") -> Path:
    """The review package of one split: out_dir/tiles/<id>.jpg, out_dir/suggestions.csv and out_dir/review.html (open
    it in a browser: one card per row, buttons and keys to answer, answers kept in the browser, a button that
    saves the answers as `filename`). Returns the HTML path."""
    import cv2
    out_dir = Path(out_dir)
    (out_dir / "tiles").mkdir(parents=True, exist_ok=True)
    by_stem = {it["stem"]: it for it in items}
    for r in rows:
        p = out_dir / "tiles" / f"{r['id']}.jpg"
        if p.exists():
            continue
        it = by_stem[r["image"]]
        img = cv2.imread(it["file"])
        cv2.imwrite(str(p), review_tile(img, r, it["boxes"], names), [cv2.IMWRITE_JPEG_QUALITY, quality])
    write_csv(rows, out_dir / "suggestions.csv")
    page = out_dir / "review.html"
    page.write_text(review_html(rows, names, title, filename))
    return page


QUESTIONS = {
    "MISSING": ("Is there clear road damage in the ORANGE box that has no green label?",
                [("add", "Yes: add the orange box"), ("no", "No"), ("unsure", "Unsure")]),
    "GRANULARITY": ("Which boxing follows the rules better: the GREEN label(s) or the ORANGE box?",
                    [("replace", "Orange: replace the thick green box(es)"), ("keep", "Green: keep the labels"),
                     ("unsure", "Unsure")]),
    "UNSUPPORTED": ("Is the THICK GREEN label real road damage of the class written on it?",
                    [("keep", "Yes: keep it"), ("remove", "No damage: remove it"),
                     ("relabel", "Damage of the other class"), ("unsure", "Unsure")]),
    "CLASS": ("The THICK GREEN label says one class; is the damage in it of the class written in the question?",
              [("change", "Yes: change the class"), ("keep", "No: keep the label"), ("unsure", "Unsure")]),
    "AUDIT": ("Random check: is ALL the damage in this image labelled, and labelled by the rules?",
              [("ok", "Yes, all correct"), ("errors", "No, there are errors (write a note)"), ("unsure", "Unsure")]),
}


def review_html(rows, names, title, filename="decisions.csv") -> str:
    """A self-contained HTML page for the review (no internet needed)."""
    data = [{k: r[k] for k in ("id", "image", "kind", "class", "gt_ids")} for r in rows]
    cls_names = list(names.values())
    rules = "".join(f"<li><b>{k}</b> {html.escape(v)}</li>" for k, v in REVIEW_RULES)
    q = {k: {"q": v[0], "a": v[1]} for k, v in QUESTIONS.items()}
    js_data = json.dumps(data).replace("<", "\\u003c")
    js_q = json.dumps(q).replace("<", "\\u003c")
    js_cls = json.dumps(cls_names).replace("<", "\\u003c")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title>
<style>
:root{{--ink:#191919;--ink2:#555;--bg:#fafaf7;--card:#fff;--line:#e3e1da;--acc:#257de0;--ok:#2e8b57;--warn:#c0392b}}
*{{box-sizing:border-box}} body{{margin:0;font:15px/1.45 system-ui,sans-serif;color:var(--ink);background:var(--bg)}}
header{{position:sticky;top:0;background:var(--bg);border-bottom:1px solid var(--line);padding:10px 16px;z-index:2}}
h1{{font-size:18px;margin:0 0 4px}} .bar{{display:flex;gap:12px;flex-wrap:wrap;align-items:center}}
main{{max-width:900px;margin:0 auto;padding:16px}} details{{margin:8px 0 16px}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px;margin:0 0 16px}}
.card.cur{{outline:3px solid var(--acc)}} .card img{{width:100%;height:auto;display:block;border-radius:4px}}
.meta{{color:var(--ink2);font-size:13px}} .q{{font-weight:600;margin:8px 0}}
button{{font:inherit;padding:6px 12px;margin:2px 4px 2px 0;border:1px solid var(--line);border-radius:6px;background:#fff;cursor:pointer}}
button.on{{background:var(--acc);color:#fff;border-color:var(--acc)}} input[type=text]{{width:100%;padding:6px;margin-top:6px;font:inherit}}
select{{font:inherit;padding:4px}} .done{{color:var(--ok)}} .key{{font-family:monospace;color:var(--ink2)}}
</style></head><body>
<header><h1>{html.escape(title)}</h1><div class="bar">
<span id="prog"></span><button id="save">Save {html.escape(filename)}</button>
<label><input type="checkbox" id="todo"> show only unanswered</label>
<span class="key">keys: 1 2 3 4 answer, j / k next / previous</span></div></header>
<main>
<details open><summary><b>How to review</b> (read once)</summary>
<p>Left: the whole photo with every label (green; its number and c = crack or p = pothole) and a grey frame around the place in
question. Right: a close-up. Thick green = the label(s) in question; orange = another possible box. Decide only by the
photo and these rules, never by what you expect a detector to do:</p><ol style="list-style:none;padding-left:0">{rules}</ol>
<p>Your answers stay in this browser (even if you close it). When you are done, press <b>Save {html.escape(filename)}</b> and
upload that file as the notebook explains.</p></details>
<div id="cards"></div></main>
<script>
const ROWS={js_data};
const Q={js_q};
const CLASSES={js_cls};
const KEY="clear-review:"+document.title+":"+ROWS.length;
let ans={{}}; try{{ans=JSON.parse(localStorage.getItem(KEY)||"{{}}")}}catch(e){{ans={{}}}}
function store(){{try{{localStorage.setItem(KEY,JSON.stringify(ans))}}catch(e){{}}; prog()}}
function prog(){{const n=ROWS.filter(r=>ans[r.id]&&ans[r.id].decision).length;
 document.getElementById("prog").textContent=n+" of "+ROWS.length+" answered"}}
const box=document.getElementById("cards"); let cur=0;
function el(t,a,txt){{const e=document.createElement(t); if(a) for(const k in a) e.setAttribute(k,a[k]); if(txt!==undefined) e.textContent=txt; return e}}
ROWS.forEach((r,i)=>{{
 const c=el("div",{{class:"card",id:"c"+i}}); const a=ans[r.id]||{{}};
 c.appendChild(el("div",{{class:"meta"}},r.id+"  ·  image "+r.image+"  ·  "+r.kind+(r.gt_ids?"  ·  label(s) "+r.gt_ids.split(";").join(", "):"")));
 c.appendChild(el("img",{{src:"tiles/"+r.id+".jpg",loading:"lazy",alt:r.kind+" "+r.image}}));
 let qt=Q[r.kind].q; if(r.kind==="CLASS"||r.kind==="MISSING") qt+="  (detector class: "+r.class+")";
 c.appendChild(el("div",{{class:"q"}},qt));
 const btns=el("div");
 Q[r.kind].a.forEach(([v,label],k)=>{{const b=el("button",{{"data-v":v}},(k+1)+"  "+label);
  if(a.decision===v) b.classList.add("on"); b.onclick=()=>choose(i,v); btns.appendChild(b)}});
 c.appendChild(btns);
 if(r.kind==="MISSING"||r.kind==="UNSUPPORTED"){{
  const s=el("select"); s.appendChild(el("option",{{value:""}},r.kind==="MISSING"?"class to add: "+r.class:"new class for 'other class'"));
  CLASSES.forEach(n=>{{const o=el("option",{{value:n}},n); if(a.new_class===n) o.selected=true; s.appendChild(o)}});
  s.onchange=()=>{{ans[r.id]=Object.assign(ans[r.id]||{{}},{{new_class:s.value}}); store()}}; c.appendChild(s)}}
 const note=el("input",{{type:"text",placeholder:"note (optional)",value:a.note||""}});
 note.onchange=()=>{{ans[r.id]=Object.assign(ans[r.id]||{{}},{{note:note.value}}); store()}}; c.appendChild(note);
 c.onclick=()=>focusCard(i,false); box.appendChild(c)}});
function choose(i,v){{const r=ROWS[i]; ans[r.id]=Object.assign(ans[r.id]||{{}},{{decision:v}}); store();
 document.querySelectorAll("#c"+i+" button").forEach(b=>b.classList.toggle("on",b.dataset.v===v));
 if(i+1<ROWS.length) focusCard(next(i),true)}}
function next(i){{for(let k=i+1;k<ROWS.length;k++) if(!document.getElementById("c"+k).hidden) return k; return i}}
function prev(i){{for(let k=i-1;k>=0;k--) if(!document.getElementById("c"+k).hidden) return k; return i}}
function focusCard(i,scroll){{document.querySelectorAll(".card.cur").forEach(c=>c.classList.remove("cur")); cur=i;
 const c=document.getElementById("c"+i); c.classList.add("cur"); if(scroll) c.scrollIntoView({{behavior:"smooth",block:"center"}})}}
document.addEventListener("keydown",e=>{{if(e.target.tagName==="INPUT"||e.target.tagName==="SELECT") return;
 if(e.key==="j"){{focusCard(next(cur),true)}} else if(e.key==="k"){{focusCard(prev(cur),true)}}
 else if(/^[1-4]$/.test(e.key)){{const a=Q[ROWS[cur].kind].a[+e.key-1]; if(a) choose(cur,a[0])}}}});
document.getElementById("todo").onchange=e=>{{ROWS.forEach((r,i)=>{{document.getElementById("c"+i).hidden=
 e.target.checked&&!!(ans[r.id]&&ans[r.id].decision)}})}};
function cell(v){{v=String(v==null?"":v); if(/^[=+@-]/.test(v)) v="'"+v; return /[",\\n]/.test(v)?'"'+v.replace(/"/g,'""')+'"':v}}
document.getElementById("save").onclick=()=>{{const lines=["id,decision,new_class,note"];
 ROWS.forEach(r=>{{const a=ans[r.id]||{{}}; lines.push([r.id,a.decision||"",a.new_class||"",a.note||""].map(cell).join(","))}});
 const blob=new Blob([lines.join("\\n")+"\\n"],{{type:"text/csv"}}); const u=URL.createObjectURL(blob);
 const l=document.createElement("a"); l.href=u; l.download={json.dumps(filename)}; document.body.appendChild(l); l.click(); l.remove();
 setTimeout(()=>URL.revokeObjectURL(u),1000)}};
prog(); if(ROWS.length) focusCard(0,false);
</script></body></html>
"""


# ----------------------------------------------------------------------------------------------- decisions
def read_decisions(path, suggestions_rows) -> tuple:
    """The reviewer's answers (decisions.csv from the page: id, decision, new_class, note; or a filled-in
    suggestions.csv) joined to the suggestion rows by id. Returns (rows with decisions, problems)."""
    by_id = {r["id"]: dict(r) for r in suggestions_rows}
    problems = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for k, d in enumerate(csv.DictReader(f), 2):
            i = (d.get("id") or "").strip()
            if i not in by_id:
                if i:
                    problems.append(f"line {k}: unknown id {i!r}")
                continue
            dec = (d.get("decision") or "").strip().lower()
            if dec and dec not in DECISIONS[by_id[i]["kind"]]:
                problems.append(f"line {k}: {i}: {dec!r} is not an answer for {by_id[i]['kind']} "
                                f"(use one of {', '.join(DECISIONS[by_id[i]['kind']])})")
                dec = ""
            by_id[i].update(decision=dec, new_class=(d.get("new_class") or "").strip(), note=(d.get("note") or "").strip())
    return list(by_id.values()), problems


def apply_decisions(items, rows, names) -> tuple:
    """Corrected copies of the items. add: the suggested box (class new_class, else the suggested class) is added;
    replace: the labels in gt_ids are removed and the suggested box is added; remove: the label is removed;
    relabel: the label gets new_class (else the other class, with 2 classes); change: the label gets the suggested
    class. Every row is checked against the labels it names (same class and box within 1.5 px), so a decision is never
    applied to other labels than the ones the reviewer saw. Added boxes that repeat one another (same class,
    IoU >= 0.7) are added once. Returns (new items, change log rows, problems)."""
    ids = {n: c for c, n in names.items()}
    by_stem = {it["stem"]: it for it in items}
    drop, recls, add = {}, {}, {}
    log, problems = [], []
    for r in rows:
        dec = r.get("decision", "")
        if dec not in CHANGES:
            continue
        it = by_stem.get(r["image"])
        if it is None:
            problems.append(f"{r['id']}: image {r['image']} is not in this split")
            continue
        gids = [int(j) for j in str(r.get("gt_ids", "")).split(";") if j != ""]
        want = json.loads(r.get("gt_boxes") or "[]")
        ok = len(want) == len(gids) and all(
            j < len(it["boxes"]) and int(it["boxes"][j][0]) == int(w[0]) and
            max(abs(float(a) - float(b)) for a, b in zip(it["boxes"][j][1:5], w[1:5])) <= 1.5
            for j, w in zip(gids, want))
        if not ok:
            problems.append(f"{r['id']}: the labels of {r['image']} are not the ones that were reviewed; not applied")
            continue
        new_name = r.get("new_class") or ""
        if new_name and new_name not in ids:
            problems.append(f"{r['id']}: unknown class {new_name!r}; not applied")
            continue
        s = r["image"]
        box = [float(r[k]) for k in ("x1", "y1", "x2", "y2")] if r["kind"] in ("MISSING", "GRANULARITY") else None
        if dec in ("add", "replace"):
            c = ids[new_name] if (new_name and dec == "add") else ids[r["class"]]
            add.setdefault(s, []).append((c, *box))
            if dec == "replace":
                drop.setdefault(s, set()).update(gids)
        elif dec == "remove":
            drop.setdefault(s, set()).update(gids)
        elif dec == "relabel":
            for j in gids:
                old = int(it["boxes"][j][0])
                other = [c for c in names if c != old]
                if not new_name and len(other) != 1:
                    problems.append(f"{r['id']}: relabel needs new_class; not applied")
                    continue
                recls.setdefault(s, {})[j] = ids[new_name] if new_name else other[0]
        elif dec == "change":
            for j in gids:
                recls.setdefault(s, {})[j] = ids[r["class"]]
        log.append({"id": r["id"], "image": s, "kind": r["kind"], "decision": dec, "labels": r.get("gt_ids", ""),
                    "class": new_name or r["class"], "box": box, "note": r.get("note", "")})
    out = []
    for it in items:
        s = it["stem"]
        boxes = []
        for j, (c, *b) in enumerate(it["boxes"]):
            if j in drop.get(s, set()):
                continue
            boxes.append((int(recls.get(s, {}).get(j, c)), *b))
        for c, *b in add.get(s, []):
            if any(int(c) == int(o[0]) and yc._iou(b, o[1:5]) >= 0.7 for o in boxes):
                continue
            boxes.append((int(c), *b))
        out.append({**it, "boxes": boxes})
    return out, log, problems


def change_summary(old, new) -> dict:
    n_old, n_new = sum(len(i["boxes"]) for i in old), sum(len(i["boxes"]) for i in new)
    changed = sum(1 for a, b in zip(old, new) if [tuple(x) for x in a["boxes"]] != [tuple(x) for x in b["boxes"]])
    return {"images": len(old), "images_changed": changed, "boxes_before": n_old, "boxes_after": n_new}


def write_split(items, out_dir, names=None) -> Path:
    """A split as Ultralytics expects it: out_dir/images (hard links to the images, or copies) and out_dir/labels
    (YOLO text files from the items' boxes). Returns out_dir/images."""
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "images").mkdir(parents=True)
    (out_dir / "labels").mkdir(parents=True)
    for it in items:
        src = Path(it["file"])
        dst = out_dir / "images" / src.name
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)
        W, H = it["W"], it["H"]
        (out_dir / "labels" / f"{src.stem}.txt").write_text("".join(
            f"{int(c)} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}\n"
            for c, x1, y1, x2, y2 in it["boxes"]))
    return out_dir / "images"


# ----------------------------------------------------------------------------------------------- evaluation
def evaluate_on(items, preds, names, small_px2, t, label="") -> dict:
    """Every metric of one setting on one label set (items) at confidence t (chosen on validation, or carried over):
    pycocotools AP50 / AP75 / AP50-95 / AR100 overall and on small objects (relative area), per class; P / R / F1 at t;
    recall of small labels at t; and the granularity-tolerant P / R / F1 at t."""
    m = yc.coco_size_metrics(items, preds, names)
    dt, gt = yc.match(items, preds)
    a = yc.at_threshold(dt, gt, t, names)
    tol = tolerant_scores(tolerant_counts(items, preds, t, small_px2=small_px2))
    c, r = m["coco"]["all"], m["relative"]["small"]
    row = {"labels": label, "AP50": c["AP50"], "AP75": c["AP75"], "AP50-95": c["AP"], "AR100": c["AR100"],
           "AP50 small": r["AP50"], "AP50-95 small": r["AP"], "AR100 small": r["AR100"],
           "conf": t, "P": a["P"], "R": a["R"], "F1": a["F1"], "R small": a["recall_relative_small"],
           "tolerant P": tol["P"], "tolerant R": tol["R"], "tolerant F1": tol["F1"], "tolerant R small": tol["R small"]}
    for n in names.values():
        row[f"AP50 {n}"] = c["per_class"].get(n, {}).get("AP50")
    return row


def f1_threshold(items, preds) -> float:
    d, g = yc.match(items, preds)
    return yc.best_f1_threshold(d, len(g))[0]


# ----------------------------------------------------------------------------------------------- final training
def trainval_yaml(base_yaml, out_yaml, val_images=None) -> Path:
    """An Ultralytics data.yaml whose training split is train + validation (val_images: a corrected copy of the
    validation images, from write_split; default the base data's). Validation and test are kept as they are (the
    validation numbers Ultralytics prints for such a run are on seen images and mean nothing)."""
    import yaml
    base_yaml = Path(base_yaml)
    d = yaml.safe_load(open(base_yaml))
    root = Path(d.get("path") or base_yaml.parent)
    if not root.is_absolute():
        root = base_yaml.parent / root
    absd = lambda v: [str(root / x) if not Path(x).is_absolute() else str(x) for x in (v if isinstance(v, list) else [v])]
    val = [str(val_images)] if val_images else absd(d["val"])
    data = {"path": str(root), "train": absd(d["train"]) + val, "val": val[0], "names": d["names"]}
    if "test" in d:
        data["test"] = absd(d["test"])[0]
    out_yaml = Path(out_yaml)
    out_yaml.parent.mkdir(parents=True, exist_ok=True)
    out_yaml.write_text(yaml.safe_dump(data, sort_keys=False))
    return out_yaml


def fixed_epochs(train_done, default=100, minimum=30) -> int:
    """The number of epochs for a run that cannot be validated (train + validation): the epoch validation chose for
    the same detector trained on train only (its train_done.json), at least `minimum`."""
    e = (train_done or {}).get("best_epoch") or default
    return int(max(minimum, e))

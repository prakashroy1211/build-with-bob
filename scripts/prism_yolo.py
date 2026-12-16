#!/usr/bin/env python3
"""PRISM-YOLO: Perspective-aware Re-Scoring of Integrated Multi-view detections, for small road damage in
street-view images.

Used by kaggle/PRISM_YOLO_small_damage.ipynb, which carries this file, scripts/pgz_yolo.py, scripts/pf_yolo.py and
scripts/yolo_compare.py.

What the earlier experiments showed (RDD2022 India, 2 classes, Kaggle T4, one seed, test split, original pixels,
pycocotools; "small" = under 1 % of the image area)
  * Native resolution helps: YOLO26n at 736 px beat 640 px. A non-uniform warp (PF-YOLO) and a stride-4 head (P2)
    did not help.
  * Training on zoom crops (PGZ-YOLO) made the detector WORSE: test AP50 -3.9 points, small AP50 -8.2 points, both
    significant in a paired bootstrap.
  * Zoom inference and flip test-time augmentation HELP, and most on the plain model trained on full images:
    YOLO26n 736 px, glance 0.455 AP50 / 0.345 small AP50 -> perspective-guided zoom (2 windows) + flip
    0.480 / 0.366. Choosing the windows from the glance and the road prior gives the accuracy of all 9 windows with
    4 instead of 11 passes.
  * About 42 % of the missed small damage is found with the right class and box, but with a low score. The score,
    not the box, is the bottleneck.
  * The nano models of several YOLO families are within 1.5 points of each other: capacity has not been tried.

The method (no new layers inside the detectors; the new part is how their outputs are combined and scored)
  1. Members: M one-stage detectors trained on the full images only, at native resolution (here YOLO26n and
     YOLO26s at 736 px, optionally more).
  2. Views: every member looks at the whole image, at its mirror image and at K zoom windows. The windows are chosen
     ONCE per image, from the fused glance of all members (uncertain small detections plus the road prior, as in
     PGZ-YOLO), so all members look at the same places.
  3. Integration: all boxes of all members and views are grouped into clusters: same class, IoU > fuse_iou with the
     cluster's leader (its highest-scored box). Per cluster and per source (member x view) the best score and box are
     kept. The fused box is the score-weighted mean of the sources' boxes. A source "saw" a cluster if it is a
     whole-image view, or a zoom window that contains the (small) box. The coverage-aware score is
         heur = sum_s w_s * score_s / sum over the sources that saw the place of w_s.
  4. Perspective-aware re-scoring: a gradient-boosted tree model gives each cluster the probability that it is a
     true detection: matched to a ground-truth box of its class at IoU >= 0.5, one cluster per box, strongest first.
     Its features are:
       agreement    the score of every member in every view (missing when the view did not see the place); the
                    coverage-aware score; how many of the sources that saw the place found it; the spread of the
                    scores and of the boxes.
       perspective  where the box is, and how large it is compared with the damage of its class that the training
                    labels show at that image row (in street view, far damage is small and high in the image);
                    how common damage of that class is at that place (density of training boxes; road prior).
       context      overlap with stronger clusters of the same class (duplicates, fragments of one crack) and of the
                    other class (crack or pothole?), and how many and how strong the clusters of the image are.
     The re-scorer is fitted on the VALIDATION split. Validation numbers are out-of-fold (cross-fitting by image), and
     the test split is scored by the model fitted on the whole validation split. The test split is never used to fit
     or to choose anything.

Pieces
  PerspectivePrior                  what the training labels say about size and density at each image position
  image_sources, cluster_image      the views of one image and their clusters
  image_features, label_clusters    one row of features per cluster, and its training label
  build_split                       every image of a cached split (members' caches from pgz_yolo.predict_raw)
  cross_fit, fit_rescorer           the re-scorer (out-of-fold on validation, then fitted on all of it for test)
  run_setting, grid                 one inference setting end to end; the settings tried on validation
  evaluate_preds, summary_row       all metrics of a setting, in original image pixels
  PRISMDetector, pipeline_latency   the real pipeline (an image in, boxes out) and its time per image
"""
import hashlib
import itertools
import json
import time
from pathlib import Path

import numpy as np

try:   # in the notebook, the helper files sit next to this one
    import pf_yolo as pf
    import pgz_yolo as pgz
    import yolo_compare as yc
except ImportError:   # pragma: no cover
    from scripts import pf_yolo as pf
    from scripts import pgz_yolo as pgz
    from scripts import yolo_compare as yc

VIEWS = ("glance", "flip", "pgz", "all")
RESCORERS = ("none", "gbdt")
FEATURE_SETS = ("full", "no_persp", "no_agree", "no_context")
GBDT_DEFAULTS = {"max_iter": 200, "learning_rate": 0.06, "max_leaf_nodes": 31, "min_samples_leaf": 40,
                 "l2_regularization": 1.0}
PRISM_DEFAULTS = {"members": [], "views": "pgz", "K": 2, "w_zoom": 1.0, "lam": 0.5, "tau": 0.15, "cand_area": 0.02,
                  "cand_min": 0.02, "cand_cap": 0.5, "zoom_max_area": 0.03, "fuse_iou": 0.55, "border": 0.01,
                  "max_clusters": 150, "max_det": 300, "rescore": "gbdt", "features": "full", "small_weight": 1.0,
                  "small_area": 0.01, "folds": 5, "seed": 0, "gbdt": GBDT_DEFAULTS}
# what defines the clusters and their features (settings that differ only in the re-scorer share them)
CLUSTER_KEYS = ("members", "views", "K", "w_zoom", "lam", "tau", "cand_area", "cand_min", "cand_cap", "zoom_max_area",
                "fuse_iou", "border", "max_clusters", "small_area")
EMPTY6 = np.zeros((0, 6), np.float32)

BASE_COLS = ["cls", "heur", "log_area", "aspect"]
AGREE_COLS = ["max_s", "mean_seen", "frac_found", "n_found", "n_seen", "std_seen", "box_agree", "box_agree_min"]
PERSP_COLS = ["cx", "cy", "persp_z", "persp_resid", "dens", "dens_small", "prior"]
CONTEXT_COLS = ["rank", "rel_img_max", "img_n01", "img_max", "dup_iou", "dup_s", "contain", "other_iou", "other_s"]


def prism_cfg(cfg=None) -> dict:
    """A PRISM setting with every key filled in."""
    c = {**PRISM_DEFAULTS, **(cfg or {})}
    c["gbdt"] = {**GBDT_DEFAULTS, **(c.get("gbdt") or {})}
    c["members"] = list(c["members"])
    if not c["members"]:
        raise ValueError("a PRISM setting needs at least one member")
    if c["views"] not in VIEWS:
        raise ValueError(f"unknown views {c['views']!r}; choose from {VIEWS}")
    if c["rescore"] not in RESCORERS:
        raise ValueError(f"unknown rescore {c['rescore']!r}; choose from {RESCORERS}")
    if c["features"] not in FEATURE_SETS:
        raise ValueError(f"unknown features {c['features']!r}; choose from {FEATURE_SETS}")
    c["K"], c["folds"], c["seed"] = int(c["K"]), int(c["folds"]), int(c["seed"])
    return c


def cfg_key(cfg) -> str:
    return hashlib.sha1(json.dumps(prism_cfg(cfg), sort_keys=True).encode()).hexdigest()[:10]


def cluster_key(cfg) -> str:
    c = prism_cfg(cfg)
    return hashlib.sha1(json.dumps({k: c[k] for k in CLUSTER_KEYS}, sort_keys=True).encode()).hexdigest()[:10]


def describe(cfg) -> str:
    c = prism_cfg(cfg)
    v = {"glance": "glance", "flip": "glance + flip", "pgz": f"glance + flip + zoom (K={c['K']})",
         "all": "glance + flip + all windows"}[c["views"]]
    r = "coverage-aware fusion" if c["rescore"] == "none" else \
        "learned re-scoring" + ("" if c["features"] == "full" else f" ({c['features'].replace('_', ' ')})") + \
        (f", small x{c['small_weight']:g}" if c["small_weight"] != 1 else "")
    return f"{' + '.join(c['members'])} | {v} | {r}"


def _pgz_cfg(c) -> dict:
    keys = ("K", "w_zoom", "lam", "tau", "cand_area", "cand_min", "cand_cap", "zoom_max_area", "fuse_iou", "border",
            "max_det")
    return pgz.infer_cfg({"policy": "pgz", "flip": c["views"] != "glance", **{k: c[k] for k in keys}})


# ----------------------------------------------------------------------------------------------- perspective prior
class PerspectivePrior:
    """What the TRAINING labels say about damage at each image position (normalised coordinates), per class:
    the mean and spread of the log box area along the image row (cy), shrunk towards the class mean where a row has
    few boxes, and the log density of box centres (all boxes, and small boxes) on a grid, relative to uniform."""

    def __init__(self, rows, n_rows=12, grid=16, small_area=0.01, shrink=20.0):
        r = np.asarray(rows, float).reshape(-1, 5)
        self.n_rows, self.grid, self.small_area = n_rows, grid, small_area
        self.centers = (np.arange(n_rows) + 0.5) / n_rows
        self.mu, self.sd, self.dens, self.dens_small, self.n = {}, {}, {}, {}, {}
        for c in sorted(set(r[:, 0].astype(int))):
            rc = r[r[:, 0] == c]
            la = np.log(np.clip(rc[:, 3] * rc[:, 4], 1e-8, None))
            m0, s0 = float(la.mean()), float(la.std() + 1e-3)
            b = np.clip((rc[:, 2] * n_rows).astype(int), 0, n_rows - 1)
            mu, sd = np.full(n_rows, m0), np.full(n_rows, s0)
            for k in range(n_rows):
                x = la[b == k]
                if len(x):
                    a = len(x) / (len(x) + shrink)
                    mu[k] = a * x.mean() + (1 - a) * m0
                    sd[k] = np.sqrt(a * x.var() + (1 - a) * s0 ** 2) + 0.05
            self.mu[c], self.sd[c], self.n[c] = mu, sd, len(rc)
            self.dens[c] = self._density(rc[:, 1], rc[:, 2])
            s = rc[rc[:, 3] * rc[:, 4] < small_area]
            self.dens_small[c] = self._density(s[:, 1], s[:, 2])

    def _density(self, x, y) -> np.ndarray:
        g = self.grid
        h, _, _ = np.histogram2d(np.clip(y, 0, 1 - 1e-9), np.clip(x, 0, 1 - 1e-9), bins=g, range=[[0, 1], [0, 1]])
        p = np.pad(h, 1, mode="edge")
        s = sum(p[i:i + g, j:j + g] for i in range(3) for j in range(3)) / 9.0 + 0.5
        return np.log(s / s.sum() * g * g)

    def features(self, cls, cx, cy, log_area) -> tuple:
        """(persp_z, persp_resid, dens, dens_small) for boxes of classes cls at normalised centres (cx, cy)."""
        cls = np.asarray(cls, int)
        z, res, d, ds = (np.full(len(cls), np.nan) for _ in range(4))
        gx = np.clip((np.asarray(cx) * self.grid).astype(int), 0, self.grid - 1)
        gy = np.clip((np.asarray(cy) * self.grid).astype(int), 0, self.grid - 1)
        for c in np.unique(cls):
            if c not in self.mu:
                continue
            m = cls == c
            mu = np.interp(cy[m], self.centers, self.mu[c])
            sd = np.interp(cy[m], self.centers, self.sd[c])
            res[m] = log_area[m] - mu
            z[m] = res[m] / sd
            d[m] = self.dens[c][gy[m], gx[m]]
            ds[m] = self.dens_small[c][gy[m], gx[m]]
        return z, res, d, ds

    def summary(self) -> dict:
        return {int(c): {"boxes": int(self.n[c]), "row_centres": self.centers.round(3).tolist(),
                         "mean_log_area": self.mu[c].round(3).tolist(), "sd_log_area": self.sd[c].round(3).tolist()}
                for c in self.mu}


# ----------------------------------------------------------------------------------------------- views and clusters
def _sources(gs, fs, zs, sel, W, H, windows, c) -> list:
    """The fusion sources of one image: [(dets (n, 6), member, view 'g'|'f'|'z', weight, window px or None)].
    gs / fs: per member, the glance / flipped-glance boxes; zs: per member, {window index: boxes in image pixels}."""
    wp = pgz.windows_px(windows, W, H)
    src = []
    for m, g in enumerate(gs):
        src.append((g, m, "g", 1.0, None))
        if c["views"] != "glance":
            src.append((fs[m], m, "f", 1.0, None))
        for j in sel:
            d = np.asarray(zs[m][j], np.float32).reshape(-1, 6)
            d = d[(d[:, 4] - d[:, 2]) * (d[:, 5] - d[:, 3]) <= c["zoom_max_area"] * W * H]
            src.append((d, m, "z", c["w_zoom"], tuple(int(v) for v in wp[j])))
    return src


def choose_windows(gs, W, H, windows, prior, c) -> list:
    """The zoom windows of one image, chosen once from the fused glance of all members."""
    if c["views"] == "all":
        return list(range(len(windows)))
    if c["views"] != "pgz":
        return []
    if len(gs) == 1:
        g = gs[0]
    else:   # the members' glances fused into one (mean score over the members)
        cl = cluster_image([(x, m, "g", 1.0, None) for m, x in enumerate(gs)], W, H, c["fuse_iou"],
                           c["zoom_max_area"], c["border"], c["max_det"])
        g = np.c_[cl["cls"], cl["heur"], cl["box"]]
    return pgz.select_windows(g, W, H, windows, prior, _pgz_cfg(c))


def image_sources(pers, i, W, H, windows, prior, c) -> tuple:
    """The sources of image i of a cached split (pers: per member, pgz_yolo.per_image of its cache), and the windows."""
    gs = [p["g"][i] for p in pers]
    if c["views"] != "glance" and not all(p["has_flip"] for p in pers):
        raise ValueError("a member's cache has no flipped glance; pgz_yolo.predict_raw(..., flip=True)")
    fs = [p["f"][i] for p in pers] if c["views"] != "glance" else None
    sel = choose_windows(gs, W, H, windows, prior, c)
    zs = [{j: p["w"][i][j] for j in sel} for p in pers]
    return _sources(gs, fs, zs, sel, W, H, windows, c), sel


def _pair_iou(a, b) -> np.ndarray:
    """Element-wise IoU of two (..., 4) box arrays."""
    ix = np.clip(np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0]), 0, None)
    iy = np.clip(np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1]), 0, None)
    inter = ix * iy
    u = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1]) + (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1]) - inter
    return np.where(u > 0, inter / np.maximum(u, 1e-12), 0.0)


def cluster_image(src, W, H, fuse_iou=0.55, zoom_max_area=0.03, border=0.01, max_clusters=None,
                  fuse_iou_small=None, small_area=0.01) -> dict:
    """Clusters of one image, strongest (coverage-aware score) first:
    cls (k,), box (k, 4) fused, S (k, ns) best score of each source (0 = not found), seen (k, ns) whether the source
    looked at that place, iou (k, ns) IoU of each source's best box with the fused box (nan = not found), heur (k,).
    fuse_iou_small (scale-adaptive consensus, STRATA-YOLO): a leader box of at most small_area of the image collects
    the boxes with IoU > fuse_iou_small instead of fuse_iou (None: one threshold for every size, as in PRISM)."""
    ns = len(src)
    wts = np.array([float(s[3]) for s in src])
    parts = [np.c_[np.full(len(d), s), np.asarray(d, float).reshape(-1, 6)] for s, (d, *_) in enumerate(src) if len(d)]
    if not parts:
        z = np.zeros((0, ns))
        return {"cls": np.zeros(0, int), "box": np.zeros((0, 4)), "S": z, "seen": z.astype(bool), "iou": z,
                "heur": np.zeros(0)}
    A = np.concatenate(parts)
    A = A[np.argsort(-A[:, 2], kind="stable")]
    cls_l, box_l, S_l, B_l = [], [], [], []
    for c in np.unique(A[:, 1]):
        B = A[A[:, 1] == c]
        n = len(B)
        iou = pf._iou_matrix(B[:, 3:7], B[:, 3:7])
        lead = np.full(n, -1)
        thr = np.full(n, float(fuse_iou))
        if fuse_iou_small is not None:  # small leaders: the members' boxes of small damage agree less
            thr[(B[:, 5] - B[:, 3]) * (B[:, 6] - B[:, 4]) <= small_area * W * H] = float(fuse_iou_small)
        for i in range(n):              # greedy leader clustering, strongest box first
            if lead[i] >= 0:
                continue
            m = (lead < 0) & (iou[i] > thr[i])
            m[i] = True
            lead[m] = i
        _, cid = np.unique(lead, return_inverse=True)
        cid = cid.reshape(-1)
        k = int(cid.max()) + 1
        si = B[:, 0].astype(int)
        _, first = np.unique(cid * ns + si, return_index=True)   # the best box of each source in each cluster
        S, BB = np.zeros((k, ns)), np.zeros((k, ns, 4))
        S[cid[first], si[first]] = B[first, 2]
        BB[cid[first], si[first]] = B[first, 3:7]
        ww = S * wts
        cls_l.append(np.full(k, int(c)))
        box_l.append((ww[:, :, None] * BB).sum(1) / np.maximum(ww.sum(1, keepdims=True), 1e-12))
        S_l.append(S)
        B_l.append(BB)
    cls, box, S, BB = np.concatenate(cls_l), np.concatenate(box_l), np.concatenate(S_l), np.concatenate(B_l)
    small = (box[:, 2] - box[:, 0]) * (box[:, 3] - box[:, 1]) <= zoom_max_area * W * H
    seen = S > 0
    for s, (_, _, _, _, win) in enumerate(src):
        if win is None:
            seen[:, s] = True
        else:
            seen[:, s] |= small & pgz._inside(box, win, W, H, border * max(win[2] - win[0], win[3] - win[1]))
    heur = (S * wts).sum(1) / np.maximum((seen * wts).sum(1), 1e-12)
    iou = np.where(S > 0, _pair_iou(BB, box[:, None, :]), np.nan)
    o = np.argsort(-heur, kind="stable")[:max_clusters]
    return {"cls": cls[o], "box": box[o], "S": S[o], "seen": seen[o], "iou": iou[o], "heur": heur[o]}


# ----------------------------------------------------------------------------------------------- features and labels
def feature_names(n_members) -> list:
    per = [f"m{m}_{v}" for m in range(n_members) for v in ("g", "f", "z", "n")]
    return BASE_COLS + AGREE_COLS + per + PERSP_COLS + CONTEXT_COLS


def feature_columns(names, features="full") -> list:
    """Indices of the columns a feature set uses."""
    drop = {"full": set(), "no_persp": set(PERSP_COLS), "no_context": set(CONTEXT_COLS),
            "no_agree": set(AGREE_COLS) | {n for n in names if n.startswith("m") and n[1:2].isdigit()}}[features]
    return [i for i, n in enumerate(names) if n not in drop]


def image_features(cl, src, n_members, W, H, persp, windows=None, prior=None) -> np.ndarray:
    """One row of features (see feature_names) per cluster of one image."""
    k, ns = len(cl["cls"]), len(src)
    F = np.full((k, len(feature_names(n_members))), np.nan, np.float32)
    if not k:
        return F
    S, seen, iou, heur, box, cls = cl["S"], cl["seen"], cl["iou"], cl["heur"], cl["box"], cl["cls"]
    found = S > 0
    w = np.maximum(box[:, 2] - box[:, 0], 1e-3)
    h = np.maximum(box[:, 3] - box[:, 1], 1e-3)
    cx, cy = (box[:, 0] + box[:, 2]) / 2 / W, (box[:, 1] + box[:, 3]) / 2 / H
    la = np.log(w * h / (W * H))
    cols = {"cls": cls, "heur": heur, "log_area": la, "aspect": np.log(w / h)}
    n_seen = seen.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        ss = np.where(seen, S, np.nan)
        cols.update({"max_s": S.max(1), "mean_seen": np.nanmean(ss, 1), "frac_found": found.sum(1) / n_seen,
                     "n_found": found.sum(1), "n_seen": n_seen, "std_seen": np.nanstd(ss, 1),
                     "box_agree": np.nanmean(iou, 1), "box_agree_min": np.nanmin(iou, 1)})
        mem = np.array([s[1] for s in src])
        view = np.array([s[2] for s in src])
        for m in range(n_members):
            for v in ("g", "f"):
                j = np.where((mem == m) & (view == v))[0]
                cols[f"m{m}_{v}"] = S[:, j[0]] if len(j) else np.full(k, np.nan)
            j = np.where((mem == m) & (view == "z"))[0]
            if len(j):
                zs = np.where(seen[:, j], S[:, j], -1.0).max(1)
                cols[f"m{m}_z"] = np.where(zs >= 0, zs, np.nan)
            else:
                cols[f"m{m}_z"] = np.full(k, np.nan)
            jm = np.where(mem == m)[0]
            cols[f"m{m}_n"] = found[:, jm].sum(1)
    z, res, d, ds = persp.features(cls, cx, cy, la)
    pr = np.zeros(k)
    if windows is not None and prior is not None:
        for wn, p in zip(pgz.windows_px(windows, W, H), prior):
            pr = np.where(pgz._inside(box, wn, W, H), np.maximum(pr, p), pr)
    cols.update({"cx": cx, "cy": cy, "persp_z": z, "persp_resid": res, "dens": d, "dens_small": ds, "prior": pr})
    # context: the other clusters of the image (clusters are sorted by heur, strongest first)
    M = pf._iou_matrix(box, box)
    ix = np.clip(np.minimum(box[:, None, 2], box[None, :, 2]) - np.maximum(box[:, None, 0], box[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(box[:, None, 3], box[None, :, 3]) - np.maximum(box[:, None, 1], box[None, :, 1]), 0, None)
    cont = ix * iy / (w * h)[:, None]                      # share of row's box inside column's box
    same = cls[:, None] == cls[None, :]
    stronger = np.tri(k, k, -1, bool)                        # column j is ranked above row i
    Ms = np.where(same & stronger, M, 0.0)
    dj = Ms.argmax(1)
    Mo = np.where(~same, M, 0.0)
    oj = Mo.argmax(1)
    top = max(float(heur.max()), 1e-9)
    cols.update({"rank": np.arange(k), "rel_img_max": heur / top, "img_n01": np.full(k, (heur > 0.1).sum()),
                 "img_max": np.full(k, top), "dup_iou": Ms.max(1), "dup_s": np.where(Ms.max(1) > 0, heur[dj], 0.0),
                 "contain": np.where(same & stronger, cont, 0.0).max(1), "other_iou": Mo.max(1),
                 "other_s": np.where(Mo.max(1) > 0, heur[oj], 0.0)})
    for i, n in enumerate(feature_names(n_members)):
        F[:, i] = cols[n]
    return F


def label_clusters(cls, box, gt, thr=0.5) -> tuple:
    """Training label of each cluster (clusters ordered strongest first): 1 if it takes a ground-truth box of its
    class at IoU >= thr that no stronger cluster took (as in COCO matching); also that IoU (0 if unmatched).
    gt: [(cls, x1, y1, x2, y2)] in pixels."""
    y, q = np.zeros(len(cls), np.int8), np.zeros(len(cls), np.float32)
    g = np.asarray(gt, float).reshape(-1, 5)
    if not len(g) or not len(cls):
        return y, q
    M = pf._iou_matrix(box, g[:, 1:5])
    M[np.asarray(cls)[:, None] != g[None, :, 0].astype(int)] = 0.0
    used = np.zeros(len(g), bool)
    for i in range(len(cls)):
        r = np.where(used, -1.0, M[i])
        j = int(np.argmax(r))
        if r[j] >= thr:
            used[j], y[i], q[i] = True, 1, r[j]
    return y, q


def build_split(raws, windows, prior, persp, cfg, items=None, log=None) -> dict:
    """Clusters and features of every image of a cached split. raws: per member (in cfg['members'] order) the
    cached predictions of that split (pgz_yolo.load_raw); items (with ground truth) give the labels."""
    c = prism_cfg(cfg)
    pers = [pgz.per_image(r) for r in raws]
    stems = raws[0]["stems"]
    for r in raws[1:]:
        if r["stems"] != stems:
            raise ValueError("the members' caches list different images; cache them from the same split")
    if items is not None and [it["stem"] for it in items] != stems:
        raise ValueError("the items and the cached predictions list different images")
    nm = len(raws)
    X, img, cls, box, heur, y, q, nwin = [], [], [], [], [], [], [], []
    t0 = time.time()
    for i, stem in enumerate(stems):
        W, H = raws[0]["W"][i], raws[0]["H"][i]
        src, sel = image_sources(pers, i, W, H, windows, prior, c)
        cl = cluster_image(src, W, H, c["fuse_iou"], c["zoom_max_area"], c["border"], c["max_clusters"])
        X.append(image_features(cl, src, nm, W, H, persp, windows, prior))
        k = len(cl["cls"])
        img.append(np.full(k, i))
        cls.append(cl["cls"])
        box.append(cl["box"])
        heur.append(cl["heur"])
        nwin.append(len(sel))
        if items is not None:
            a, b = label_clusters(cl["cls"], cl["box"], items[i]["boxes"])
            y.append(a)
            q.append(b)
    Wa, Ha = np.asarray(raws[0]["W"], float), np.asarray(raws[0]["H"], float)
    D = {"X": np.concatenate(X) if X else np.zeros((0, len(feature_names(nm))), np.float32),
         "names": feature_names(nm), "img": np.concatenate(img).astype(int) if img else np.zeros(0, int),
         "cls": np.concatenate(cls).astype(int) if cls else np.zeros(0, int),
         "box": np.concatenate(box) if box else np.zeros((0, 4)),
         "heur": np.concatenate(heur) if heur else np.zeros(0), "stems": stems,
         "y": np.concatenate(y) if items is not None and y else None,
         "iou": np.concatenate(q) if items is not None and q else None,
         "windows_per_image": float(np.mean(nwin)) if nwin else 0.0,
         "share_zoomed": float(np.mean(np.array(nwin) > 0)) if nwin else 0.0, "seconds": round(time.time() - t0, 1)}
    area = (D["box"][:, 2] - D["box"][:, 0]) * (D["box"][:, 3] - D["box"][:, 1])
    D["small"] = area < c["small_area"] * (Wa * Ha)[D["img"]] if len(area) else np.zeros(0, bool)
    if log:
        log(f"  {len(stems)} images, {len(D['heur'])} clusters ({len(D['heur']) / max(len(stems), 1):.0f} per image)"
            + (f", {int(D['y'].sum())} true" if D["y"] is not None else "") + f", {D['seconds']:.0f} s")
    return D


# ----------------------------------------------------------------------------------------------- re-scorer
def fit_rescorer(D, cfg, rows=None):
    """A gradient-boosted tree classifier on the rows `rows` (all by default) of a labelled split."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    c = prism_cfg(cfg)
    rows = np.arange(len(D["heur"])) if rows is None else rows
    cols = feature_columns(D["names"], c["features"])
    y = D["y"][rows]
    if len(np.unique(y)) < 2:   # nothing to learn from (one class only): keep the fused score
        clf = type("Constant", (), {"classes_": np.unique(y)})()
        clf.prism_cols = cols
        return clf
    w = np.where((y == 1) & D["small"][rows], c["small_weight"], 1.0)
    clf = HistGradientBoostingClassifier(early_stopping=False, random_state=c["seed"], **c["gbdt"])
    clf.fit(D["X"][rows][:, cols], y, sample_weight=w)
    clf.prism_cols = cols
    return clf


def rescore(clf, D) -> np.ndarray:
    if not len(D["heur"]):
        return np.zeros(0)
    if len(getattr(clf, "classes_", [0, 1])) < 2:
        return np.asarray(D["heur"], float).copy()
    return clf.predict_proba(D["X"][:, clf.prism_cols])[:, 1]


def image_folds(n_images, folds, seed) -> np.ndarray:
    """A fold number for every image (a random, balanced split by image)."""
    perm = np.random.default_rng(seed).permutation(n_images)
    f = np.empty(n_images, int)
    f[perm] = np.arange(n_images) % folds
    return f


def cross_fit(D, cfg) -> np.ndarray:
    """Out-of-fold scores of a labelled split: every image is scored by a model fitted without it."""
    c = prism_cfg(cfg)
    fold = image_folds(len(D["stems"]), c["folds"], c["seed"])[D["img"]]
    out = np.zeros(len(D["heur"]))
    for f in range(c["folds"]):
        te = np.where(fold == f)[0]
        tr = np.where(fold != f)[0]
        if not len(te):
            continue
        out[te] = rescore(fit_rescorer(D, c, tr), {**D, "X": D["X"][te], "heur": D["heur"][te]})
    return out


def to_preds(D, score, max_det=300) -> dict:
    """{stem: [(cls, score, [x1, y1, x2, y2])]} with at most max_det boxes per image, strongest first."""
    out = {s: [] for s in D["stems"]}
    o = np.lexsort((-score, D["img"]))
    counts = {}
    for r in o:
        i = D["img"][r]
        if counts.get(i, 0) >= max_det:
            continue
        counts[i] = counts.get(i, 0) + 1
        out[D["stems"][i]].append((int(D["cls"][r]), float(score[r]), [float(v) for v in D["box"][r]]))
    return out


def run_setting(cfg, D_val, D_test=None) -> dict:
    """Scores of one setting: validation out-of-fold (or the fused score), test from the model fitted on all of
    validation. Returns {preds_val, preds_test, model}."""
    c = prism_cfg(cfg)
    if c["rescore"] == "none":
        sv, st, clf = D_val["heur"], (D_test["heur"] if D_test is not None else None), None
    else:
        sv = cross_fit(D_val, c)
        clf = fit_rescorer(D_val, c) if D_test is not None else None
        st = rescore(clf, D_test) if D_test is not None else None
    return {"preds_val": to_preds(D_val, sv, c["max_det"]),
            "preds_test": to_preds(D_test, st, c["max_det"]) if D_test is not None else None, "model": clf}


def grid(members, views=("flip", "pgz"), rescorers=("none", "gbdt"), base=None) -> list:
    """The settings tried on validation: every non-empty subset of the members x views x re-scorer."""
    b = dict(base or {})
    subsets = [list(s) for n in range(1, len(members) + 1) for s in itertools.combinations(members, n)]
    return [prism_cfg({**b, "members": s, "views": v, "rescore": r}) for s in subsets for v in views for r in rescorers]


def cost_of(cfg, windows_per_image, gflops) -> dict:
    """Passes and GFLOPs per image of a setting; gflops: {member: GFLOPs of one pass}."""
    c = prism_cfg(cfg)
    per = 1.0 + float(c["views"] != "glance") + windows_per_image
    return {"passes_per_image": per * len(c["members"]), "passes_per_member": per,
            "GFLOPs_per_image": per * float(sum(gflops.get(m, 0.0) for m in c["members"]))}


# ----------------------------------------------------------------------------------------------- evaluation
def evaluate_preds(run, cname, cfg, preds, items, names, out_dir, stats, log=print) -> dict:
    """All metrics of one setting (preds {val, test}) in original image pixels, as pgz_yolo.evaluate_config.
    Writes out_dir/metrics.json and out_dir/preds_{val,test}.json.gz."""
    out_dir = Path(out_dir)
    res = {"run": run, "config_name": cname, "config": cfg, "config_key": cfg_key(cfg) if "members" in cfg else
           pgz.cfg_key(cfg), "describe": describe(cfg) if "members" in cfg else pgz.describe(cfg),
           "names": {int(k): v for k, v in names.items()}, "space": "original image",
           "val_note": "out-of-fold (cross-fitted re-scorer)" if cfg.get("rescore") == "gbdt" else "direct"}
    for split in ("val", "test"):
        res[split] = {"coco": yc.coco_size_metrics(items[split], preds[split], res["names"]), "zoom": stats}
        pf.save_preds(preds[split], out_dir / f"preds_{split}.json.gz")
    dv, gv = yc.match(items["val"], preds["val"])
    t, f1 = yc.best_f1_threshold(dv, len(gv))
    res["conf_threshold"] = {"value": t, "chosen_on": "val", "val_F1": f1}
    for split in ("val", "test"):
        d, g = (dv, gv) if split == "val" else yc.match(items["test"], preds["test"])
        res[split]["at_conf"] = yc.at_threshold(d, g, t, res["names"])
        res[split]["at_conf_0.25"] = yc.at_threshold(d, g, 0.25, res["names"])
    (out_dir / "metrics.json").write_text(json.dumps(res, indent=1, default=float))
    T = res["test"]["coco"]
    log(f"{run} | {cname:16s} test AP50 {T['coco']['all']['AP50']:.3f}  AP50-95 {T['coco']['all']['AP']:.3f} | "
        f"small (<1%): AP {T['relative']['small']['AP']:.3f}  AP50 {T['relative']['small']['AP50']:.3f} | "
        f"{stats.get('passes_per_image', 0):.2f} passes/img")
    return res


def summary_row(m: dict, speed: dict | None = None, params_M: float | None = None) -> dict:
    """One flat row per setting (pgz_yolo.summary_row with the GFLOPs of all members)."""
    z = m["test"]["zoom"]
    cost = {"params_M": params_M, "GFLOPs_per_pass": z.get("GFLOPs_per_image", 0.0) / max(z["passes_per_image"], 1e-9)}
    return pgz.summary_row(m, speed, cost)


# ----------------------------------------------------------------------------------------------- the real pipeline
class PRISMDetector:
    """The deployable pipeline: an image (BGR array) in, boxes (n, 6) [cls, score, x1, y1, x2, y2] out.
    models / imgsz: one per member, in cfg['members'] order; rescorer: from fit_rescorer (None = fused score)."""

    def __init__(self, models, imgsz, windows, prior, persp, cfg, rescorer=None, device=0, half=False, conf=0.001,
                 win_conf=0.005, max_det=300, win_max_det=100):
        self.models, self.imgsz, self.device = list(models), list(imgsz), device
        self.windows, self.prior, self.persp, self.cfg = np.asarray(windows, float), prior, persp, prism_cfg(cfg)
        self.rescorer, self.conf, self.win_conf = rescorer, conf, win_conf
        self.max_det, self.win_max_det, self.prec = max_det, win_max_det, pgz._prec_kw(half)

    def _pred(self, m, imgs, conf, max_det):
        res = self.models[m].predict(imgs, conf=conf, imgsz=self.imgsz[m], max_det=max_det, device=self.device,
                                     verbose=False, batch=len(imgs), **self.prec)
        return [pgz._boxes_np(r) for r in res]

    def __call__(self, img):
        c = self.cfg
        H, W = img.shape[:2]
        flip = c["views"] != "glance"
        imgs = [img] + ([np.ascontiguousarray(img[:, ::-1])] if flip else [])
        gs, fs = [], []
        for m in range(len(self.models)):
            out = self._pred(m, imgs, self.conf, self.max_det)
            gs.append(out[0])
            fs.append(pgz.unflip(out[1], W) if flip else None)
        sel = choose_windows(gs, W, H, self.windows, self.prior, c)
        zs = [{} for _ in self.models]
        if sel:
            wp = pgz.windows_px(self.windows, W, H)
            crops = [img[wp[j][1]:wp[j][3], wp[j][0]:wp[j][2]] for j in sel]
            for m in range(len(self.models)):
                for j, d in zip(sel, self._pred(m, crops, self.win_conf, self.win_max_det)):
                    zs[m][j] = pgz.window_dets(d, tuple(int(v) for v in wp[j]), W, H, c["border"])
        src = _sources(gs, fs, zs, sel, W, H, self.windows, c)
        cl = cluster_image(src, W, H, c["fuse_iou"], c["zoom_max_area"], c["border"], c["max_clusters"])
        score = cl["heur"]
        if self.rescorer is not None and len(score):
            X = image_features(cl, src, len(self.models), W, H, self.persp, self.windows, self.prior)
            score = rescore(self.rescorer, {"X": X, "heur": cl["heur"]})
        o = np.argsort(-score, kind="stable")[:c["max_det"]]
        return np.c_[cl["cls"][o], score[o], cl["box"][o]].astype(np.float32), sel


def pipeline_latency(det, files, n=100, warmup=10) -> dict:
    """Time per image of a detector (PRISMDetector or pgz_yolo.PGZDetector): every pass, the window choice, the
    fusion and the re-scoring (image decoding excluded). Mean and median over n images after `warmup` images."""
    import cv2
    import torch
    imgs = [cv2.imread(str(files[i % len(files)])) for i in range(min(len(files), n + warmup))]
    cuda = torch.cuda.is_available() and str(det.device) != "cpu"
    ts, nw = [], []
    for i in range(n + warmup):
        im = imgs[i % len(imgs)]
        if cuda:
            torch.cuda.synchronize()
        t = time.perf_counter()
        _, sel = det(im)
        if cuda:
            torch.cuda.synchronize()
        if i >= warmup:
            ts.append((time.perf_counter() - t) * 1000)
            nw.append(len(sel))
    return {"ms_median": float(np.median(ts)), "ms_mean": float(np.mean(ts)), "fps": 1000.0 / float(np.mean(ts)),
            "windows_per_image": float(np.mean(nw)), "images": n, "device": str(det.device),
            "precision": "fp16" if det.prec else "fp32", "gpu": torch.cuda.get_device_name(0) if cuda else "cpu"}

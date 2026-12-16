#!/usr/bin/env python3
"""SPARC-YOLO: a Scale-specialist, Perspective-Aware Routed Committee of detectors, for small road damage in
street-view images.

Used by kaggle/SPARC_YOLO_small_damage.ipynb, which carries this file and scripts/prism_yolo.py, pgz_yolo.py,
pf_yolo.py and yolo_compare.py.

What the earlier notebooks showed (RDD2022 India, 2 classes, Kaggle T4, one seed, test split, original pixels,
pycocotools; "small" = under 1 % of the image area)
  * Native resolution helps (736 px beat 640 px). A warp (PF), a stride-4 head (P2) and zoom-crop training (PGZ) hurt.
  * Looking several times helps: flip and guided zoom windows (PGZ inference), 0.455 -> 0.480 AP50.
  * Several detectors help most: two members fused by coverage-aware fusion reached 0.493 AP50 and 0.367 small AP50
    (PRISM), +6.4 / +7.8 points over one member with the same views. Diversity helped more than capacity: YOLO26s alone
    was no better than YOLO26n.
  * A learnt re-scorer (gradient-boosted trees, about 30 features, fitted on validation) did NOT help: it was 2-3
    points below plain fusion out-of-fold on validation and 0.8 points below on test. With about 900 true clusters in
    the validation split, a model with many free parameters over-fits.

The method
  1. A committee of plain detectors, each trained on full images only, chosen to be DIFFERENT rather than larger:
     YOLO26n at 736 px (the base), the zoom-trained YOLO26n and YOLO26s of the earlier notebooks (reused), and two new
     specialists: a high-resolution YOLO26n trained at 1024 px (far, small damage gets 1.4x more pixels per side) and
     a detector of another family (YOLO11n, 736 px). A "member" can also be an earlier member run at a larger input
     size (test-time up-scaling), which tells whether training at high resolution matters.
  2. Shared views, as in PRISM: whole image, mirror image and K zoom windows chosen once per image.
  3. Clusters, as in PRISM: all boxes of all members and views, same class, IoU > fuse_iou with the cluster's
     strongest box; per source the best score, and whether the source looked at that place (coverage).
  4. Perspective-routed fusion (new): the fused score of a cluster is a weighted, coverage-aware mean of the members'
     scores, where the weight of each member depends on the cluster's SCALE BIN:
         s = ( sum_m w[m, b] * A_m / sum_m w[m, b] * C_m ) ** gamma[b]
         A_m = sum over member m's views v of v_weight * score,  C_m = sum over its views of v_weight * looked-here
     b is the bin of the box's perspective-normalised size z = (log area - mu_c(row)) / sd_c(row): mu_c and sd_c are the
     mean and spread of the log box area of class c at that image row in the TRAINING labels (PRISM's perspective
     prior). Bins are the training boxes' tertiles of z: "smaller than usual for its row" (far, thin, small), "usual",
     "larger than usual". So the high-resolution member can count more for far, small damage and less for near,
     large damage. gamma[b] lets the bins' scores be ranked against each other.
     With w = 1 and gamma = 1 this is exactly PRISM's coverage-aware fusion.
  5. Few parameters, fitted on VALIDATION: M x 3 member weights and 3 exponents, by coordinate ascent over a coarse
     grid, maximising mean(AP50, AP50 small) with each cluster's true/false label kept fixed (fast). Validation numbers
     are out-of-fold (5 folds by image); the test split is scored by the weights fitted on all of validation. The test
     split is never used to fit or to choose anything.
  Ablations: uniform weights (= PRISM fusion), one weight per member (no routing), routing by plain box size instead
  of the perspective-normalised size, each specialist removed, no zoom views.

Pieces
  sparc_cfg, cfg_key, describe, grid       settings
  gate_edges, gate_bins                    the scale bins (from the training labels)
  build_split                              clusters of every image of a cached split, as per-member sums A, C
  FastObjective, route_scores             the fixed-label AP objective and the routed score
  fit_router, cross_fit, run_setting       fitting (out-of-fold on validation, then on all of it for test)
  evaluate_preds, router_table             metrics in original pixels; the fitted weights as a table
  SPARCDetector                            the real pipeline (an image in, boxes out); time it with
                                           prism_yolo.pipeline_latency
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
    import prism_yolo as pr
    import yolo_compare as yc
except ImportError:   # pragma: no cover
    from scripts import pf_yolo as pf
    from scripts import pgz_yolo as pgz
    from scripts import prism_yolo as pr
    from scripts import yolo_compare as yc

FUSIONS = ("uniform", "global", "size", "persp")
SPARC_DEFAULTS = {"fusion": "persp", "gate_edges": {}, "w_grid": [0.0, 0.25, 0.5, 1.0, 2.0, 4.0],
                  "gamma_grid": [0.5, 0.7, 0.85, 1.0, 1.2, 1.5], "sweeps": 3, "tol": 1e-4, "views": "pgz",
                  "rescore": "none", "features": "full"}
FIT_KEYS = ("fusion", "gate_edges", "w_grid", "gamma_grid", "sweeps", "tol", "folds", "seed")


def sparc_cfg(cfg=None) -> dict:
    """A SPARC setting with every key filled in (a PRISM setting without re-scorer, plus the routed fusion)."""
    c = pr.prism_cfg({**SPARC_DEFAULTS, **(cfg or {}), "rescore": "none", "features": "full"})
    if c["fusion"] not in FUSIONS:
        raise ValueError(f"unknown fusion {c['fusion']!r}; choose from {FUSIONS}")
    if c["fusion"] in ("size", "persp") and not c["gate_edges"].get(c["fusion"]):
        raise ValueError(f"fusion {c['fusion']!r} needs gate_edges[{c['fusion']!r}] (gate_edges(train rows, prior))")
    c["w_grid"], c["gamma_grid"] = [float(v) for v in c["w_grid"]], [float(v) for v in c["gamma_grid"]]
    c["sweeps"] = int(c["sweeps"])
    return c


def cfg_key(cfg) -> str:
    return hashlib.sha1(json.dumps(sparc_cfg(cfg), sort_keys=True).encode()).hexdigest()[:10]


def cluster_key(cfg) -> str:
    c = sparc_cfg(cfg)
    k = pr.cluster_key(c)
    if c.get("fuse_iou_small") is not None:   # scale-adaptive consensus (STRATA-YOLO) makes other clusters
        k = hashlib.sha1(f"{k}|{float(c['fuse_iou_small'])}".encode()).hexdigest()[:10]
    return k


def cluster_args(c) -> tuple:
    """The arguments of prism_yolo.cluster_image after (src, W, H) for setting c."""
    return (c["fuse_iou"], c["zoom_max_area"], c["border"], c["max_clusters"], c.get("fuse_iou_small"),
            c["small_area"])


def describe(cfg) -> str:
    c = sparc_cfg(cfg)
    v = {"glance": "glance", "flip": "glance + flip", "pgz": f"glance + flip + zoom (K={c['K']})",
         "all": "glance + flip + all windows"}[c["views"]]
    f = {"uniform": "uniform fusion", "global": "member weights", "size": "size-routed fusion",
         "persp": "perspective-routed fusion"}[c["fusion"]]
    if c.get("fuse_iou_small") is not None:
        f += f", small boxes fused at IoU {float(c['fuse_iou_small']):g}"
    return f"{' + '.join(c['members'])} | {v} | {f}"


def grid(members, views=("flip", "pgz"), fusions=("uniform",), base=None) -> list:
    """Every non-empty subset of the members x views x fusions."""
    b = dict(base or {})
    subsets = [list(s) for n in range(1, len(members) + 1) for s in itertools.combinations(members, n)]
    return [sparc_cfg({**b, "members": s, "views": v, "fusion": f}) for s in subsets for v in views for f in fusions]


# ----------------------------------------------------------------------------------------------- scale bins
def gate_edges(rows, persp, bins=3) -> dict:
    """Bin edges of the two gates, from the TRAINING boxes (YOLO rows: cls, cx, cy, w, h): quantiles of the log
    relative box area ('size') and of the perspective-normalised size z ('persp')."""
    r = np.asarray(rows, float).reshape(-1, 5)
    la = np.log(np.clip(r[:, 3] * r[:, 4], 1e-8, None))
    z = persp.features(r[:, 0].astype(int), r[:, 1], r[:, 2], la)[0]
    q = np.linspace(0, 1, bins + 1)[1:-1]
    return {"size": [float(v) for v in np.quantile(la, q)],
            "persp": [float(v) for v in np.nanquantile(z, q)]}


def gate_bins(kind, edges, log_area, z) -> np.ndarray:
    """Bin of every cluster: 0 for 'uniform' and 'global'; else the bin of its log area or of its z (an unknown z
    counts as a usual size, z = 0)."""
    if kind in ("uniform", "global"):
        return np.zeros(len(log_area), int)
    v = np.asarray(log_area if kind == "size" else np.nan_to_num(np.asarray(z, float), nan=0.0), float)
    return np.searchsorted(np.asarray(edges, float), v, side="right").astype(int)


# ----------------------------------------------------------------------------------------------- clusters
def member_sums(S, seen, src, n_members) -> tuple:
    """Per cluster and member: A = sum of view weight x score, C = sum of view weight x looked-here (k, M) each."""
    k = S.shape[0]
    A, C = np.zeros((k, n_members)), np.zeros((k, n_members))
    for s, (_, m, _, w, _) in enumerate(src):
        A[:, m] += float(w) * S[:, s]
        C[:, m] += float(w) * seen[:, s]
    return A, C


def label_gt(cls, box, gt, thr=0.5) -> np.ndarray:
    """For each cluster (strongest first) the index of the ground-truth box it takes (-1: none), COCO-style greedy
    matching at IoU >= thr within the class. gt: [(cls, x1, y1, x2, y2)]."""
    out = np.full(len(cls), -1, int)
    g = np.asarray(gt, float).reshape(-1, 5)
    if not len(g) or not len(cls):
        return out
    M = pf._iou_matrix(box, g[:, 1:5])
    M[np.asarray(cls)[:, None] != g[None, :, 0].astype(int)] = 0.0
    used = np.zeros(len(g), bool)
    for i in range(len(cls)):
        r = np.where(used, -1.0, M[i])
        j = int(np.argmax(r))
        if r[j] >= thr:
            used[j], out[i] = True, j
    return out


def build_split(raws, windows, prior, persp, cfg, items=None, names=None, log=None) -> dict:
    """Clusters of every image of a cached split, as the per-member sums the routed fusion needs.
    raws: per member (in cfg['members'] order) the cached predictions (pgz_yolo.load_raw); items (with ground truth)
    give the labels; names: {class id: name} (default: classes seen in the ground truth and the clusters)."""
    c = sparc_cfg(cfg)
    pers = [pgz.per_image(r) for r in raws]
    stems = raws[0]["stems"]
    for r in raws[1:]:
        if r["stems"] != stems:
            raise ValueError("the members' caches list different images; cache them from the same split")
    if items is not None and [it["stem"] for it in items] != stems:
        raise ValueError("the items and the cached predictions list different images")
    nm, n = len(raws), len(stems)
    L = {k: [] for k in ("img", "cls", "box", "heur", "A", "C", "la", "z", "y", "gt_small", "det_small")}
    gts, nwin = [], []
    t0 = time.time()
    for i in range(n):
        W, H = raws[0]["W"][i], raws[0]["H"][i]
        src, sel = pr.image_sources(pers, i, W, H, windows, prior, c)
        cl = pr.cluster_image(src, W, H, *cluster_args(c))
        A, C = member_sums(cl["S"], cl["seen"], src, nm)
        box = cl["box"]
        area = np.maximum(box[:, 2] - box[:, 0], 1e-3) * np.maximum(box[:, 3] - box[:, 1], 1e-3)
        la = np.log(area / (W * H))
        cx, cy = (box[:, 0] + box[:, 2]) / 2 / W, (box[:, 1] + box[:, 3]) / 2 / H
        k = len(cl["cls"])
        L["img"].append(np.full(k, i))
        L["cls"].append(cl["cls"])
        L["box"].append(box)
        L["heur"].append(cl["heur"])
        L["A"].append(A)
        L["C"].append(C)
        L["la"].append(la)
        L["z"].append(persp.features(cl["cls"], cx, cy, la)[0] if k else np.zeros(0))
        L["det_small"].append((box[:, 2] - box[:, 0]) * (box[:, 3] - box[:, 1]) <= c["small_area"] * W * H)
        nwin.append(len(sel))
        if items is not None:
            gt = items[i]["boxes"]
            j = label_gt(cl["cls"], box, gt)
            garea = np.array([(b[3] - b[1]) * (b[4] - b[2]) for b in gt]) if gt else np.zeros(0)
            gsmall = garea <= c["small_area"] * W * H
            L["y"].append(j >= 0)
            L["gt_small"].append(np.where(j >= 0, gsmall[np.maximum(j, 0)] if len(gt) else False, False))
            gts.append([(int(b[0]), bool(s)) for b, s in zip(gt, gsmall)])
    cat = lambda k, shape: np.concatenate(L[k]) if L[k] else np.zeros(shape)
    D = {"img": cat("img", 0).astype(int), "cls": cat("cls", 0).astype(int), "box": cat("box", (0, 4)),
         "heur": cat("heur", 0), "A": cat("A", (0, nm)), "C": cat("C", (0, nm)), "la": cat("la", 0),
         "z": cat("z", 0).astype(float), "det_small": cat("det_small", 0).astype(bool), "stems": stems,
         "members": list(c["members"]), "n_images": n, "windows_per_image": float(np.mean(nwin)) if nwin else 0.0,
         "share_zoomed": float(np.mean(np.array(nwin) > 0)) if nwin else 0.0, "seconds": round(time.time() - t0, 1)}
    classes = set(int(v) for v in D["cls"]) | {int(k) for k in (names or {})}
    for g in gts:
        classes |= {cl for cl, _ in g}
    D["classes"] = sorted(classes)
    if items is not None:
        D["y"] = cat("y", 0).astype(bool)
        D["gt_small"] = cat("gt_small", 0).astype(bool)
        cidx = {cl: k for k, cl in enumerate(D["classes"])}
        D["ngt"] = np.zeros((n, len(D["classes"])), int)
        D["ngt_small"] = np.zeros((n, len(D["classes"])), int)
        for i, g in enumerate(gts):
            for cl, s in g:
                D["ngt"][i, cidx[cl]] += 1
                D["ngt_small"][i, cidx[cl]] += int(s)
    else:
        D["y"] = D["gt_small"] = D["ngt"] = D["ngt_small"] = None
    if log:
        log(f"  {n} images, {len(D['heur'])} clusters ({len(D['heur']) / max(n, 1):.0f} per image)"
            + (f", {int(D['y'].sum())} true" if D["y"] is not None else "") + f", {D['seconds']:.0f} s")
    return D


# ----------------------------------------------------------------------------------------------- routed score
def _route(A, C, bins, w, gamma) -> np.ndarray:
    w, gamma = np.asarray(w, float), np.asarray(gamma, float)
    wr = w[:, bins].T                       # (n, M): the weights of each cluster's bin
    num, den = (A * wr).sum(1), (C * wr).sum(1)
    s = np.where(den > 0, num / np.maximum(den, 1e-12), 0.0)
    return np.clip(s, 0.0, 1.0) ** gamma[bins]


def route_scores(D, params) -> np.ndarray:
    """The routed score of every cluster of D (params from fit_router)."""
    if not len(D["heur"]):
        return np.zeros(0)
    if params is None or params["fusion"] == "uniform":
        return np.asarray(D["heur"], float).copy()
    bins = gate_bins(params["fusion"], params["edges"], D["la"], D["z"])
    return _route(D["A"], D["C"], bins, params["w"], params["gamma"])


class FastObjective:
    """mean(AP50, AP50 small) of a labelled split for any scores of its clusters, with each cluster's true/false label
    kept fixed (the labels of the uniform fusion's ranking). COCO 101-point AP per class, mean over classes with
    ground truth; for 'small', ground truth larger than the small limit and its matches are ignored, and an unmatched
    cluster counts only when it is small itself (pycocotools' area-range rule). rows: the clusters to use; images:
    the images whose ground truth counts (default all)."""

    def __init__(self, D, rows=None, images=None):
        rows = np.arange(len(D["heur"])) if rows is None else np.asarray(rows)
        imgs = np.ones(D["n_images"], bool) if images is None else np.isin(np.arange(D["n_images"]), images)
        self.rows = rows
        y, gs, ds, cls = D["y"][rows], D["gt_small"][rows], D["det_small"][rows], D["cls"][rows]
        self.parts = []
        for k, c in enumerate(D["classes"]):
            m = cls == c
            n_all, n_small = float(D["ngt"][imgs, k].sum()), float(D["ngt_small"][imgs, k].sum())
            ia = np.where(m)[0]
            im = np.where(m & ((y & gs) | (~y & ds)))[0]
            self.parts.append((ia, y[ia], n_all, im, (y & gs)[im], n_small))

    @staticmethod
    def _ap(s, tp, n_gt):
        if n_gt <= 0:
            return np.nan
        o = np.argsort(-s, kind="stable")
        t = tp[o].astype(float)
        return pf._ap_101(t, 1.0 - t, n_gt)

    def scores(self, s) -> dict:
        """s: scores of the clusters in `rows` (same order)."""
        a = [self._ap(s[ia], ta, na) for ia, ta, na, _, _, _ in self.parts]
        b = [self._ap(s[im], tm, nm) for _, _, _, im, tm, nm in self.parts]
        a = float(np.nanmean(a)) if np.isfinite(a).any() else 0.0
        b = float(np.nanmean(b)) if np.isfinite(b).any() else 0.0
        return {"AP50": a, "AP50_small": b, "score": 0.5 * (a + b)}

    def __call__(self, s) -> float:
        return self.scores(s)["score"]


def fit_router(D, cfg, images=None) -> dict:
    """The routed-fusion weights for setting cfg, fitted on the images `images` of labelled split D (all by default):
    coordinate ascent over w_grid (member weights per bin) and gamma_grid (exponent per bin)."""
    c = sparc_cfg(cfg)
    kind, M = c["fusion"], len(c["members"])
    edges = list(c["gate_edges"].get(kind, [])) if kind in ("size", "persp") else []
    B = len(edges) + 1
    w, g = np.ones((M, B)), np.ones(B)
    params = {"fusion": kind, "members": list(c["members"]), "edges": edges, "w": w.tolist(), "gamma": g.tolist(),
              "fit_score": None, "evaluations": 0}
    if kind == "uniform" or not len(D["heur"]):
        return params
    rows = np.arange(len(D["heur"])) if images is None else np.where(np.isin(D["img"], images))[0]
    obj = FastObjective(D, rows, images)
    A, C = D["A"][rows], D["C"][rows]
    bins = gate_bins(kind, edges, D["la"][rows], D["z"][rows])
    f = lambda: obj(_route(A, C, bins, w, g))
    best, n_eval = f(), 1
    start = best
    for _ in range(c["sweeps"]):
        changed = False
        for b in range(B):
            for m in range(M):
                cur = w[m, b]
                for v in c["w_grid"]:
                    if v == cur:
                        continue
                    w[m, b] = v
                    if w[:, b].max() <= 0:
                        continue
                    s = f()
                    n_eval += 1
                    if s > best + c["tol"]:
                        best, cur, changed = s, v, True
                w[m, b] = cur
        for b in range(B if B > 1 else 0):
            cur = g[b]
            for v in c["gamma_grid"]:
                if v == cur:
                    continue
                g[b] = v
                s = f()
                n_eval += 1
                if s > best + c["tol"]:
                    best, cur, changed = s, v, True
            g[b] = cur
        if not changed:
            break
    params.update({"w": w.tolist(), "gamma": g.tolist(), "fit_score": float(best), "start_score": float(start),
                   "evaluations": n_eval})
    return params


def cross_fit(D, cfg) -> tuple:
    """Out-of-fold routed scores of a labelled split (every image scored by weights fitted without it), and the
    weights of each fold."""
    c = sparc_cfg(cfg)
    if c["fusion"] == "uniform":
        return np.asarray(D["heur"], float).copy(), []
    fold = pr.image_folds(D["n_images"], c["folds"], c["seed"])
    out, fits = np.zeros(len(D["heur"])), []
    for f in range(c["folds"]):
        te_img, tr_img = np.where(fold == f)[0], np.where(fold != f)[0]
        if not len(te_img):
            continue
        p = fit_router(D, c, tr_img)
        fits.append(p)
        te = np.where(np.isin(D["img"], te_img))[0]
        out[te] = route_scores({k: (D[k][te] if k in ("A", "C", "la", "z", "heur") else D[k]) for k in D}, p)
    return out, fits


def run_setting(cfg, D_val, D_test=None) -> dict:
    """One setting end to end: validation scores out-of-fold (uniform fusion: direct), test scores from the weights
    fitted on all of validation. Returns {preds_val, preds_test, router, folds, val_fast}."""
    c = sparc_cfg(cfg)
    sv, folds = cross_fit(D_val, c)
    router = fit_router(D_val, c) if (D_test is not None or c["fusion"] == "uniform") else None
    st = route_scores(D_test, router) if D_test is not None else None
    vf = FastObjective(D_val).scores(sv) if D_val.get("y") is not None and len(D_val["heur"]) else None
    return {"preds_val": pr.to_preds(D_val, sv, c["max_det"]),
            "preds_test": pr.to_preds(D_test, st, c["max_det"]) if D_test is not None else None,
            "router": router, "folds": folds, "val_fast": vf}


def router_table(params) -> list:
    """The fitted weights as rows {member, bin, weight} plus one row per bin for gamma."""
    if params is None:
        return []
    B = len(params["edges"]) + 1
    names = {1: ["all"], 3: ["smaller than usual", "usual", "larger than usual"]}.get(B, [f"bin {b}" for b in range(B)])
    rows = [{"member": m, "bin": names[b], "weight": params["w"][i][b]} for i, m in enumerate(params["members"])
            for b in range(B)]
    rows += [{"member": "(exponent gamma)", "bin": names[b], "weight": params["gamma"][b]} for b in range(B)]
    return rows


# ----------------------------------------------------------------------------------------------- evaluation
def evaluate_preds(run, cname, cfg, preds, items, names, out_dir, stats, router=None, log=print) -> dict:
    """All metrics of one setting (preds {val, test}) in original image pixels; writes out_dir/metrics.json,
    out_dir/router.json and out_dir/preds_{val,test}.json.gz."""
    c = sparc_cfg(cfg)
    out_dir = Path(out_dir)
    res = {"run": run, "config_name": cname, "config": c, "config_key": cfg_key(c), "describe": describe(c),
           "names": {int(k): v for k, v in names.items()}, "space": "original image",
           "val_note": "direct" if c["fusion"] == "uniform" else "out-of-fold (cross-fitted routing weights)"}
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
    res["router"] = router
    (out_dir / "metrics.json").write_text(json.dumps(res, indent=1, default=float))
    (out_dir / "router.json").write_text(json.dumps(router, indent=1, default=float))
    T = res["test"]["coco"]
    log(f"{run} | {cname:18s} test AP50 {T['coco']['all']['AP50']:.3f}  AP50-95 {T['coco']['all']['AP']:.3f} | "
        f"small (<1%): AP {T['relative']['small']['AP']:.3f}  AP50 {T['relative']['small']['AP50']:.3f} | "
        f"{stats.get('passes_per_image', 0):.2f} passes/img")
    return res


# ----------------------------------------------------------------------------------------------- the real pipeline
class SPARCDetector(pr.PRISMDetector):
    """The deployable pipeline: an image (BGR array) in, boxes (n, 6) [cls, score, x1, y1, x2, y2] out.
    models / imgsz: one per member, in cfg['members'] order (a member may be another member's model at a larger
    imgsz); router: from fit_router (None = uniform fusion)."""

    def __init__(self, models, imgsz, windows, prior, persp, cfg, router=None, device=0, half=False, conf=0.001,
                 win_conf=0.005, max_det=300, win_max_det=100):
        c = sparc_cfg(cfg)
        super().__init__(models, imgsz, windows, prior, persp, c, None, device, half, conf, win_conf, max_det,
                         win_max_det)
        self.router = router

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
        sel = pr.choose_windows(gs, W, H, self.windows, self.prior, c)
        zs = [{} for _ in self.models]
        if sel:
            wp = pgz.windows_px(self.windows, W, H)
            crops = [img[wp[j][1]:wp[j][3], wp[j][0]:wp[j][2]] for j in sel]
            for m in range(len(self.models)):
                for j, d in zip(sel, self._pred(m, crops, self.win_conf, self.win_max_det)):
                    zs[m][j] = pgz.window_dets(d, tuple(int(v) for v in wp[j]), W, H, c["border"])
        src = pr._sources(gs, fs, zs, sel, W, H, self.windows, c)
        cl = pr.cluster_image(src, W, H, *cluster_args(c))
        score = cl["heur"]
        if self.router is not None and self.router["fusion"] != "uniform" and len(score):
            A, C = member_sums(cl["S"], cl["seen"], src, len(self.models))
            box = cl["box"]
            area = np.maximum(box[:, 2] - box[:, 0], 1e-3) * np.maximum(box[:, 3] - box[:, 1], 1e-3)
            la = np.log(area / (W * H))
            cx, cy = (box[:, 0] + box[:, 2]) / 2 / W, (box[:, 1] + box[:, 3]) / 2 / H
            z = self.persp.features(cl["cls"], cx, cy, la)[0]
            score = route_scores({"heur": cl["heur"], "A": A, "C": C, "la": la, "z": z}, self.router)
        o = np.argsort(-score, kind="stable")[:c["max_det"]]
        return np.c_[cl["cls"][o], score[o], cl["box"][o]].astype(np.float32), sel

#!/usr/bin/env python3
"""GRANITE: a GRANularity-aware, resolution-graded Transformer + CNN Ensemble, for small road damage in Indian
street-view images.

Used by kaggle/GRANITE_small_damage.ipynb, which carries this file and scripts/hydra_detr.py, hydra_rf_worker.py,
clear_yolo.py, strata_yolo.py, sparc_yolo.py, prism_yolo.py, pgz_yolo.py, pf_yolo.py and yolo_compare.py.

Why this step (measured on the HYDRA notebook's Kaggle output, RDD2022 India, 2 classes, test split, original labels;
"small" = under 1 % of the image area)
  * HYDRA final reached AP50 0.573 and small AP50 0.468 (CLEAR: 0.549 / 0.445). Adding a transformer was a real gain
    overall (+2.4 AP50, paired bootstrap) but not shown on small damage (+2.3, interval [-0.1, +4.3]).
  * The transformer is resolution-limited on small damage: RF-DETR has ONE feature map at stride 16. At 640 px a
    median small box of the training set (53 x 38 px at 720) covers about 7 tokens; RF-DETR alone was +4.6 AP50
    over YOLO26n but only +1.6 on small damage.
  * Its recipe stopped early: the learning rate never decayed (RF-DETR's default step schedule drops at epoch 100);
    validation peaked at epoch 8 and precision then fell (0.61 -> 0.57) while the run went on to epoch 18.
  * Granularity is the largest error left on the detector side: in the CLEAR oracle, removing the boxes drawn at
    another granularity (a box that holds a labelled box, or lies inside one) is worth +8.5 AP50 and +8.1 small AP50,
    more than any other error type. Box fusion and NMS cannot remove them: a small box inside a large one has a low
    IoU with it.
  * The labels themselves cap every metric (frame-pair agreement F1 0.54 against the committee's 0.57); the corrected
    labels of the CLEAR review are still the way to a fairer number. Zoom-crop training, warping and self-training
    were measured earlier and did not help; they are not repeated.

The method
  1. A resolution-graded transformer pair: HYDRA's RF-DETR (640 px) and a second RF-DETR refined from it at a higher
     resolution (896 px by default: about 2x the tokens on a small crack), with a cosine-annealed learning rate
     (progressive-resolution fine-tuning, as in FixRes / progressive resizing). Both GPUs train it (data-parallel).
  2. Size-routed member weights: the committee learns, on validation, one weight per member and box-size bin (small /
     medium / large, from the training boxes), so a member can lead where it is strong (SPARC's routed fusion, now
     across detector families and resolutions).
  3. Nesting-aware suppression (new): after fusion, a box that lies inside a stronger box of the same class (or holds
     one) has its score multiplied by a factor learned on validation; the direction (demote the part or demote the
     whole) is learned too, so it follows the labellers' majority convention instead of a fixed rule. Monotone per
     relation, cheap (no extra pass), and aimed at the largest measured error type.
  4. Everything is chosen on validation (out-of-fold where weights are fitted); the new member is retrained on
     train + validation for the epoch count validation chose; the test split is used once, on the original and
     (after the CLEAR review) the corrected labels; paired bootstrap for every claim.

Pieces
  nest_flags, nest_suppress                    the nested-box relations of a set of boxes, and the re-scoring
  det_table, fast_score                        detections labelled once (COCO rule) and a fast AP50 / small AP50
  fit_nest, cross_fit_nest, nest_grid          learning the suppression on validation (and an out-of-fold check)
  rf_hr_cfg, memory_plans, is_oom              the high-resolution transformer's recipe and its memory fallbacks
  routed_search                                the committee search with size-routed weights
"""
import hashlib
import itertools
import json

import numpy as np

try:   # in the notebook, the helper files sit next to this one
    import pf_yolo as pf
except ImportError:   # pragma: no cover
    from scripts import pf_yolo as pf

NEST_DEFAULTS = {"tau": 0.8, "ratio": 1.5, "beta_in": 1.0, "beta_hold": 1.0}
NEST_GRID = {"tau": [0.6, 0.75, 0.9], "ratio": [1.25, 2.0], "beta_in": [1.0, 0.8, 0.6, 0.4, 0.25, 0.1],
             "beta_hold": [1.0, 0.8, 0.6, 0.4, 0.25, 0.1]}


# ----------------------------------------------------------------------------------------------- nesting
def nest_flags(cls, score, box, tau=0.8, ratio=1.5) -> tuple:
    """For boxes of one image: (inside, holds) boolean arrays. inside[j]: box j lies inside a STRONGER box of its class
    that is at least `ratio` times larger (intersection / area of j >= tau). holds[j]: box j holds a stronger box of
    its class that is at least `ratio` times smaller (intersection / area of that box >= tau). 'Stronger' uses the
    scores given (the scores before any suppression), so the result does not depend on the order of processing."""
    cls = np.asarray(cls, int).reshape(-1)
    s = np.asarray(score, float).reshape(-1)
    B = np.asarray(box, float).reshape(-1, 4)
    n = len(s)
    inside, holds = np.zeros(n, bool), np.zeros(n, bool)
    if n < 2:
        return inside, holds
    area = np.maximum((B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1]), 1e-9)
    ix = np.clip(np.minimum(B[:, None, 2], B[None, :, 2]) - np.maximum(B[:, None, 0], B[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(B[:, None, 3], B[None, :, 3]) - np.maximum(B[:, None, 1], B[None, :, 1]), 0, None)
    inter = ix * iy                                  # [j, i]
    stronger = (s[None, :] > s[:, None]) | ((s[None, :] == s[:, None]) & (np.arange(n)[None, :] < np.arange(n)[:, None]))
    same = cls[:, None] == cls[None, :]
    rel = stronger & same
    # j inside i: i is bigger, and most of j is covered by i
    inside = (rel & (area[None, :] >= ratio * area[:, None]) & (inter / area[:, None] >= tau)).any(1)
    # j holds i: i is smaller, and most of i is covered by j
    holds = (rel & (area[:, None] >= ratio * area[None, :]) & (inter / area[None, :] >= tau)).any(1)
    return inside, holds


def nest_suppress(preds, params) -> dict:
    """A copy of preds ({stem: [(cls, score, [x1, y1, x2, y2])]}) with the score of every box that lies inside a
    stronger, larger box of its class multiplied by beta_in, and of every box that holds a stronger, smaller one
    multiplied by beta_hold (both when both apply). Boxes are re-sorted by the new score."""
    p = {**NEST_DEFAULTS, **(params or {})}
    if p["beta_in"] == 1.0 and p["beta_hold"] == 1.0:
        return {k: list(v) for k, v in preds.items()}
    out = {}
    for stem, P in preds.items():
        if len(P) < 2:
            out[stem] = list(P)
            continue
        c = np.array([d[0] for d in P], int)
        s = np.array([d[1] for d in P], float)
        b = np.array([d[2] for d in P], float)
        a, h = nest_flags(c, s, b, p["tau"], p["ratio"])
        s2 = s * np.where(a, p["beta_in"], 1.0) * np.where(h, p["beta_hold"], 1.0)
        o = np.argsort(-s2, kind="stable")
        out[stem] = [(int(c[k]), float(s2[k]), [float(v) for v in b[k]]) for k in o]
    return out


# ----------------------------------------------------------------------------------------------- fast scoring
def det_table(items, preds, names, small_px2, iou_thr=0.5, max_det=100) -> dict:
    """Every detection of preds (top max_det per image and class), labelled ONCE with the COCO rule of
    pf_yolo.match_records, for all objects and for small objects (area < small_px2). Returns arrays img, cls, score,
    box, tp_all, use_all, tp_small, use_small, and the counted ground truth per class (all, small)."""
    stems = [it["stem"] for it in items]
    rows = {k: [] for k in ("img", "cls", "score", "box", "tp_all", "use_all", "tp_small", "use_small")}
    ngt = {c: [0, 0] for c in names}
    for i, it in enumerate(items):
        P = preds.get(stems[i], [])
        for c in names:
            g = np.array([b[1:5] for b in it["boxes"] if int(b[0]) == c], float).reshape(-1, 4)
            garea = (g[:, 2] - g[:, 0]) * (g[:, 3] - g[:, 1])
            gsmall = garea <= small_px2
            ngt[c][0] += len(g)
            ngt[c][1] += int(gsmall.sum())
            d = sorted([(float(s), list(map(float, b))) for (pc, s, b) in P if int(pc) == c], key=lambda t: -t[0])
            d = d[:max_det]
            if not d:
                continue
            db = np.array([b for _, b in d], float)
            M = pf._iou_matrix(db, g) if len(g) else np.zeros((len(d), 0))
            darea = (db[:, 2] - db[:, 0]) * (db[:, 3] - db[:, 1])
            for tag, ign in (("all", np.zeros(len(g), bool)), ("small", ~gsmall)):
                order = np.argsort(ign, kind="stable")      # counted ground truth first, as pycocotools does
                gi = ign[order]
                Mo = M[:, order]
                used = np.zeros(len(g), bool)
                tp, use = np.zeros(len(d), bool), np.zeros(len(d), bool)
                for k in range(len(d)):
                    best, m = min(iou_thr, 1 - 1e-10), -1
                    for j in range(len(g)):
                        if used[j]:
                            continue
                        if m > -1 and not gi[m] and gi[j]:
                            break
                        if Mo[k, j] < best:
                            continue
                        best, m = Mo[k, j], j
                    if m > -1:
                        used[m] = True
                        tp[k] = use[k] = not gi[m]
                    else:     # an unmatched detection counts when its own area is in the range (pycocotools)
                        use[k] = bool(0.0 <= darea[k] <= (1e18 if tag == "all" else small_px2))
                rows[f"tp_{tag}"].append(tp)
                rows[f"use_{tag}"].append(use)
            rows["img"].append(np.full(len(d), i))
            rows["cls"].append(np.full(len(d), c))
            rows["score"].append(np.array([s for s, _ in d]))
            rows["box"].append(db)
    cat = lambda k, shape, dt: np.concatenate(rows[k]).astype(dt) if rows[k] else np.zeros(shape, dt)
    T = {"img": cat("img", 0, int), "cls": cat("cls", 0, int), "score": cat("score", 0, float),
         "box": cat("box", (0, 4), float), "tp_all": cat("tp_all", 0, bool), "use_all": cat("use_all", 0, bool),
         "tp_small": cat("tp_small", 0, bool), "use_small": cat("use_small", 0, bool),
         "ngt": {int(c): v for c, v in ngt.items()}, "n_images": len(items)}
    return T


def fast_score(T, score=None) -> dict:
    """AP50 (all) and AP50 (small) of the detections in table T for the scores given (default: their own), with each
    detection's true/false label kept as labelled by det_table (re-scoring changes the order, not the labels; the
    exact score is checked afterwards with pf_yolo's matching)."""
    s = T["score"] if score is None else np.asarray(score, float)
    out = {}
    for tag, k in (("AP50", 0), ("AP50_small", 1)):
        aps = []
        for c, n in T["ngt"].items():
            m = (T["cls"] == c) & T[f"use_{'all' if k == 0 else 'small'}"]
            if n[k] <= 0:
                continue
            o = np.argsort(-s[m], kind="stable")
            tp = T[f"tp_{'all' if k == 0 else 'small'}"][m][o].astype(float)
            aps.append(pf._ap_101(tp, 1.0 - tp, float(n[k])))
        out[tag] = float(np.mean(aps)) if aps else 0.0
    out["score"] = 0.5 * (out["AP50"] + out["AP50_small"])
    return out


def _table_flags(T, tau, ratio):
    """inside / holds flags of every detection of table T (per image, all classes together)."""
    inside, holds = np.zeros(len(T["score"]), bool), np.zeros(len(T["score"]), bool)
    order = np.argsort(T["img"], kind="stable")
    img = T["img"][order]
    cuts = np.flatnonzero(np.diff(img)) + 1
    for idx in np.split(order, cuts):
        if len(idx) < 2:
            continue
        a, h = nest_flags(T["cls"][idx], T["score"][idx], T["box"][idx], tau, ratio)
        inside[idx], holds[idx] = a, h
    return inside, holds


def nest_grid(grid=None) -> list:
    g = {**NEST_GRID, **(grid or {})}
    return [dict(zip(g, v)) for v in itertools.product(*(g[k] for k in g))]


def fit_nest(T, grid=None, tol=1e-4) -> dict:
    """The suppression with the best validation score (mean of AP50 and small AP50, fast scoring) over the grid.
    Ties and gains below tol keep the plain committee (beta_in = beta_hold = 1). Returns the parameters, the score
    without and with suppression, and every setting tried."""
    base = fast_score(T)
    best, best_s, rows = dict(NEST_DEFAULTS), base["score"], []
    flags = {}
    for p in nest_grid(grid):
        key = (p["tau"], p["ratio"])
        if key not in flags:
            flags[key] = _table_flags(T, *key)
        a, h = flags[key]
        s2 = T["score"] * np.where(a, p["beta_in"], 1.0) * np.where(h, p["beta_hold"], 1.0)
        r = fast_score(T, s2)
        rows.append({**p, **r, "share inside": float(a.mean()) if len(a) else 0.0,
                     "share holds": float(h.mean()) if len(h) else 0.0})
        if r["score"] > best_s + tol:
            best, best_s = dict(p), r["score"]
    return {"params": best, "plain": base, "fitted_score": best_s, "tried": rows}


def cross_fit_nest(items, preds, names, small_px2, folds=5, seed=0, grid=None) -> dict:
    """An honest validation estimate: the images are split into folds; the suppression is fitted on the other folds
    and applied to each fold; the out-of-fold predictions are scored exactly (pf_yolo's COCO matching), against the
    plain committee on the same images. Returns {plain, out_of_fold, params per fold}."""
    rng = np.random.default_rng(seed)
    fold = rng.permutation(np.arange(len(items)) % folds)
    out, fits = {}, []
    for f in range(folds):
        tr = [it for k, it in enumerate(items) if fold[k] != f]
        te = [it for k, it in enumerate(items) if fold[k] == f]
        T = det_table(tr, {it["stem"]: preds.get(it["stem"], []) for it in tr}, names, small_px2)
        p = fit_nest(T, grid)["params"]
        fits.append(p)
        out.update(nest_suppress({it["stem"]: preds.get(it["stem"], []) for it in te}, p))
    q = lambda P: {"AP50": pf.fast_ap(pf.match_records(items, P, names)),
                   "AP50_small": pf.fast_ap(pf.match_records(items, P, names, (0.0, small_px2)))}
    return {"plain": q(preds), "out_of_fold": q(out), "folds": fits}


def nest_choice(params, check, tol=0.0) -> tuple:
    """Validation decides whether the suppression is used at all: the fitted params if their out-of-fold score (the
    mean of AP50 and small AP50, exact matching; `check` = cross_fit_nest's result) beats the plain committee's on the
    same images by more than tol, else no suppression (NEST_DEFAULTS: both factors 1). Returns (params, used)."""
    sc = lambda r: 0.5 * (float(r["AP50"]) + float(r["AP50_small"]))
    if sc(check["out_of_fold"]) > sc(check["plain"]) + tol:
        return dict(params), True
    return dict(NEST_DEFAULTS), False


def params_key(p) -> str:
    return hashlib.sha1(json.dumps({**NEST_DEFAULTS, **(p or {})}, sort_keys=True).encode()).hexdigest()[:10]


# ----------------------------------------------------------------------------------------------- high-res transformer
def hr_extra(lr_encoder=7.5e-5, warmup_epochs=0.5, min_factor=0.05, expanded_scales=False) -> dict:
    """The train() arguments of the high-resolution stage that differ from RF-DETR's defaults (the base learning rate
    is the run's own 'lr', 5e-5 by default: half of RF-DETR's, as the model starts from a fine-tuned checkpoint):
    a cosine-annealed learning rate (down to min_factor x the start) after a short linear warm-up, the encoder rate
    halved likewise, and the plain multi-scale range (resolution -96 ... +128 px) instead of the expanded one
    (-160 ... +160 px), which keeps the largest training batches inside a T4's memory."""
    return {"lr_scheduler": "cosine", "lr_scheduler_kwargs": {"min_factor": float(min_factor)},
            "warmup_epochs": float(warmup_epochs), "lr_encoder": float(lr_encoder),
            "expanded_scales": bool(expanded_scales)}


def memory_plans(batch=2, grad_accum=8) -> list:
    """Ways to train with the SAME number of images per optimizer step, from the fastest to the leanest:
    [{batch, grad_accum, checkpointing}]. A plan that runs out of GPU memory is replaced by the next one."""
    plans, b, a = [], int(batch), int(grad_accum)
    while b >= 1:
        plans.append({"batch": b, "grad_accum": a, "checkpointing": False})
        if b == 1:
            break
        b, a = b // 2, a * 2
    plans.append({"batch": 1, "grad_accum": int(batch) * int(grad_accum), "checkpointing": True})
    return plans


OOM_MARKERS = ("out of memory", "outofmemoryerror", "cuda error: out of memory", "cublas_status_alloc_failed",
               "cudnn_status_alloc_failed")


def is_oom(text) -> bool:
    t = str(text).lower()
    return any(m in t for m in OOM_MARKERS)


class TailLog:
    """A log function that prints and keeps the last n lines (to read why a training process failed)."""

    def __init__(self, n=400, out=print):
        self.lines, self.n, self.out = [], int(n), out

    def __call__(self, s):
        s = str(s)
        self.out(s)
        self.lines.append(s)
        if len(self.lines) > self.n:
            del self.lines[: len(self.lines) - self.n]

    def text(self):
        return "\n".join(self.lines)


# ----------------------------------------------------------------------------------------------- committee search
def routed_search(score, base, new_member, fusions=("uniform", "global", "size"), tol=5e-4, log=print) -> tuple:
    """The committee search on validation, with size-routed member weights among the choices.
    base: the committee chosen before (a hydra_detr setting {cfg, calibrate}); its score alignment is kept.
    1. the reference (base as it was), the new member alone;
    2. base members + new member x fusions (uniform; one learned weight per member; one per member and size bin);
    3. from the best of 2, drop one old member at a time while the score improves by more than tol.
    score(setting) -> {'score': ...} (cached by the caller). Returns (best setting, every setting tried in order)."""
    try:
        import hydra_detr as hd
    except ImportError:   # pragma: no cover
        from scripts import hydra_detr as hd
    tried, seen = [], set()
    cal = bool(base.get("calibrate"))
    cfg0 = base["cfg"]

    def s(members, fusion):
        x = hd.setting(cfg0, members, cal, fusion)
        r = score(x)
        k = hd.setting_key(x)
        if k not in seen:
            seen.add(k)
            tried.append((x, r))
        return x, r["score"]

    old = [m for m in cfg0["members"] if m != new_member]
    s(old, cfg0.get("fusion", "uniform"))
    s([new_member], "uniform")
    best, best_score = None, -1.0
    for f in fusions:
        x, v = s(old + [new_member], f)
        if v > best_score + 1e-12:
            best, best_score = x, v
    while True:
        mem = best["cfg"]["members"]
        drop = [m for m in mem if m != new_member]
        if len(mem) <= 2 or not drop:
            break
        trials = [s([m for m in mem if m != d], best["cfg"]["fusion"]) for d in drop]
        x, v = max(trials, key=lambda t: t[1])
        if v <= best_score + tol:
            break
        log(f"  dropping a member improves validation: {hd.describe_setting(x)} ({v:.4f})")
        best, best_score = x, v
    top = max(tried, key=lambda t: (t[1]["score"], -len(t[0]["cfg"]["members"])))
    return top[0], tried

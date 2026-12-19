#!/usr/bin/env python3
"""PGZ-YOLO: perspective-guided zoom for small road-damage detection in street-view images.

Used by kaggle/PGZ_YOLO_small_damage.ipynb, which carries this file, scripts/pf_yolo.py and scripts/yolo_compare.py.

What the earlier experiments showed (RDD2022 India, 2 classes, YOLO26n, Kaggle T4, one seed)
  * More pixels help: the native 736 px instead of 640 px raised test AP50 from 0.436 to 0.447 and AP50 on small
    damage (< 1 % of the image area) from 0.320 to 0.339.
  * A stride-4 detection head (YOLO26n-P2) did not help (AP50 0.422, small 0.296), although it found the most small
    objects (AR100 small 0.361): more candidates, but badly ranked.
  * A non-uniform warp towards the far road (PF-YOLO) did not help: it changes the shape of cracks.
  * Error analysis of earlier models: about 42 % of the missed small objects are found with the right class and a
    good box, but with a low score.
  So PGZ-YOLO spends extra pixels only where small damage is likely, enlarges them uniformly (no warp, no new head),
  and lets a second, closer look re-score what the first look was unsure about.

The method (one detector, no new weights; everything below is inference plus how the detector is trained)
  1. Glance: the detector runs on the whole image at native resolution.
  2. Where to look closer: a fixed grid of windows covers the image (side = `crop` of the image side, stride half of
     that; crop 0.5 gives 3 x 3 windows, and any object up to a quarter of the image side fits wholly in one). Each
     window gets
         gain = sum of the capped scores min(s, cand_cap) of the glance's uncertain small detections inside it
                (area <= cand_area of the image, score >= cand_min) that no chosen window covers yet
              + lam * prior,
     where prior is the share of the small TRAINING boxes that lie inside the window (road geometry: small damage is
     far away, near the vanishing point). Windows are taken greedily while gain >= tau, at most K per image. An
     image with nothing uncertain and a weak prior gets no second look.
  3. Zoom: each chosen window is cut from the original image and enlarged to the detector's input size (about 2x for
     crop 0.5), and the SAME detector runs on it. Boxes touching an inner window border (cut objects) and boxes
     larger than zoom_max_area of the image are dropped; the rest are mapped back to the image.
  4. Coverage-aware weighted box fusion: boxes of the glance, the optional flipped glance and the zooms that overlap
     (same class, IoU > fuse_iou) form one cluster (each source keeps its best box). The fused box is the weighted
     mean of the members (weight w_s * score_s), and the fused score is
         sum_s w_s * score_s  /  sum over the sources that SAW the place of w_s,
     where a zoom saw a box only if the box lies inside its window. A box outside every window keeps its glance
     score (plain WBF would lower it), a small object scored 0.2 by the glance and 0.8 by a zoom of weight 2 gets
     (0.2 + 1.6) / 3 = 0.6, and a glance false alarm that a zoom looked at and did not confirm is lowered.
  The detector is trained once, on the full training images plus zoom crops of them (crops around small damage,
  and crops of plain road placed by the prior), so it knows both scales.

Pieces
  grid_windows, window_prior          the windows and the road-geometry prior (training labels only)
  make_zoom_dataset                   the zoom crops for training, next to the original data
  predict_raw, save_raw, load_raw     one GPU pass over a split: glance, flipped glance and every window (cached)
  select_windows, fuse_image, infer   every inference setting is replayed from the cache on the CPU
  quick_scores, grid                  settings are chosen on VALIDATION (AP50 overall and on small damage)
  PGZDetector, pipeline_latency       the real pipeline (an image in, boxes out) and its time per image
  evaluate_config, summary_row        all metrics of one model with one setting, in original image pixels
"""
import hashlib
import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

try:   # in the notebook, the helper files sit next to this one
    import pf_yolo as pf
    import yolo_compare as yc
except ImportError:   # pragma: no cover
    from scripts import pf_yolo as pf
    from scripts import yolo_compare as yc

IMG_EXT = pf.IMG_EXT
POLICIES = ("none", "prior", "cand", "pgz", "all")
INFER_DEFAULTS = {"policy": "pgz", "K": 2, "w_zoom": 2.0, "flip": False, "lam": 0.5, "tau": 0.15,
                  "cand_area": 0.02, "cand_min": 0.02, "cand_cap": 0.5, "zoom_max_area": 0.03, "fuse_iou": 0.55,
                  "border": 0.01, "max_det": 300}
EMPTY6 = np.zeros((0, 6), np.float32)


def infer_cfg(cfg=None) -> dict:
    """An inference setting with every key filled in."""
    c = {**INFER_DEFAULTS, **(cfg or {})}
    if c["policy"] not in POLICIES:
        raise ValueError(f"unknown policy {c['policy']!r}; choose from {POLICIES}")
    c["K"], c["flip"] = int(c["K"]), bool(c["flip"])
    return c


def cfg_key(cfg) -> str:
    return hashlib.sha1(json.dumps(infer_cfg(cfg), sort_keys=True).encode()).hexdigest()[:10]


def describe(cfg) -> str:
    c = infer_cfg(cfg)
    if c["policy"] == "none":
        return "glance only" + (" + flip" if c["flip"] else "")
    k = "all windows" if c["policy"] == "all" else f"{c['policy']}, K={c['K']}"
    return f"zoom ({k}), w_zoom={c['w_zoom']:g}" + (" + flip" if c["flip"] else "")


# ----------------------------------------------------------------------------------------------- windows and prior
def grid_windows(crop=0.5) -> np.ndarray:
    """Normalised windows (x0, y0, x1, y1), row by row from the top left: side `crop`, stride crop / 2."""
    if not 0 < crop <= 1:
        raise ValueError("crop must be in (0, 1]")
    n = 1 if crop >= 1 else int(round((1 - crop) / (crop / 2))) + 1
    pos = np.linspace(0.0, 1.0 - crop, n) if n > 1 else np.zeros(1)
    return np.array([(x, y, x + crop, y + crop) for y in pos for x in pos], float)


def windows_px(windows, W, H) -> np.ndarray:
    return np.round(np.asarray(windows, float).reshape(-1, 4) * [W, H, W, H]).astype(int)   # no windows -> (0, 4)


def _inside(boxes, win, W, H, margin=0.0) -> np.ndarray:
    """True where a box (N x 4, x1 y1 x2 y2) lies inside the window shrunk by `margin` on its inner sides (a side on
    the image border is not shrunk: an object there is not cut by the window)."""
    b = np.asarray(boxes, float).reshape(-1, 4)
    eps_w, eps_h = 1e-6 * W, 1e-6 * H
    x0 = win[0] + margin if win[0] > eps_w else -np.inf
    y0 = win[1] + margin if win[1] > eps_h else -np.inf
    x1 = win[2] - margin if win[2] < W - eps_w else np.inf
    y1 = win[3] - margin if win[3] < H - eps_h else np.inf
    return (b[:, 0] >= x0) & (b[:, 1] >= y0) & (b[:, 2] <= x1) & (b[:, 3] <= y1)


def _yolo_to_xyxy(r) -> np.ndarray:
    r = np.asarray(r, float).reshape(-1, 5)
    return np.c_[r[:, 1] - r[:, 3] / 2, r[:, 2] - r[:, 4] / 2, r[:, 1] + r[:, 3] / 2, r[:, 2] + r[:, 4] / 2]


def window_prior(rows, windows, small_area=0.01) -> np.ndarray:
    """Share of the small boxes (YOLO rows, normalised; area < small_area) that lie wholly inside each window."""
    r = np.asarray(rows, float).reshape(-1, 5)
    s = r[r[:, 3] * r[:, 4] < small_area]
    if not len(s):
        return np.zeros(len(windows))
    b = _yolo_to_xyxy(s)
    return np.array([_inside(b, w, 1.0, 1.0).mean() for w in windows])


# ----------------------------------------------------------------------------------------------- training crops
def crop_labels(rows, win, min_visible=0.3) -> list:
    """YOLO rows of an image -> YOLO rows of the crop `win` (normalised x0, y0, x1, y1). A box is kept, clipped to
    the crop, when at least `min_visible` of its area is inside."""
    x0, y0, x1, y1 = win
    sw, sh = x1 - x0, y1 - y0
    out = []
    for c, xc, yc_, w, h in rows:
        bx1, by1, bx2, by2 = xc - w / 2, yc_ - h / 2, xc + w / 2, yc_ + h / 2
        ix1, iy1, ix2, iy2 = max(bx1, x0), max(by1, y0), min(bx2, x1), min(by2, y1)
        if ix2 <= ix1 or iy2 <= iy1:
            continue
        if (ix2 - ix1) * (iy2 - iy1) < min_visible * max(w * h, 1e-12):
            continue
        out.append((int(c), ((ix1 + ix2) / 2 - x0) / sw, ((iy1 + iy2) / 2 - y0) / sh, (ix2 - ix1) / sw, (iy2 - iy1) / sh))
    return out


def plan_crops(rows, rng, crop=0.5, jitter=0.25, max_crops=2, bg_prob=0.25, prior_pool=None, small_area=0.01) -> list:
    """Normalised crop windows for one training image: around its small boxes (each crop holds a not yet covered
    small box at a random place, size crop * U(1 - jitter, 1 + jitter)), or, for an image without small boxes,
    with probability bg_prob one crop centred near a random small box of other images (the prior)."""
    r = np.asarray(rows, float).reshape(-1, 5)
    small = _yolo_to_xyxy(r[r[:, 3] * r[:, 4] < small_area])
    wins = []

    def side():
        return float(min(1.0, crop * rng.uniform(1 - jitter, 1 + jitter)))

    def place(lo, hi, centre, s):
        lo, hi = max(0.0, lo), min(1.0 - s, hi)
        return float(rng.uniform(lo, hi)) if hi >= lo else float(np.clip(centre - s / 2, 0.0, 1.0 - s))

    if len(small):
        covered = np.zeros(len(small), bool)
        for i in rng.permutation(len(small)):
            if covered[i] or len(wins) >= max_crops:
                continue
            s = side()
            bx1, by1, bx2, by2 = small[i]
            x0 = place(bx2 - s, bx1, (bx1 + bx2) / 2, s)
            y0 = place(by2 - s, by1, (by1 + by2) / 2, s)
            w = (x0, y0, x0 + s, y0 + s)
            wins.append(w)
            covered |= _inside(small, w, 1.0, 1.0)
    elif prior_pool is not None and len(prior_pool) and rng.random() < bg_prob:
        s = side()
        cx, cy = prior_pool[rng.integers(len(prior_pool))] + rng.normal(0, 0.05, 2)
        x0, y0 = float(np.clip(cx - s / 2, 0, 1 - s)), float(np.clip(cy - s / 2, 0, 1 - s))
        wins.append((x0, y0, x0 + s, y0 + s))
    return wins


def _read_rows(path: Path) -> list:
    if not path.exists():
        return []
    return [(int(float(v[0])), *map(float, v[1:5])) for v in (ln.split() for ln in path.read_text().splitlines())
            if len(v) >= 5]


def make_zoom_dataset(data_yaml, out_dir, crop=0.5, jitter=0.25, max_crops=2, bg_prob=0.25, min_visible=0.3,
                      small_area=0.01, seed=0, skip_pattern="_aug", quality=95, workers=8, log=print) -> Path:
    """Zoom crops of the training images (images and labels) in out_dir/train_zoom, and a data.yaml whose train
    set is the original training images PLUS the crops (validation and test stay the original images).
    Deterministic for a given seed; a finished copy is recognised by its marker file and reused."""
    import cv2
    params = {"crop": crop, "jitter": jitter, "max_crops": max_crops, "bg_prob": bg_prob, "min_visible": min_visible,
              "small_area": small_area, "seed": seed, "skip_pattern": skip_pattern}
    idir, d = pf._split_dir(data_yaml, "train")
    ldir = Path(str(idir).replace(f"{os.sep}images", f"{os.sep}labels"))
    files = [p for p in sorted(idir.iterdir()) if p.suffix.lower() in IMG_EXT]
    key = hashlib.sha1((json.dumps(params, sort_keys=True) + f"|{len(files)}|{idir}").encode()).hexdigest()[:10]
    out_dir = Path(out_dir)
    if (out_dir / f".complete_{key}").exists():
        return out_dir / "data.yaml"
    t0 = time.time()
    zi, zl = out_dir / "train_zoom" / "images", out_dir / "train_zoom" / "labels"
    if (out_dir / "train_zoom").exists():
        shutil.rmtree(out_dir / "train_zoom")
    zi.mkdir(parents=True)
    zl.mkdir(parents=True)
    rows_all = np.array(pf.read_yolo_labels(ldir, skip_pattern), float).reshape(-1, 5)
    pool = rows_all[rows_all[:, 3] * rows_all[:, 4] < small_area][:, 1:3]
    rng = np.random.default_rng(seed)
    jobs = []
    for p in files:
        if skip_pattern and skip_pattern in p.stem:
            continue
        rows = _read_rows(ldir / f"{p.stem}.txt")
        wins = plan_crops(rows, rng, crop, jitter, max_crops, bg_prob, pool, small_area)
        if wins:
            jobs.append((p, rows, wins))

    def one(job):
        p, rows, wins = job
        img = cv2.imread(str(p))
        if img is None:
            return []
        H, W = img.shape[:2]
        st = []
        for k, w in enumerate(wins):
            x0, y0, x1, y1 = windows_px([w], W, H)[0]
            wn = (x0 / W, y0 / H, x1 / W, y1 / H)   # the exact pixel window
            lab = crop_labels(rows, wn, min_visible)
            cv2.imwrite(str(zi / f"{p.stem}_z{k}.jpg"), img[y0:y1, x0:x1], [cv2.IMWRITE_JPEG_QUALITY, quality])
            (zl / f"{p.stem}_z{k}.txt").write_text("".join(f"{c} {a:.6f} {b:.6f} {e:.6f} {f:.6f}\n"
                                                           for c, a, b, e, f in lab))
            st.append((len(lab), sum(e * f * (x1 - x0) * (y1 - y0) < small_area * W * H for _, _, _, e, f in lab),
                       W / max(1, x1 - x0)))
        return st

    with ThreadPoolExecutor(workers) as ex:
        stats = [s for st in ex.map(one, jobs) for s in st]
    names = d["names"]

    def absdir(split):
        return str(pf._split_dir(data_yaml, split)[0].resolve())

    with open(out_dir / "data.yaml", "w") as fh:
        fh.write(f"path: {out_dir.resolve()}\ntrain:\n  - {absdir('train')}\n  - {(zi).resolve()}\n"
                 f"val: {absdir('val')}\ntest: {absdir('test')}\nnc: {len(names)}\nnames:\n")
        fh.write("".join(f"  {k}: {v}\n" for k, v in (names.items() if isinstance(names, dict) else enumerate(names))))
    info = {"params": params, "n_train_images": len(files), "n_crops": len(stats),
            "n_crops_with_small": int(sum(1 for s in stats if s[1] > 0)),
            "n_crops_background": int(sum(1 for s in stats if s[0] == 0)),
            "n_boxes": int(sum(s[0] for s in stats)), "n_small_boxes_in_crops": int(sum(s[1] for s in stats)),
            "mean_zoom": float(np.mean([s[2] for s in stats])) if stats else 1.0, "seconds": round(time.time() - t0, 1)}
    (out_dir / "zoom.json").write_text(json.dumps(info, indent=1))
    (out_dir / f".complete_{key}").write_text(json.dumps(info))
    log(f"zoom crops: {info['n_crops']} ({info['n_crops_with_small']} around small damage, "
        f"{info['n_crops_background']} without damage) from {len(files)} training images, in {info['seconds']:.0f} s")
    return out_dir / "data.yaml"


# ----------------------------------------------------------------------------------------------- raw predictions
def _boxes_np(r) -> np.ndarray:
    """An Ultralytics result -> (n, 6) float32 [cls, score, x1, y1, x2, y2] in the input image's pixels."""
    b = r.boxes
    if b is None or len(b) == 0:
        return EMPTY6.copy()
    t = lambda x: x.cpu().numpy() if hasattr(x, "cpu") else np.asarray(x)
    return np.c_[t(b.cls), t(b.conf), t(b.xyxy)].astype(np.float32).reshape(-1, 6)


def unflip(d, W) -> np.ndarray:
    d = np.array(d, np.float32).reshape(-1, 6)
    x1 = W - d[:, 4]
    d[:, 4] = W - d[:, 2]
    d[:, 2] = x1
    return d


def window_dets(d, win, W, H, border=0.01) -> np.ndarray:
    """Detections on a crop -> image pixels, without the boxes that touch an inner border of the window."""
    d = np.array(d, np.float32).reshape(-1, 6)
    d[:, [2, 4]] += win[0]
    d[:, [3, 5]] += win[1]
    m = border * max(win[2] - win[0], win[3] - win[1])
    return d[_inside(d[:, 2:6], win, W, H, m)]


def _prec_kw(half: bool) -> dict:
    if not half:
        return {}
    try:
        from ultralytics.cfg import DEFAULT_CFG_DICT
        if "quantize" in DEFAULT_CFG_DICT:
            return {"quantize": 16}
    except Exception:
        pass
    return {"half": True}


def predict_raw(model, items, imgsz, device, windows, flip=True, conf=0.001, win_conf=0.005, max_det=300,
                win_max_det=100, border=0.01, batch=16, log=print, every=300) -> dict:
    """Glance, flipped glance and every window, for every image of a split, in original image pixels.
    Returns {stems, W, H, windows, g: (N, 7) [img, cls, score, x1, y1, x2, y2], f: same for the flipped glance,
    w: (M, 8) [img, window, cls, score, x1, y1, x2, y2] (boxes cut by an inner window border removed)}."""
    import cv2
    windows = np.asarray(windows, float)
    G, F, Z, Ws, Hs = [], [], [], [], []
    kw = dict(imgsz=imgsz, device=device, verbose=False)
    t0 = time.time()
    for k in range(0, len(items), batch):
        chunk = items[k:k + batch]
        imgs = [cv2.imread(it["file"]) for it in chunk]
        res = model.predict(imgs, conf=conf, max_det=max_det, batch=len(imgs), **kw)
        for i, r in zip(range(k, k + len(chunk)), res):
            d = _boxes_np(r)
            G.append(np.c_[np.full(len(d), i), d])
        if flip:
            res = model.predict([np.ascontiguousarray(im[:, ::-1]) for im in imgs], conf=conf, max_det=max_det,
                                batch=len(imgs), **kw)
            for i, im, r in zip(range(k, k + len(chunk)), imgs, res):
                d = unflip(_boxes_np(r), im.shape[1])
                F.append(np.c_[np.full(len(d), i), d])
        for i, im in zip(range(k, k + len(chunk)), imgs):
            H, W = im.shape[:2]
            Ws.append(W)
            Hs.append(H)
            if not len(windows):   # whole image (and mirror) only
                continue
            wp = windows_px(windows, W, H)
            res = model.predict([im[y0:y1, x0:x1] for x0, y0, x1, y1 in wp], conf=win_conf, max_det=win_max_det,
                                batch=len(wp), **kw)
            for j, (win, r) in enumerate(zip(wp, res)):
                d = window_dets(_boxes_np(r), win, W, H, border)
                Z.append(np.c_[np.full(len(d), i), np.full(len(d), j), d])
        done = min(k + batch, len(items))
        if every and (done // every) != ((done - len(chunk)) // every):
            log(f"  {done}/{len(items)} images ({time.time() - t0:.0f} s)")
    cat = lambda L, w: np.concatenate(L).astype(np.float32) if L else np.zeros((0, w), np.float32)
    return {"stems": [it["stem"] for it in items], "W": Ws, "H": Hs, "windows": windows, "g": cat(G, 7),
            "f": cat(F, 7), "w": cat(Z, 8),
            "meta": {"imgsz": imgsz, "conf": conf, "win_conf": win_conf, "max_det": max_det, "win_max_det": win_max_det,
                     "border": border, "flip": bool(flip), "seconds": round(time.time() - t0, 1)}}


def save_raw(raw: dict, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, g=raw["g"], f=raw["f"], w=raw["w"], windows=raw["windows"],
                        stems=np.array(raw["stems"], dtype=str), W=np.array(raw["W"], int), H=np.array(raw["H"], int),
                        meta=np.array(json.dumps(raw.get("meta", {}))))
    os.replace(tmp, path)


def load_raw(path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {"g": z["g"].reshape(-1, 7), "f": z["f"].reshape(-1, 7), "w": z["w"].reshape(-1, 8),
                "windows": z["windows"], "stems": [str(s) for s in z["stems"]], "W": z["W"].tolist(),
                "H": z["H"].tolist(), "meta": json.loads(str(z["meta"]))}


def _group(a, keys, n) -> list:
    """Rows of `a` grouped by integer `keys` (0..n-1), keeping their order."""
    order = np.argsort(keys, kind="stable")
    a, keys = a[order], keys[order]
    cuts = np.searchsorted(keys, np.arange(1, n))
    return np.split(a, cuts)


def per_image(raw) -> dict:
    """{g: [ (n, 6) per image ], f: [...], w: [[ (n, 6) per window ] per image]} (computed once, kept in raw)."""
    if "_per" not in raw:
        n, nw = len(raw["stems"]), len(raw["windows"])
        g = [x[:, 1:] for x in _group(raw["g"], raw["g"][:, 0].astype(int), n)]
        f = [x[:, 1:] for x in _group(raw["f"], raw["f"][:, 0].astype(int), n)] if len(raw["f"]) else [EMPTY6] * n
        wk = (raw["w"][:, 0].astype(int) * nw + raw["w"][:, 1].astype(int))
        ws = [x[:, 2:] for x in _group(raw["w"], wk, n * nw)]
        raw["_per"] = {"g": g, "f": f, "w": [ws[i * nw:(i + 1) * nw] for i in range(n)], "has_flip": len(raw["f"]) > 0}
    return raw["_per"]


# ----------------------------------------------------------------------------------------------- selection and fusion
def select_windows(g, W, H, windows, prior, cfg) -> list:
    """Indices of the windows to zoom into for one image (g: the glance's detections, (n, 6))."""
    c = infer_cfg(cfg)
    n, K = len(windows), c["K"]
    if c["policy"] == "none" or K <= 0:
        return []
    if c["policy"] == "all":
        return list(range(n))
    prior = np.zeros(n) if prior is None else np.asarray(prior, float)
    if c["policy"] == "prior":
        return [int(j) for j in np.argsort(-prior, kind="stable")[:K]]
    g = np.asarray(g, float).reshape(-1, 6)
    area = (g[:, 4] - g[:, 2]) * (g[:, 5] - g[:, 3])
    m = (area <= c["cand_area"] * W * H) & (g[:, 1] >= c["cand_min"])
    cb, cw = g[m, 2:6], np.minimum(g[m, 1], c["cand_cap"])
    wp = windows_px(windows, W, H)
    inside = np.array([_inside(cb, w, W, H, c["border"] * max(w[2] - w[0], w[3] - w[1])) for w in wp]).reshape(n, -1)
    lam = c["lam"] if c["policy"] == "pgz" else 0.0
    covered, chosen = np.zeros(len(cb), bool), []
    for _ in range(min(K, n)):
        gain = (inside & ~covered).astype(float) @ cw + lam * prior
        gain[chosen] = -np.inf
        j = int(np.argmax(gain))
        if gain[j] < c["tau"]:
            break
        chosen.append(j)
        covered |= inside[j]
    return chosen


def _iou1(box, boxes) -> np.ndarray:
    ix = np.clip(np.minimum(box[2], boxes[:, 2]) - np.maximum(box[0], boxes[:, 0]), 0, None)
    iy = np.clip(np.minimum(box[3], boxes[:, 3]) - np.maximum(box[1], boxes[:, 1]), 0, None)
    inter = ix * iy
    u = (box[2] - box[0]) * (box[3] - box[1]) + (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) - inter
    return np.where(u > 0, inter / np.maximum(u, 1e-12), 0.0)


def _covers(win, box, W, H, zoom_max_area, border) -> bool:
    if win is None:
        return True
    if (box[2] - box[0]) * (box[3] - box[1]) > zoom_max_area * W * H:
        return False
    return bool(_inside(box, win, W, H, border * max(win[2] - win[0], win[3] - win[1]))[0])


def fuse_image(sources, W, H, fuse_iou=0.55, zoom_max_area=0.03, border=0.01, max_det=300) -> np.ndarray:
    """Coverage-aware weighted box fusion of one image. sources: [(dets (n, 6) [cls, score, x1, y1, x2, y2],
    weight, window in pixels or None for a whole-image source)]. Returns (m, 6) sorted by score."""
    if len(sources) == 1:
        d = np.asarray(sources[0][0], np.float32).reshape(-1, 6)
        return d[np.argsort(-d[:, 1], kind="stable")][:max_det]
    ns = len(sources)
    wts = np.array([float(w) for _, w, _ in sources])
    parts = [np.c_[np.full(len(d), s), np.asarray(d, float).reshape(-1, 6)] for s, (d, _, _) in enumerate(sources) if len(d)]
    if not parts:
        return EMPTY6.copy()
    A = np.concatenate(parts)
    A = A[np.argsort(-A[:, 2], kind="stable")]
    out = []
    for c in np.unique(A[:, 1]):
        B = A[A[:, 1] == c]
        fb = np.zeros((len(B), 4))
        best = np.zeros((len(B), ns))
        bbox = np.zeros((len(B), ns, 4))
        k = 0
        for row in B:
            s, sc, box = int(row[0]), row[2], row[3:7]
            j = -1
            if k:
                ious = _iou1(box, fb[:k])
                j = int(np.argmax(ious))
                if ious[j] <= fuse_iou:
                    j = -1
            if j < 0:
                fb[k], best[k, s], bbox[k, s] = box, sc, box
                k += 1
            elif best[j, s] == 0:   # a new source for this cluster; a weaker box of a source already in it is absorbed
                best[j, s], bbox[j, s] = sc, box
                ww = wts * best[j]
                fb[j] = (ww[:, None] * bbox[j]).sum(0) / ww.sum()
        fbk, bk = fb[:k], best[:k]
        seen = bk > 0
        small = (fbk[:, 2] - fbk[:, 0]) * (fbk[:, 3] - fbk[:, 1]) <= zoom_max_area * W * H
        for s, (_, _, win) in enumerate(sources):   # which sources looked at each fused box
            if win is None:
                seen[:, s] = True
            else:
                seen[:, s] |= small & _inside(fbk, win, W, H, border * max(win[2] - win[0], win[3] - win[1]))
        score = (bk * wts).sum(1) / (seen * wts).sum(1)
        out.append(np.c_[np.full(k, c), score, fbk])
    out = np.concatenate(out).astype(np.float32) if out else EMPTY6.copy()
    return out[np.argsort(-out[:, 1], kind="stable")][:max_det]


def image_sources(per, i, W, H, windows, prior, cfg) -> tuple:
    """The fusion sources of image i of a cached split under setting cfg, and the chosen windows."""
    c = infer_cfg(cfg)
    g = per["g"][i]
    sel = select_windows(g, W, H, windows, prior, c)
    src = [(g, 1.0, None)]
    if c["flip"]:
        if not per["has_flip"]:
            raise ValueError("this cache has no flipped glance; predict_raw(..., flip=True)")
        src.append((per["f"][i], 1.0, None))
    wp = windows_px(windows, W, H)
    for j in sel:
        d = per["w"][i][j]
        d = d[(d[:, 4] - d[:, 2]) * (d[:, 5] - d[:, 3]) <= c["zoom_max_area"] * W * H]
        src.append((d, c["w_zoom"], tuple(int(v) for v in wp[j])))
    return src, sel


def infer(raw, prior, cfg) -> tuple:
    """Replay an inference setting on a cached split. Returns (preds {stem: [(cls, score, [x1, y1, x2, y2])]},
    stats {windows_per_image, share_zoomed, passes_per_image})."""
    c = infer_cfg(cfg)
    per = per_image(raw)
    preds, nwin = {}, []
    for i, stem in enumerate(raw["stems"]):
        W, H = raw["W"][i], raw["H"][i]
        src, sel = image_sources(per, i, W, H, raw["windows"], prior, c)
        fused = fuse_image(src, W, H, c["fuse_iou"], c["zoom_max_area"], c["border"], c["max_det"])
        preds[stem] = [(int(r[0]), float(r[1]), [float(v) for v in r[2:6]]) for r in fused]
        nwin.append(len(sel))
    nw = float(np.mean(nwin)) if nwin else 0.0
    return preds, {"windows_per_image": nw, "share_zoomed": float(np.mean(np.array(nwin) > 0)) if nwin else 0.0,
                   "passes_per_image": 1.0 + float(c["flip"]) + nw}


def quick_scores(items, preds, names, small_px2) -> dict:
    """AP50 over all objects and over small objects (area < small_px2), COCO-style (fast, no pycocotools)."""
    ra = pf.match_records(items, preds, names)
    rs = pf.match_records(items, preds, names, (0.0, small_px2))
    return {"AP50": pf.fast_ap(ra), "AP50_small": pf.fast_ap(rs)}


def grid(policies=("prior", "cand", "pgz"), Ks=(1, 2, 3), w_zooms=(1.0, 2.0), base=None) -> list:
    """The settings tried on validation: glance (with and without flip), every policy x K x zoom weight, and all
    windows (the slicing control)."""
    b = dict(base or {})
    out = [{**b, "policy": "none", "flip": False}, {**b, "policy": "none", "flip": True}]
    out += [{**b, "policy": p, "K": k, "w_zoom": w, "flip": False} for p in policies for k in Ks for w in w_zooms]
    out += [{**b, "policy": "all", "K": 99, "w_zoom": w, "flip": False} for w in w_zooms]
    return out


def selection_score(s: dict) -> float:
    """What the validation search maximises: the mean of AP50 over all objects and AP50 on small objects."""
    return 0.5 * (s["AP50"] + s["AP50_small"])


# ----------------------------------------------------------------------------------------------- the real pipeline
class PGZDetector:
    """The deployable pipeline: an image (BGR array) in, fused boxes (n, 6) [cls, score, x1, y1, x2, y2] out."""

    def __init__(self, model, imgsz, windows, prior, cfg, device=0, half=False, conf=0.001, win_conf=0.005,
                 max_det=300, win_max_det=100):
        self.model, self.imgsz, self.device = model, imgsz, device
        self.windows, self.prior, self.cfg = np.asarray(windows, float), prior, infer_cfg(cfg)
        self.conf, self.win_conf, self.max_det, self.win_max_det = conf, win_conf, max_det, win_max_det
        self.prec = _prec_kw(half)

    def _pred(self, imgs, conf, max_det):
        res = self.model.predict(imgs, conf=conf, imgsz=self.imgsz, max_det=max_det, device=self.device, verbose=False,
                                 batch=len(imgs), **self.prec)
        return [_boxes_np(r) for r in res]

    def __call__(self, img):
        c = self.cfg
        H, W = img.shape[:2]
        imgs = [img] + ([np.ascontiguousarray(img[:, ::-1])] if c["flip"] else [])
        out = self._pred(imgs, self.conf, self.max_det)
        src = [(out[0], 1.0, None)]
        if c["flip"]:
            src.append((unflip(out[1], W), 1.0, None))
        sel = select_windows(out[0], W, H, self.windows, self.prior, c)
        if sel:
            wp = windows_px(self.windows, W, H)
            crops = [img[wp[j][1]:wp[j][3], wp[j][0]:wp[j][2]] for j in sel]
            for j, d in zip(sel, self._pred(crops, self.win_conf, self.win_max_det)):
                win = tuple(int(v) for v in wp[j])
                d = window_dets(d, win, W, H, c["border"])
                d = d[(d[:, 4] - d[:, 2]) * (d[:, 5] - d[:, 3]) <= c["zoom_max_area"] * W * H]
                src.append((d, c["w_zoom"], win))
        return fuse_image(src, W, H, c["fuse_iou"], c["zoom_max_area"], c["border"], c["max_det"]), sel


def pipeline_latency(weights, files, imgsz, windows, prior, cfg, device=0, half=True, n=100, warmup=10) -> dict:
    """Time per image of the whole pipeline (detector passes, window choice and fusion; image decoding excluded),
    at batch 1 per pass. Median and mean over n images after `warmup` images."""
    import cv2
    import torch
    from ultralytics import YOLO
    det = PGZDetector(YOLO(str(weights)), imgsz, windows, prior, cfg, device=device, half=half and str(device) != "cpu")
    imgs = [cv2.imread(str(files[i % len(files)])) for i in range(min(len(files), n + warmup))]
    ts, nw = [], []
    cuda = torch.cuda.is_available() and str(device) != "cpu"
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
            "windows_per_image": float(np.mean(nw)), "images": n, "device": str(device),
            "precision": "fp16" if det.prec else "fp32",
            "gpu": torch.cuda.get_device_name(0) if cuda else "cpu"}


def model_cost(weights, imgsz) -> dict:
    """Parameters (fused) and GFLOPs of ONE detector pass at imgsz."""
    from ultralytics import YOLO
    from ultralytics.utils.torch_utils import get_flops
    m = YOLO(str(weights)).model
    net = m.fuse(verbose=False) if hasattr(m, "fuse") else m
    return {"params_M": sum(p.numel() for p in net.parameters()) / 1e6, "GFLOPs_per_pass": float(get_flops(net, imgsz)),
            "imgsz": imgsz, "weights_MB": Path(weights).stat().st_size / 1e6}


# ----------------------------------------------------------------------------------------------- evaluation
def evaluate_config(run, cname, cfg, items, raws, prior, names, out_dir, log=print) -> dict:
    """All metrics of one trained model (its cached predictions `raws` {val, test}) with one inference setting, in
    original image pixels: pycocotools AP / AP50 / AP75 / AR overall, per class and by size (COCO and relative),
    precision / recall / F1 at the confidence chosen on validation and at 0.25, and the zoom statistics.
    Writes out_dir/metrics.json and out_dir/preds_{val,test}.json.gz."""
    c = infer_cfg(cfg)
    out_dir = Path(out_dir)
    res = {"run": run, "config_name": cname, "config": c, "config_key": cfg_key(c), "describe": describe(c),
           "names": {int(k): v for k, v in names.items()}, "space": "original image"}
    preds = {}
    for split in ("val", "test"):
        preds[split], st = infer(raws[split], prior, c)
        res[split] = {"coco": yc.coco_size_metrics(items[split], preds[split], res["names"]), "zoom": st}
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
    log(f"{run} | {cname:12s} test AP50 {T['coco']['all']['AP50']:.3f}  AP50-95 {T['coco']['all']['AP']:.3f} | "
        f"small (<1%): AP {T['relative']['small']['AP']:.3f}  AP50 {T['relative']['small']['AP50']:.3f} | "
        f"{res['test']['zoom']['windows_per_image']:.2f} windows/img")
    return res


def summary_row(m: dict, speed: dict | None = None, cost: dict | None = None) -> dict:
    """One flat row per (run, setting); accuracy on the test split unless the column says val."""
    T, V = m["test"], m["val"]
    c, cr, a = T["coco"]["coco"], T["coco"]["relative"], T["at_conf"]
    name, _, seed = m["run"].rpartition("_s")
    z = T["zoom"]
    row = {"run": m["run"], "experiment": name or m["run"], "seed": seed, "setting": m["config_name"],
           "describe": m["describe"], "passes_per_image": z["passes_per_image"], "windows_per_image": z["windows_per_image"],
           "val_AP50": V["coco"]["coco"]["all"]["AP50"], "val_AP50_95": V["coco"]["coco"]["all"]["AP"],
           "val_AP50_rel_small": V["coco"]["relative"]["small"]["AP50"],
           "AP50": c["all"]["AP50"], "AP75": c["all"]["AP75"], "AP50_95": c["all"]["AP"], "AR100": c["all"]["AR100"],
           "P@conf": a["P"], "R@conf": a["R"], "F1@conf": a["F1"], "conf": m["conf_threshold"]["value"]}
    for n in m["names"].values():
        pc = c["all"]["per_class"].get(n, {})
        row[f"AP50_{n}"], row[f"AP50_95_{n}"] = pc.get("AP50"), pc.get("AP")
    for scheme, tag in ((c, "coco"), (cr, "rel")):
        for b in ("small", "medium", "large"):
            row[f"AP_{tag}_{b}"] = scheme[b]["AP"]
            row[f"AP50_{tag}_{b}"] = scheme[b]["AP50"]
        row[f"AR100_{tag}_small"] = scheme["small"]["AR100"]
    for tag in ("coco", "relative"):
        row[f"recall@conf_{tag}_small"] = a[f"recall_{tag}_small"]
        row[f"detected_{tag}_small"] = f"{a[f'detected_{tag}_small']}/{a[f'n_{tag}_small']}"
    if cost:
        row["params_M"] = cost.get("params_M")
        row["GFLOPs_per_image"] = cost.get("GFLOPs_per_pass", 0) * z["passes_per_image"]
    if speed:
        row["gpu_ms"] = (speed.get("gpu") or {}).get("ms_mean")
        row["cpu_ms"] = (speed.get("cpu") or {}).get("ms_mean")
    return row


def draw_example(img, gt, dets_a, dets_b, windows_b, conf_a, conf_b, colors=((224, 125, 37), (48, 114, 244))):
    """Side-by-side picture: left the glance's boxes (score >= conf_a), right PGZ's boxes (score >= conf_b) and the
    windows it zoomed into (white). Ground truth is drawn thin in green on both."""
    import cv2

    def panel(dets, conf, wins):
        im = img.copy()
        for x0, y0, x1, y1 in wins:
            cv2.rectangle(im, (int(x0), int(y0)), (int(x1), int(y1)), (255, 255, 255), 2, cv2.LINE_AA)
        for c, x1, y1, x2, y2 in gt:
            cv2.rectangle(im, (int(x1), int(y1)), (int(x2), int(y2)), (80, 200, 80), 1, cv2.LINE_AA)
        for c, s, x1, y1, x2, y2 in np.asarray(dets, float).reshape(-1, 6):
            if s >= conf:
                cv2.rectangle(im, (int(x1), int(y1)), (int(x2), int(y2)), colors[int(c) % len(colors)], 2, cv2.LINE_AA)
        return im

    a = panel(dets_a, conf_a, [])
    b = panel(dets_b, conf_b, windows_b)
    return np.hstack([a, np.full((img.shape[0], 12, 3), 255, np.uint8), b])

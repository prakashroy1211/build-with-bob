#!/usr/bin/env python3
"""PF-YOLO: perspective-foveated sampling for small road-damage detection in street-view images.

Used by kaggle/PF_YOLO_small_damage.ipynb, which carries this file and scripts/yolo_compare.py.

Idea
  In images taken from a vehicle on Indian roads, damage lies only on the road. A damage far from the camera,
  near the vanishing point, looks small, and a damage close to the camera looks large. In the training labels of
  RDD2022 India, 99 % of the boxes start below 38 % of the image height, and the small boxes (under 1 % of the image
  area) gather in the band at 50-80 % of the height and around the middle of the width. A detector that resizes
  the whole 720x720 image to 640x640 spends a third of its pixels on sky and buildings and shrinks the far damage.

  PF-YOLO resamples the image before the detector, with a fixed, separable warp learnt from where small damage
  appears in the training labels: rows and columns where small damage is common are magnified, the others are
  compressed, and the image keeps its size. The detector (any YOLO model, unchanged) therefore sees small damage
  larger, at the same compute. Because the warp is separable (x and y are mapped by two monotone 1-D functions), a
  box stays a box: labels are mapped forward for training and predictions are mapped back exactly to the original
  image. The warp has no trainable parameters and costs one remap, which can replace the resize the detector does
  anyway.

  The warp along one axis, with t in [0, 1] the position in the original image:
      s(t)  = sum over small training boxes i of N(t; c_i, sigma_i^2),   sigma_i^2 = h^2 + e_i^2 / 12
              (c_i centre, e_i extent of box i along the axis, h the bandwidth)
      d(t)  = 1 + a * s(t) / max(s)                       (a >= 0 sets the strength)
      F(t)  = integral_0^t d / integral_0^1 d               (warped position of t, monotone, F(0)=0, F(1)=1)
      magnification m(t) = dF/dt = d(t) / mean(d)
  `a` is chosen so that the largest magnification equals `max_mag` (for example 2.0), but never so large that the
  smallest magnification falls below `min_mag` (for example 0.35).

Pieces
  fit_warp            build the warp from a training label folder (mode "xy", "y" or "none")
  SeparableWarp       forward / inverse maps, image warp, box warp and unwarp, a torch sampling grid
  warp_dataset        write a warped copy of a YOLO dataset (images and labels) for training
  predict_items_pf    predict on warped images and map the boxes back to the original image
  evaluate_pf_run     all metrics in ORIGINAL image coordinates, the same code for the baseline (identity warp)
  fast_ap / paired_bootstrap   AP50 overall and on small objects, and a 95 % interval for the difference of two runs
"""
import contextlib
import gzip
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

try:   # in the notebook, yolo_compare.py sits next to this file
    import yolo_compare as yc
except ImportError:   # pragma: no cover
    from scripts import yolo_compare as yc

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")


# ----------------------------------------------------------------------------------------------- the warp
def _axis_map(centers, extents, n=1024, bandwidth=0.04, max_mag=2.0, min_mag=0.35):
    """Forward map F on the grid t_k = k/n (k = 0..n) for one axis, and what was achieved."""
    t = (np.arange(n) + 0.5) / n
    centers, extents = np.asarray(centers, float), np.asarray(extents, float)
    if max_mag <= 1.0 or centers.size == 0:
        return np.linspace(0.0, 1.0, n + 1), {"a": 0.0, "max_mag": 1.0, "min_mag": 1.0}
    sig = np.sqrt(bandwidth ** 2 + extents ** 2 / 12.0)
    s = np.zeros(n)
    for k in range(0, centers.size, 2048):   # blocks keep memory small
        c, g = centers[k:k + 2048, None], sig[k:k + 2048, None]
        s += (np.exp(-0.5 * ((t[None, :] - c) / g) ** 2) / g).sum(0)
    s = s / s.max()
    m = float(s.mean())
    a = (max_mag - 1.0) / (1.0 - max_mag * m) if max_mag * m < 1.0 else np.inf   # max(d)/mean(d) = max_mag
    if min_mag > 0:
        a = min(a, (1.0 / min_mag - 1.0) / m)                                       # min(d)/mean(d) >= min_mag
    d = 1.0 + a * s
    F = np.concatenate([[0.0], np.cumsum(d)])
    F /= F[-1]
    mag = d / d.mean()
    return F, {"a": float(a), "max_mag": float(mag.max()), "min_mag": float(mag.min()),
               "peak_at": float(t[int(np.argmax(mag))])}


class SeparableWarp:
    """x' = Fx(x), y' = Fy(y) on normalised coordinates; Fx, Fy are monotone and sampled on a regular grid."""

    def __init__(self, fx, fy, meta=None):
        # stored with 7 decimals, so a warp and its JSON copy are identical (same key, same images)
        self.fx, self.fy = np.round(np.asarray(fx, float), 7), np.round(np.asarray(fy, float), 7)
        self.gx = np.linspace(0.0, 1.0, self.fx.size)
        self.gy = np.linspace(0.0, 1.0, self.fy.size)
        self.meta = dict(meta or {})
        self._maps = {}

    # ---- construction / storage
    @classmethod
    def identity(cls, n=1024):
        g = np.linspace(0.0, 1.0, n + 1)
        return cls(g, g, {"mode": "none"})

    @property
    def is_identity(self) -> bool:
        return self.meta.get("mode") == "none" or (np.allclose(self.fx, self.gx, atol=1e-6) and
                                                    np.allclose(self.fy, self.gy, atol=1e-6))

    def to_json(self) -> str:
        return json.dumps({"fx": self.fx.tolist(), "fy": self.fy.tolist(),
                           "meta": self.meta})

    @classmethod
    def from_json(cls, s: str):
        d = json.loads(s)
        return cls(d["fx"], d["fy"], d.get("meta"))

    def key(self) -> str:
        return hashlib.sha1(json.dumps([self.fx.tolist(), self.fy.tolist()]).encode()).hexdigest()[:10]

    # ---- 1-D maps (normalised coordinates)
    def fwd_x(self, t):
        return np.interp(t, self.gx, self.fx)

    def fwd_y(self, t):
        return np.interp(t, self.gy, self.fy)

    def inv_x(self, u):
        return np.interp(u, self.fx, self.gx)

    def inv_y(self, u):
        return np.interp(u, self.fy, self.gy)

    def magnification(self, axis="y", n=256):
        t = (np.arange(n) + 0.5) / n
        g, f = (self.gx, self.fx) if axis == "x" else (self.gy, self.fy)
        return t, np.interp(t, (g[1:] + g[:-1]) / 2, np.diff(f) / np.diff(g))

    # ---- images
    def maps(self, w_in, h_in, w_out=None, h_out=None):
        """cv2.remap maps: output pixel (i, j) samples the input at (map_x[i, j], map_y[i, j])."""
        w_out, h_out = w_out or w_in, h_out or h_in
        k = (w_in, h_in, w_out, h_out)
        if k not in self._maps:
            xs = self.inv_x((np.arange(w_out) + 0.5) / w_out) * w_in - 0.5
            ys = self.inv_y((np.arange(h_out) + 0.5) / h_out) * h_in - 0.5
            mx, my = np.meshgrid(xs.astype(np.float32), ys.astype(np.float32))
            self._maps[k] = (mx, my)
        return self._maps[k]

    def warp_image(self, img, out_size=None):
        """Warp an HxWxC image (numpy, as read by cv2). out_size=(w, h) also resizes in the same step."""
        import cv2
        if self.is_identity and out_size is None:
            return img
        h, w = img.shape[:2]
        mx, my = self.maps(w, h, *(out_size or (w, h)))
        return cv2.remap(img, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def torch_grid(self, h_out, w_out):
        """Sampling grid (1, h_out, w_out, 2) for torch.nn.functional.grid_sample(align_corners=False): the warp as a
        layer in front of the detector, for deployment on the GPU."""
        import torch
        xs = 2.0 * self.inv_x((np.arange(w_out) + 0.5) / w_out) - 1.0
        ys = 2.0 * self.inv_y((np.arange(h_out) + 0.5) / h_out) - 1.0
        gx, gy = np.meshgrid(xs, ys)
        return torch.from_numpy(np.stack([gx, gy], -1)[None].astype(np.float32))

    # ---- boxes
    def warp_yolo(self, rows):
        """[(cls, xc, yc, w, h)] normalised -> the same boxes in the warped image (normalised)."""
        out = []
        for c, xc, yc_, w, h in rows:
            x1, x2 = self.fwd_x(np.clip([xc - w / 2, xc + w / 2], 0, 1))
            y1, y2 = self.fwd_y(np.clip([yc_ - h / 2, yc_ + h / 2], 0, 1))
            out.append((c, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1))
        return out

    def unwarp_xyxy(self, boxes, w_out, h_out, w_in, h_in):
        """Boxes [x1, y1, x2, y2] in pixels of the warped image (size w_out x h_out) -> pixels of the original image."""
        b = np.asarray(boxes, float).reshape(-1, 4)
        if b.size == 0:
            return b
        return np.stack([self.inv_x(np.clip(b[:, 0] / w_out, 0, 1)) * w_in, self.inv_y(np.clip(b[:, 1] / h_out, 0, 1)) * h_in,
                         self.inv_x(np.clip(b[:, 2] / w_out, 0, 1)) * w_in, self.inv_y(np.clip(b[:, 3] / h_out, 0, 1)) * h_in], 1)


def read_yolo_labels(label_dir, skip_pattern="_aug"):
    """All boxes [(cls, xc, yc, w, h)] of a YOLO label folder; files whose name contains skip_pattern (the copies
    made by oversampling) are left out, so every real image counts once."""
    rows = []
    for f in sorted(Path(label_dir).glob("*.txt")):
        if skip_pattern and skip_pattern in f.stem:
            continue
        for line in f.read_text().splitlines():
            v = line.split()
            if len(v) >= 5:
                rows.append((int(float(v[0])), *map(float, v[1:5])))
    return rows


def fit_warp(label_dir, mode="xy", max_mag_y=2.0, max_mag_x=1.5, min_mag=0.35, bandwidth=0.04, small_area=0.01,
             n=1024, skip_pattern="_aug") -> SeparableWarp:
    """The PF warp from the small boxes (area < small_area of the image) of a training label folder.
    mode: "xy" (both axes), "y" (rows only, the perspective axis) or "none" (identity)."""
    if mode == "none":
        return SeparableWarp.identity(n)
    rows = np.array(read_yolo_labels(label_dir, skip_pattern), float).reshape(-1, 5)
    small = rows[rows[:, 3] * rows[:, 4] < small_area]
    if len(small) < 20:
        raise ValueError(f"only {len(small)} small boxes in {label_dir}: too few to fit the warp")
    fy, iy = _axis_map(small[:, 2], small[:, 4], n, bandwidth, max_mag_y, min_mag)
    if mode == "xy":
        fx, ix = _axis_map(small[:, 1], small[:, 3], n, bandwidth, max_mag_x, min_mag)
    elif mode == "y":
        fx, ix = np.linspace(0.0, 1.0, n + 1), {"a": 0.0, "max_mag": 1.0, "min_mag": 1.0}
    else:
        raise ValueError(f"unknown warp mode {mode!r}")
    meta = {"mode": mode, "max_mag_y": max_mag_y, "max_mag_x": max_mag_x, "min_mag": min_mag, "bandwidth": bandwidth,
            "small_area": small_area, "n_small_boxes": int(len(small)), "n_boxes": int(len(rows)), "x": ix, "y": iy}
    return SeparableWarp(fx, fy, meta)


def box_magnification(warp: SeparableWarp, rows, small_area=0.01) -> dict:
    """How much larger (in width x height, as a linear factor) the boxes become in the warped image."""
    if not rows:
        return {}
    r = np.array(rows, float).reshape(-1, 5)
    w = np.array(warp.warp_yolo([tuple(x) for x in r]), float)
    lin = np.sqrt(np.maximum(w[:, 3] * w[:, 4], 1e-12) / np.maximum(r[:, 3] * r[:, 4], 1e-12))
    sm = r[:, 3] * r[:, 4] < small_area
    q = lambda v: {"mean": float(v.mean()), "median": float(np.median(v)), "p10": float(np.quantile(v, 0.1)),
                   "p90": float(np.quantile(v, 0.9)), "n": int(v.size)} if v.size else {}
    return {"small": q(lin[sm]), "other": q(lin[~sm]), "all": q(lin)}


# ----------------------------------------------------------------------------------------------- data
def _yaml(path):
    import yaml
    with open(path) as fh:
        return yaml.safe_load(fh)


def _split_dir(data_yaml, split):
    d = _yaml(data_yaml)
    base = Path(d.get("path") or Path(data_yaml).parent)
    if not base.is_absolute():
        base = Path(data_yaml).parent / base
    return base / d[split], d


def label_dir(data_yaml, split="train") -> Path:
    """The label folder of a split of an Ultralytics data.yaml."""
    idir, _ = _split_dir(data_yaml, split)
    return Path(str(idir).replace(f"{os.sep}images", f"{os.sep}labels"))


def warp_dataset(data_yaml, out_dir, warp: SeparableWarp, splits=("train", "val", "test"), quality=95, workers=8,
                 log=print) -> Path:
    """Write the warped copy of a YOLO dataset to out_dir (images warped, labels mapped) and return its data.yaml.
    Done once per warp: a finished copy is recognised by its marker file."""
    import cv2
    out_dir = Path(out_dir)
    marker = out_dir / f".complete_{warp.key()}"
    if marker.exists():
        return out_dir / "data.yaml"
    t0 = time.time()
    names = None
    for split in splits:
        idir, d = _split_dir(data_yaml, split)
        names = d["names"]
        ldir = Path(str(idir).replace(f"{os.sep}images", f"{os.sep}labels"))
        oi, ol = out_dir / split / "images", out_dir / split / "labels"
        oi.mkdir(parents=True, exist_ok=True)
        ol.mkdir(parents=True, exist_ok=True)
        files = [p for p in sorted(idir.iterdir()) if p.suffix.lower() in IMG_EXT]

        def one(p):
            img = cv2.imread(str(p))
            if img is None:
                return 0
            ext = p.suffix.lower()
            params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext in (".jpg", ".jpeg") else []
            cv2.imwrite(str(oi / p.name), warp.warp_image(img), params)
            lab = ldir / f"{p.stem}.txt"
            rows = []
            if lab.exists():
                rows = [(int(float(v[0])), *map(float, v[1:5])) for v in (ln.split() for ln in lab.read_text().splitlines())
                        if len(v) >= 5]
            (ol / f"{p.stem}.txt").write_text("".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n"
                                                      for c, x, y, w, h in warp.warp_yolo(rows)))
            return 1

        with ThreadPoolExecutor(workers) as ex:
            n = sum(ex.map(one, files))
        log(f"warped {split}: {n} images")
    with open(out_dir / "data.yaml", "w") as fh:
        fh.write(f"path: {out_dir}\n" + "".join(f"{s}: {s}/images\n" for s in splits) + f"nc: {len(names)}\nnames:\n")
        items = names.items() if isinstance(names, dict) else enumerate(names)
        fh.write("".join(f"  {k}: {v}\n" for k, v in items))
    (out_dir / "warp.json").write_text(warp.to_json())
    marker.write_text(f"{time.time() - t0:.0f} s\n")
    return out_dir / "data.yaml"


# ----------------------------------------------------------------------------------------------- prediction
def predict_items_pf(model, items, warp: SeparableWarp, imgsz, device, conf=0.001, iou=0.7, max_det=300, batch=16) -> dict:
    """stem -> [(cls, score, [x1, y1, x2, y2])] in ORIGINAL-image pixels: each image is warped, the model predicts on
    the warped image, and the boxes are mapped back. With the identity warp this is plain prediction."""
    import cv2
    if warp is None or warp.is_identity:
        return yc.predict_items(model, items, imgsz, device, conf=conf, iou=iou, max_det=max_det, batch=batch)
    out = {}
    for k in range(0, len(items), batch):
        chunk = items[k:k + batch]
        imgs = [warp.warp_image(cv2.imread(it["file"])) for it in chunk]
        res = model.predict(imgs, conf=conf, iou=iou, imgsz=imgsz, max_det=max_det, device=device, verbose=False,
                            batch=len(chunk))
        for it, im, r in zip(chunk, imgs, res):
            b = r.boxes
            h, w = im.shape[:2]
            xy = warp.unwarp_xyxy(b.xyxy.cpu().numpy(), w, h, it["W"], it["H"])
            out[it["stem"]] = [(int(c), float(s), [float(v) for v in box]) for c, s, box in zip(b.cls.tolist(), b.conf.tolist(), xy)]
    return out


def save_preds(preds: dict, path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    slim = {s: [[c, round(sc, 5), [round(v, 1) for v in b]] for c, sc, b in P] for s, P in preds.items()}
    with gzip.open(path, "wt") as fh:
        json.dump(slim, fh)


def load_preds(path: Path) -> dict:
    with gzip.open(path, "rt") as fh:
        return {s: [(int(c), float(sc), list(b)) for c, sc, b in P] for s, P in json.load(fh).items()}


def warp_ms(warp: SeparableWarp, files, n=100, out_size=None) -> float:
    """Median CPU time (ms) of one warp (cv2.remap) of an original image."""
    import cv2
    if warp is None or warp.is_identity or not files:
        return 0.0
    imgs = [cv2.imread(str(files[i % len(files)])) for i in range(min(n, 20))]
    warp.warp_image(imgs[0], out_size)   # builds the maps once
    ts = []
    for i in range(n):
        t = time.perf_counter()
        warp.warp_image(imgs[i % len(imgs)], out_size)
        ts.append((time.perf_counter() - t) * 1000)
    return float(np.median(ts))


# ----------------------------------------------------------------------------------------------- fast AP + bootstrap
def _iou_matrix(a, b):
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = ix * iy
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    u = aa[:, None] + bb[None, :] - inter
    return np.where(u > 0, inter / np.maximum(u, 1e-12), 0.0)


def match_records(items, preds, names, area_rng=None, iou_thr=0.5, max_det=100):
    """COCO-style matching at one IoU threshold, per image and class, for one area range (None = all objects).
    Ground truth outside the range is 'ignored': a detection matched to it counts neither way, and an unmatched
    detection whose own area is outside the range is ignored too (pycocotools' rule).
    Returns per class: det arrays (image index, score, tp, counted) and the number of counted GT per image."""
    lo, hi = area_rng or (0.0, 1e18)
    recs = {c: {"img": [], "score": [], "tp": [], "use": []} for c in names}
    ngt = {c: np.zeros(len(items), int) for c in names}
    for i, it in enumerate(items):
        P = preds.get(it["stem"], [])
        for c in names:
            g = [b for (gc, *b) in it["boxes"] if gc == c]
            garea = np.array([(b[2] - b[0]) * (b[3] - b[1]) for b in g])
            gign = (garea < lo) | (garea > hi) if g else np.zeros(0, bool)   # pycocotools: both ends inclusive
            ngt[c][i] = int((~gign).sum()) if g else 0
            d = sorted([(s, b) for (pc, s, b) in P if pc == c], key=lambda t: -t[0])[:max_det]
            if not d:
                continue
            order = np.argsort(gign, kind="stable")           # counted GT first, as in pycocotools
            gb = [g[j] for j in order]
            gi = gign[order] if g else gign
            ious = _iou_matrix([b for _, b in d], gb) if g else np.zeros((len(d), 0))
            used = np.zeros(len(gb), bool)
            for k, (s, b) in enumerate(d):
                best, m = min(iou_thr, 1 - 1e-10), -1
                for j in range(len(gb)):
                    if used[j]:
                        continue
                    if m > -1 and not gi[m] and gi[j]:          # already matched a counted GT; stop at ignored ones
                        break
                    if ious[k, j] < best:
                        continue
                    best, m = ious[k, j], j
                if m > -1:
                    used[m] = True
                    tp, use = (not gi[m]), (not gi[m])
                else:
                    a = (b[2] - b[0]) * (b[3] - b[1])
                    tp, use = False, (lo <= a <= hi)
                recs[c]["img"].append(i)
                recs[c]["score"].append(s)
                recs[c]["tp"].append(tp)
                recs[c]["use"].append(use)
    out = {}
    for c in names:
        r = recs[c]
        o = np.argsort(-np.asarray(r["score"], float), kind="stable")
        out[c] = {"img": np.asarray(r["img"], int)[o], "score": np.asarray(r["score"], float)[o],
                  "tp": np.asarray(r["tp"], bool)[o], "use": np.asarray(r["use"], bool)[o], "ngt": ngt[c]}
    return out


def _ap_101(tp_w, fp_w, n_gt):
    """COCO 101-point interpolated AP from weighted TP/FP counts in descending-score order."""
    if n_gt <= 0:
        return np.nan
    tp, fp = np.cumsum(tp_w), np.cumsum(fp_w)
    rec = tp / n_gt
    prec = tp / np.maximum(tp + fp, 1e-12)
    prec = np.maximum.accumulate(prec[::-1])[::-1] if prec.size else prec
    rs = np.linspace(0, 1, 101)
    idx = np.searchsorted(rec, rs, side="left")
    q = np.where(idx < prec.size, prec[np.minimum(idx, max(prec.size - 1, 0))] if prec.size else 0.0, 0.0)
    return float(q.mean())


def fast_ap(recs, weights=None) -> float:
    """Mean over classes of AP from match_records; weights (one per image) give a bootstrap resample."""
    aps = []
    for c, r in recs.items():
        w = np.ones(r["ngt"].size) if weights is None else weights
        u = r["use"]
        dw = w[r["img"][u]]
        tp = r["tp"][u]
        a = _ap_101(dw * tp, dw * (~tp), float((w * r["ngt"]).sum()))
        if not np.isnan(a):
            aps.append(a)
    return float(np.mean(aps)) if aps else float("nan")


def paired_bootstrap(items, preds_a, preds_b, names, small_px2, n=1000, seed=0) -> dict:
    """AP50 (all objects, and small objects with area < small_px2) of runs A and B on the same images, and the 95 %
    interval of B - A over n image resamples (the same resample for both runs)."""
    rng = np.random.default_rng(seed)
    out = {}
    for tag, area in (("AP50", None), ("AP50_small", (0.0, small_px2))):
        ra, rb = match_records(items, preds_a, names, area), match_records(items, preds_b, names, area)
        a, b = fast_ap(ra), fast_ap(rb)
        diffs = []
        for _ in range(n):
            w = np.bincount(rng.integers(0, len(items), len(items)), minlength=len(items)).astype(float)
            diffs.append(fast_ap(rb, w) - fast_ap(ra, w))
        diffs = np.array(diffs)
        lo, hi = np.nanquantile(diffs, [0.025, 0.975])
        out[tag] = {"A": a, "B": b, "diff": b - a, "ci95": [float(lo), float(hi)],
                    "p_B_not_better": float(np.mean(diffs <= 0))}
    return out


# ----------------------------------------------------------------------------------------------- evaluation
def evaluate_pf_run(run: str, cfg: dict, sync, warp: SeparableWarp, log=print) -> dict:
    """Everything for one trained run, in ORIGINAL image coordinates; writes <run>/eval/metrics.json and the
    predictions, and pushes them. cfg: data (the data the model was trained on, warped or not), data_orig (the
    original data), runs, imgsz, device, latency_gpu_images, latency_cpu_images."""
    from ultralytics import YOLO
    warp = warp or SeparableWarp.identity()
    run_dir = Path(cfg["runs"]) / run
    best = run_dir / "weights" / "best.pt"
    ev = run_dir / "eval"
    ev.mkdir(parents=True, exist_ok=True)
    m = YOLO(str(best))
    names = {int(k): v for k, v in m.names.items()}
    res = {"run": run, "names": names, "space": "original image", "warp": warp.meta,
           "train": json.loads((run_dir / "train_done.json").read_text()) if (run_dir / "train_done.json").exists() else {},
           "info": json.loads((run_dir / "run_info.json").read_text()) if (run_dir / "run_info.json").exists() else {}}
    items = {s: yc.split_items(cfg["data_orig"], s) for s in ("val", "test")}
    preds = {}
    for split in ("val", "test"):
        # Ultralytics' own validation, on the data the model was trained on (warped images and labels for PF runs):
        # PR curves and confusion matrices; its numbers are in the model's (warped) space, so they are kept apart
        r = m.val(data=str(cfg["data"]), split=split, imgsz=cfg["imgsz"], batch=cfg.get("eval_batch", 16), conf=0.001,
                  iou=0.7, device=cfg["device"], plots=True, project=str(ev), name=split, exist_ok=True, verbose=False)
        b = r.box
        res[split] = {"ultralytics_model_space": {"P": float(b.mp), "R": float(b.mr), "mAP50": float(b.map50),
                                                  "mAP50_95": float(b.map)}}
        preds[split] = predict_items_pf(m, items[split], warp, cfg["imgsz"], cfg["device"])
        save_preds(preds[split], ev / f"preds_{split}.json.gz")
        res[split]["coco"] = yc.coco_size_metrics(items[split], preds[split], names)
    dv, gv = yc.match(items["val"], preds["val"])
    t, f1 = yc.best_f1_threshold(dv, len(gv))
    res["conf_threshold"] = {"value": t, "chosen_on": "val", "val_F1": f1}
    for split in ("val", "test"):
        d, g = (dv, gv) if split == "val" else yc.match(items["test"], preds["test"])
        res[split]["at_conf"] = yc.at_threshold(d, g, t, names)
        res[split]["at_conf_0.25"] = yc.at_threshold(d, g, 0.25, names)
    rows = [(c, (x1 + x2) / 2 / it["W"], (y1 + y2) / 2 / it["H"], (x2 - x1) / it["W"], (y2 - y1) / it["H"])
            for it in items["test"] for c, x1, y1, x2, y2 in it["boxes"]]
    res["warp_box_magnification_test"] = box_magnification(warp, rows)
    # cost: the detector on (warped) test images, plus the warp itself
    test_files = [str(p) for p in sorted(_split_dir(cfg["data"], "test")[0].iterdir()) if p.suffix.lower() in IMG_EXT]
    e = yc.efficiency(best, cfg["imgsz"], cfg["device"], test_files, cfg.get("latency_gpu_images", 200),
                      cfg.get("latency_cpu_images", 30))
    e["warp_cpu_ms"] = warp_ms(warp, [it["file"] for it in items["test"]])
    for k in [k for k in e if k.endswith("_total_ms")]:
        e[k.replace("_total_ms", "_total_with_warp_ms")] = e[k] + e["warp_cpu_ms"]
    res["efficiency"] = e
    res["versions"] = yc.versions()
    (ev / "metrics.json").write_text(json.dumps(res, indent=1, default=float))
    sync.push(run_dir, run, ("eval/metrics.json", "eval/preds_*.json.gz", "eval/*/*.png", "eval/*/*.jpg"),
              f"{run}: evaluated", block=True)
    log(f"{run}: evaluated")
    return res


def summary_row(m: dict) -> dict:
    """One flat row per evaluated run; every accuracy number is in original-image coordinates (test split unless
    the column says val)."""
    T, V = m["test"], m["val"]
    c, cr = T["coco"]["coco"], T["coco"]["relative"]
    e, a, info = m.get("efficiency", {}), T["at_conf"], m.get("info", {})
    name, _, seed = m["run"].rpartition("_s")
    row = {"run": m["run"], "experiment": name or m["run"], "seed": seed, "base": info.get("base"),
           "warp": (m.get("warp") or {}).get("mode", "none"), "imgsz": e.get("imgsz"),
           "params_M": e.get("params_M"), "GFLOPs": e.get("GFLOPs"),
           "gpu_fp16_ms": e.get("gpu_fp16_total_with_warp_ms"), "cpu_ms": e.get("cpu_fp32_total_with_warp_ms"),
           "warp_ms": e.get("warp_cpu_ms"),
           "val_AP50_95": V["coco"]["coco"]["all"]["AP"], "val_AP50": V["coco"]["coco"]["all"]["AP50"],
           "val_AP_rel_small": V["coco"]["relative"]["small"]["AP"],
           "AP50": c["all"]["AP50"], "AP75": c["all"]["AP75"], "AP50_95": c["all"]["AP"],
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
    mag = (m.get("warp_box_magnification_test") or {}).get("small") or {}
    row["small_box_magnification"] = mag.get("mean")
    tr = m.get("train") or {}
    row.update({"epochs_run": tr.get("epochs_run"), "best_epoch": tr.get("best_epoch"), "train_hours": tr.get("train_hours"),
                "copied_from": tr.get("copied_from")})
    return row


# ----------------------------------------------------------------------------------------------- baseline reuse
def import_compare_run(src, src_run, dst_dir: Path, want: dict, log=print) -> bool:
    """Copy a finished run of the comparison notebook (repo `src`, a HubSync) into dst_dir when its settings match
    `want` (epochs, imgsz, batch, seed, patience), so the baseline is not trained twice. Returns True if copied."""
    files = src.files(refresh=True)
    if f"{src_run}/train_done.json" not in files or f"{src_run}/weights/best.pt" not in files:
        return False
    dst_dir = Path(dst_dir)
    tmp = dst_dir.parent / f"_check_{src_run}"
    td = src.download(f"{src_run}/train_done.json", tmp / "train_done.json")
    src.download(f"{src_run}/args.yaml", tmp / "args.yaml")
    info = json.loads(Path(td).read_text())
    args = _yaml(tmp / "args.yaml") if (tmp / "args.yaml").exists() else {}
    have = {"epochs": info.get("epochs_planned"), "imgsz": info.get("imgsz"), "batch": info.get("batch"),
            "seed": info.get("seed"), "patience": args.get("patience")}
    diff = {k: (have.get(k), v) for k, v in want.items() if have.get(k) is not None and have.get(k) != v}
    if diff:
        log(f"comparison run {src_run} was trained with other settings {diff}; training the baseline again")
        return False
    for rel in ("weights/best.pt", "results.csv", "args.yaml", "train_done.json"):
        src.download(f"{src_run}/{rel}", dst_dir / rel)
    info["copied_from"] = f"{src.repo}/{src_run}"
    (dst_dir / "train_done.json").write_text(json.dumps(info, indent=1))
    log(f"baseline: using the trained {src_run} from {src.repo} (same settings), evaluating it here")
    return True


with contextlib.suppress(Exception):   # quiet the warnings of the YAML reader in old environments
    import yaml  # noqa: F401

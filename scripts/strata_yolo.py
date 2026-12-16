#!/usr/bin/env python3
"""STRATA-YOLO: committee self-training with perspective-size-STRATified pseudo-labels and scale-Adaptive consensus,
for small road damage in Indian street-view images.

Used by kaggle/STRATA_YOLO_small_damage.ipynb, which carries this file and scripts/sparc_yolo.py, prism_yolo.py,
pgz_yolo.py, pf_yolo.py and yolo_compare.py.

What the earlier notebooks showed (RDD2022 India, 2 classes, Kaggle T4, seed 0, test split, original pixels,
pycocotools; "small" = under 1 % of the image area, 337 test boxes)
  * One YOLO26n at 736 px: 0.455 AP50, 0.345 small AP50. Zoom + flip views: 0.480 / 0.366 (PGZ).
  * A committee of five different detectors (YOLO26n, YOLO26s, zoom-trained YOLO26n, YOLO26n at 1024 px, YOLO11n),
    each looking at the image and its mirror image, fused with PRISM's coverage-aware mean: 0.520 / 0.404 (SPARC).
    The best result so far, +6.4 / +5.8 points over one pass (significant).
  * Every way of fitting the fusion on validation (a learnt re-scorer, member weights, routing by size) failed to beat
    the plain mean on validation. There are only about 900 true detections in the validation split.
  * The committee is saturated: the best 4-, 5- and 6-member subsets are within 0.5 points on validation.
  * Capacity (YOLO26s) and resolution (1024 px) do not help one detector. Training data is the limit.

The method
  1. Teacher: the SPARC committee, as chosen on validation by the SPARC notebook (no new training).
  2. Unlabelled pool: the 1,959 official RDD2022 India test images. They come from the same cameras and roads, but
     RDD2022 never released their labels, so they are in none of our splits. A pool image that is a near-duplicate
     frame of a validation or test image (64 x 64 grey correlation >= r_min) is left out, so no student ever trains on
     a copy of a test image, not even with machine labels.
  3. Stratified pseudo-labels (new): the teacher labels the pool. A single confidence threshold keeps mostly large,
     near damage, because small, far damage gets lower scores; a student trained on such labels learns to ignore
     small damage. STRATA picks one threshold per class and per PERSPECTIVE-NORMALISED SIZE STRATUM:
         z = (log box area - mu_c(row)) / sd_c(row)    (mu, sd: the training boxes of class c at that image row)
     strata = the tertiles of z over the training boxes ("smaller than usual for its row", "usual", "larger").
     Each threshold maximises F1 of the teacher's detections against the ground truth of that stratum on the
     VALIDATION split (the teacher never trained on it). Ablation: one threshold per class ("global").
  4. Students: plain detectors trained from the usual COCO weights on train + the pseudo-labelled pool, with exactly
     the recipe of the earlier members (same epochs, image size, batch, seed). A student is a real-time single model.
  5. Final committee: the teacher's members plus the students, fused as in SPARC. New: scale-adaptive consensus.
     The members' boxes of one small damage overlap less than those of a large one (a few pixels of disagreement are a
     large share of a small box), so a single IoU threshold splits one small damage into several weak clusters. STRATA
     groups boxes whose leader is small (<= small_area of the image) at a lower IoU (fuse_iou_small).
     The members, the views and fuse_iou_small are chosen on VALIDATION; the test split is used once, for the tables.

Pieces
  extract_pool, pool_items                      the unlabelled images
  signatures, near_duplicates, filter_pool      leaving out near-duplicates of validation and test images
  pl_cfg, pl_key                                pseudo-label settings
  cluster_bins, gt_bins, choose_thresholds      one threshold per class and stratum, chosen on validation
  keep_mask, label_quality, pseudo_labels       applying them; their precision and recall per stratum
  label_stats, write_student_data               the student's training data (Ultralytics data.yaml)
  teacher_cfg                                   the teacher committee from the SPARC notebook's choice
  STRATADetector                                the deployable pipeline (= sparc_yolo.SPARCDetector with the
                                                scale-adaptive consensus); time it with prism_yolo.pipeline_latency
"""
import hashlib
import json
import os
import shutil
import zipfile
from pathlib import Path

import numpy as np

try:   # in the notebook, the helper files sit next to this one
    import sparc_yolo as sp
except ImportError:   # pragma: no cover
    from scripts import sparc_yolo as sp

STRATA_KINDS = ("persp", "size", "class")
PL_DEFAULTS = {"strata": "persp", "t_min": 0.05, "t_max": 0.95, "max_boxes": 50, "min_side_px": 2.0,
               "keep_empty": True}
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")
STRATUM_NAMES = {1: ["all"], 3: ["smaller than usual", "usual", "larger than usual"]}
STRATADetector = sp.SPARCDetector


# ----------------------------------------------------------------------------------------------- the pool
def extract_pool(zip_path, dest, part=("test", "images")) -> list:
    """Unpack the images of one folder of a zip (default: any .../test/images/...) into dest (flat); returns the paths.
    macOS '__MACOSX' and '._' entries are skipped. Already unpacked files are kept."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    out = []
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            p = Path(info.filename)
            if info.is_dir() or "__MACOSX" in p.parts or p.name.startswith("._") or p.suffix.lower() not in IMG_EXT:
                continue
            parts = [x.lower() for x in p.parts[:-1]]
            if not any(parts[k:k + len(part)] == list(part) for k in range(len(parts))):
                continue
            q = dest / p.name
            if not q.exists() or q.stat().st_size != info.file_size:
                with zf.open(info) as src, open(q, "wb") as dst:
                    shutil.copyfileobj(src, dst)
            out.append(q)
    return sorted(set(out))


def pool_items(files) -> list:
    """Items (as yolo_compare.split_items, without ground truth) of a list of image files."""
    from PIL import Image
    items = []
    for f in sorted(Path(x) for x in files):
        with Image.open(f) as im:
            W, H = im.size
        items.append({"file": str(f), "stem": f.stem, "W": W, "H": H, "boxes": []})
    return items


def image_signature(path, side=64) -> np.ndarray:
    """The image in grey at side x side, zero mean and unit length: the dot product of two signatures is the
    correlation of the two small images (the near-duplicate test of data_tools/rdd_official_fix.py)."""
    from PIL import Image, ImageOps
    with Image.open(path) as im:
        g = ImageOps.exif_transpose(im).convert("L").resize((side, side), Image.BILINEAR)
    a = np.asarray(g, np.float32).ravel()
    a = (a - a.mean()) / (a.std() + 1e-6)
    return a / np.sqrt(a.size)


def signatures(files, side=64) -> np.ndarray:
    return np.stack([image_signature(f, side) for f in files]) if len(files) else np.zeros((0, side * side), np.float32)


def near_duplicates(sig_a, sig_b, chunk=512) -> tuple:
    """For each row of sig_a: the highest correlation with any row of sig_b, and the index of that row."""
    best, arg = np.full(len(sig_a), -1.0), np.full(len(sig_a), -1)
    if not len(sig_a) or not len(sig_b):
        return best, arg
    for k in range(0, len(sig_a), chunk):
        r = sig_a[k:k + chunk] @ sig_b.T
        arg[k:k + chunk] = r.argmax(1)
        best[k:k + chunk] = r.max(1)
    return best, arg


def filter_pool(pool, refs, r_min=0.95) -> tuple:
    """Pool items without the near-duplicates of the reference items (validation and test). Returns (kept, dropped)
    with dropped = [{stem, near, r}]."""
    sa, sb = signatures([it["file"] for it in pool]), signatures([it["file"] for it in refs])
    best, arg = near_duplicates(sa, sb)
    kept = [it for it, r in zip(pool, best) if r < r_min]
    dropped = [{"stem": it["stem"], "near": refs[j]["stem"], "r": round(float(r), 4)}
               for it, r, j in zip(pool, best, arg) if r >= r_min]
    return kept, dropped


# ----------------------------------------------------------------------------------------------- settings
def pl_cfg(cfg=None) -> dict:
    c = {**PL_DEFAULTS, **(cfg or {})}
    if c["strata"] not in STRATA_KINDS:
        raise ValueError(f"unknown strata {c['strata']!r}; choose from {STRATA_KINDS}")
    c["t_min"], c["t_max"] = float(c["t_min"]), float(c["t_max"])
    if not 0 <= c["t_min"] <= c["t_max"] <= 1:
        raise ValueError("need 0 <= t_min <= t_max <= 1")
    c["max_boxes"], c["min_side_px"] = int(c["max_boxes"]), float(c["min_side_px"])
    c["keep_empty"] = bool(c["keep_empty"])
    return c


def pl_key(cfg, teacher, pool_stems, edges) -> str:
    """What the pseudo-labels depend on: their settings, the teacher's setting, the pool and the strata edges."""
    blob = json.dumps([pl_cfg(cfg), sp.sparc_cfg(teacher), sorted(pool_stems), edges], sort_keys=True, default=float)
    return hashlib.sha1(blob.encode()).hexdigest()[:10]


def teacher_cfg(selection, available, base) -> dict:
    """The teacher committee: the SPARC notebook's chosen members and views (members that are not available here are
    left out), always with uniform fusion; base: the cluster settings (as sparc_yolo.sparc_cfg)."""
    P = (selection or {}).get("proposed") or {}
    members = [m for m in P.get("members", []) if m in available] or list(available)
    views = P.get("views", "flip")
    return sp.sparc_cfg({**base, "members": members, "views": views, "fusion": "uniform"})


# ----------------------------------------------------------------------------------------------- strata
def _edges_of(kind, edges):
    if kind == "class":
        return []
    return list((edges or {}).get(kind, [])) if isinstance(edges, dict) else list(edges)


def cluster_bins(D, kind, edges) -> np.ndarray:
    """Stratum of every cluster of D (sparc_yolo.build_split): the bin of its z ('persp'), of its log relative area
    ('size'), or 0 ('class')."""
    return sp.gate_bins("global" if kind == "class" else kind, _edges_of(kind, edges), D["la"], D["z"])


def gt_bins(items, persp, kind, edges) -> list:
    """Per image, [(class, stratum)] of its ground-truth boxes."""
    e = _edges_of(kind, edges)
    out = []
    for it in items:
        g = np.asarray(it["boxes"], float).reshape(-1, 5)
        if not len(g):
            out.append([])
            continue
        W, H = float(it["W"]), float(it["H"])
        cls = g[:, 0].astype(int)
        area = np.maximum(g[:, 3] - g[:, 1], 1e-3) * np.maximum(g[:, 4] - g[:, 2], 1e-3)
        la = np.log(area / (W * H))
        z = persp.features(cls, (g[:, 1] + g[:, 3]) / 2 / W, (g[:, 2] + g[:, 4]) / 2 / H, la)[0]
        b = sp.gate_bins("global" if kind == "class" else kind, e, la, z)
        out.append(list(zip(cls.tolist(), b.tolist())))
    return out


def _gt_counts(gb, classes, n_bins) -> np.ndarray:
    n = np.zeros((len(classes), n_bins), int)
    ci = {c: k for k, c in enumerate(classes)}
    for g in gb:
        for c, b in g:
            if c in ci:
                n[ci[c], b] += 1
    return n


def _f1_threshold(s, y, n_gt, t_min, t_max):
    """The score threshold (keep score >= t) with the highest F1 of the detections s (true or not: y) against n_gt
    objects; None when there is no candidate. Thresholds sit only at the last of equal scores."""
    if n_gt <= 0 or not len(s):
        return None
    o = np.argsort(-s, kind="stable")
    s, y = s[o], y[o].astype(float)
    tp = np.cumsum(y)
    n = np.arange(1, len(s) + 1)
    f1 = 2 * tp / (n + n_gt)
    ok = (s >= t_min) & (s <= t_max) & np.r_[s[1:] != s[:-1], True]
    if not ok.any():
        return None
    k = int(np.argmax(np.where(ok, f1, -1.0)))
    return float(s[k])


def choose_thresholds(D, items, persp, cfg, edges) -> dict:
    """One threshold per class and stratum (cfg['strata']), each maximising F1 of the teacher's clusters D (a
    LABELLED split, e.g. validation) against that stratum's ground truth. A stratum without a candidate takes its
    class's threshold over all strata; a class without one takes t_max."""
    c = pl_cfg(cfg)
    kind = c["strata"]
    e = _edges_of(kind, edges)
    nb = len(e) + 1
    classes = list(D["classes"])
    bins = cluster_bins(D, kind, e)
    ngt = _gt_counts(gt_bins(items, persp, kind, e), classes, nb)
    thr = np.full((len(classes), nb), c["t_max"])
    fallback = np.zeros((len(classes), nb), bool)
    for k, cl in enumerate(classes):
        m = D["cls"] == cl
        t_all = _f1_threshold(D["heur"][m], D["y"][m], ngt[k].sum(), c["t_min"], c["t_max"])
        for b in range(nb):
            mb = m & (bins == b)
            t = _f1_threshold(D["heur"][mb], D["y"][mb], ngt[k, b], c["t_min"], c["t_max"])
            if t is None:
                t, fallback[k, b] = (c["t_max"] if t_all is None else t_all), True
            thr[k, b] = t
    return {"strata": kind, "edges": e, "classes": classes, "thr": thr.tolist(), "fallback": fallback.tolist()}


def keep_mask(D, T) -> np.ndarray:
    """Clusters of D at or above their class-and-stratum threshold (T from choose_thresholds)."""
    if not len(D["heur"]):
        return np.zeros(0, bool)
    bins = cluster_bins(D, T["strata"], T["edges"])
    ci = {c: k for k, c in enumerate(T["classes"])}
    k = np.array([ci.get(int(c), -1) for c in D["cls"]])
    thr = np.asarray(T["thr"], float)
    t = np.where(k >= 0, thr[np.maximum(k, 0), np.minimum(bins, thr.shape[1] - 1)], np.inf)
    return D["heur"] >= t


def label_quality(D, items, T, persp, kind, edges, names=None) -> list:
    """How good the pseudo-labels of thresholds T would be on a LABELLED split: per class and stratum of `kind`
    (which may differ from T's own strata, so two threshold sets can be compared on the same strata), the ground-truth
    count, the kept clusters, precision and recall. Recall counts true clusters in the stratum over its ground truth."""
    e = _edges_of(kind, edges)
    nb = len(e) + 1
    classes = list(D["classes"])
    bins = cluster_bins(D, kind, e)
    ngt = _gt_counts(gt_bins(items, persp, kind, e), classes, nb)
    keep = keep_mask(D, T)
    sn = STRATUM_NAMES.get(nb, [f"stratum {b}" for b in range(nb)])
    rows = []
    for k, cl in enumerate(classes):
        for b in range(nb):
            m = keep & (D["cls"] == cl) & (bins == b)
            n, tp = int(m.sum()), int(D["y"][m].sum())
            rows.append({"class": (names or {}).get(cl, cl), "stratum": sn[b], "ground truth": int(ngt[k, b]),
                         "pseudo-labels": n, "precision": tp / n if n else float("nan"),
                         "recall": tp / ngt[k, b] if ngt[k, b] else float("nan")})
    m = keep
    n, tp, g = int(m.sum()), int(D["y"][m].sum()), int(ngt.sum())
    rows.append({"class": "all", "stratum": "all", "ground truth": g, "pseudo-labels": n,
                 "precision": tp / n if n else float("nan"), "recall": tp / g if g else float("nan")})
    return rows


def pseudo_labels(D, T, Ws, Hs, cfg) -> dict:
    """{stem: [[cls, cx, cy, w, h] (normalised, strongest first)]} for every image of the unlabelled split D
    (sparc_yolo.build_split without items); Ws, Hs: the image sizes in D's image order."""
    c = pl_cfg(cfg)
    keep = keep_mask(D, T)
    out = {s: [] for s in D["stems"]}
    for r in np.where(keep)[0][np.argsort(-D["heur"][keep], kind="stable")]:
        i = int(D["img"][r])
        W, H = float(Ws[i]), float(Hs[i])
        x1, y1, x2, y2 = np.clip(D["box"][r], 0, [W, H, W, H])
        if min(x2 - x1, y2 - y1) < c["min_side_px"]:
            continue
        L = out[D["stems"][i]]
        if len(L) < c["max_boxes"]:
            L.append([int(D["cls"][r]), round((x1 + x2) / 2 / W, 6), round((y1 + y2) / 2 / H, 6),
                      round((x2 - x1) / W, 6), round((y2 - y1) / H, 6)])
    return out


def label_stats(labels, persp, kind, edges, classes, names=None) -> list:
    """Pseudo-labels per class and stratum (labels from pseudo_labels)."""
    e = _edges_of(kind, edges)
    nb = len(e) + 1
    rows = np.array([r for L in labels.values() for r in L], float).reshape(-1, 5)
    n = np.zeros((len(classes), nb), int)
    if len(rows):
        la = np.log(np.clip(rows[:, 3] * rows[:, 4], 1e-8, None))
        z = persp.features(rows[:, 0].astype(int), rows[:, 1], rows[:, 2], la)[0]
        b = sp.gate_bins("global" if kind == "class" else kind, e, la, z)
        for k, cl in enumerate(classes):
            n[k] = np.bincount(b[rows[:, 0] == cl], minlength=nb)[:nb]
    sn = STRATUM_NAMES.get(nb, [f"stratum {b}" for b in range(nb)])
    return [{"class": (names or {}).get(cl, cl), "stratum": sn[b], "pseudo-labels": int(n[k, b])}
            for k, cl in enumerate(classes) for b in range(nb)]


# ----------------------------------------------------------------------------------------------- student data
def _yaml_load(path):
    import yaml
    with open(path) as f:
        return yaml.safe_load(f)


def _split_dirs(base_yaml, split) -> list:
    d = _yaml_load(base_yaml)
    root = Path(d.get("path") or Path(base_yaml).parent)
    if not root.is_absolute():
        root = Path(base_yaml).parent / root
    v = d[split]
    return [str(root / x) if not Path(x).is_absolute() else str(x) for x in (v if isinstance(v, list) else [v])]


def write_student_data(base_yaml, files, labels, out_dir, key, cfg=None, prefix="pl_") -> Path:
    """The student's data set: the pool images that keep_empty allows (hard links, or copies) with their
    pseudo-labels under out_dir/{images,labels}, and out_dir/data.yaml whose train split is these images plus the
    base data's train split (validation and test are the base data's). files: {stem: image path}. Idempotent: a folder
    made with the same key is reused."""
    c = pl_cfg(cfg)
    out_dir = Path(out_dir)
    done, yml = out_dir / "done.json", out_dir / "data.yaml"
    if done.exists() and yml.exists() and json.loads(done.read_text()).get("key") == key:
        return yml
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "images").mkdir(parents=True)
    (out_dir / "labels").mkdir(parents=True)
    d = _yaml_load(base_yaml)
    names = d["names"]
    n_img = n_box = 0
    for stem in sorted(labels):
        L = labels[stem]
        if not L and not c["keep_empty"]:
            continue
        src = Path(files[stem])
        dst = out_dir / "images" / f"{prefix}{stem}{src.suffix.lower()}"
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)
        (out_dir / "labels" / f"{prefix}{stem}.txt").write_text(
            "".join(f"{int(r[0])} {r[1]:.6f} {r[2]:.6f} {r[3]:.6f} {r[4]:.6f}\n" for r in L))
        n_img, n_box = n_img + 1, n_box + len(L)
    data = {"path": str(out_dir), "train": [str(out_dir / "images")] + _split_dirs(base_yaml, "train"),
            "val": _split_dirs(base_yaml, "val")[0], "names": names}
    if "test" in d:
        data["test"] = _split_dirs(base_yaml, "test")[0]
    import yaml
    yml.write_text(yaml.safe_dump(data, sort_keys=False))
    done.write_text(json.dumps({"key": key, "images": n_img, "boxes": n_box}))
    return yml

#!/usr/bin/env python3
"""
Audit and rectify the official RDD2022 India release (Pascal VOC), e.g. RDD2022_India_Official.zip:

    India/train/images/India_XXXXXX.jpg   India/train/annotations/xmls/India_XXXXXX.xml   (7,706 annotated images)
    India/test/images/India_XXXXXX.jpg    (1,959 images; RDD2022 never released their labels)

Sub-commands
------------
audit   Read-only. Checks every image (decodes, size, colour mode, EXIF rotation tag, truncated file, exact and
        near-duplicate frames) and every annotation (XML parse, file name and size tags, class codes, box geometry,
        exact / doubled / same-class duplicate boxes, two classes on the same region, D40 boxes on white paint,
        full-width "group" boxes). Writes images.csv, objects.csv, flags.csv, near_duplicates.csv and summary.md.
fix     Writes a rectified copy: corrected Pascal VOC XML (all official classes), YOLO labels for the standard
        4-class protocol (D00, D10, D20, D40), a train/val/test split that keeps near-duplicate frames together,
        and changes.csv with one row per change. Automatic fixes are only the unambiguous ones (invalid class
        code, box outside the image, exact or doubled duplicates, upright pixels for EXIF-rotated images without
        boxes); everything that needs judgement comes from decision CSVs (--decisions, applied in order).
sheets  Review sheets (JPG) for the cases a person must decide, and review_template.csv to record the decisions.
        Feed the filled template back with `fix --decisions ... review_template.csv`.
modelcheck  Compare a detector's predictions (JSON from the notebook) with the labels: likely missing labels,
        likely false labels and likely wrong classes, written as flags for `sheets`.

Decision CSV columns: image, class, and the box either as xmin,ymin,xmax,ymax (pixels) or xc,yc,w,h (normalised,
the format of data_tools/audit_results/label_decisions_v2.csv); action = drop | relabel (+ new_class) |
adjust (+ new_xmin,new_ymin,new_xmax,new_ymax) | keep or empty (no change). A decision applies to the box of the
same class with IoU >= 0.9 in that image.

Needs numpy and Pillow (pandas is not required).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

FOUR = {"D00": 0, "D10": 1, "D20": 2, "D40": 3}
NAMES4 = {0: "D00_longitudinal_crack", 1: "D10_transverse_crack", 2: "D20_alligator_crack", 3: "D40_pothole"}
# official RDD2022 codes; D01/D11 construction joints, D43 crosswalk blur, D44 white-line blur, D50 manhole,
# "Repair" and "Block crack" occur in other countries
KNOWN = {"D00", "D01", "D10", "D11", "D20", "D40", "D43", "D44", "D50", "Repair", "Block crack"}
COLORS = {"D00": (255, 60, 60), "D10": (255, 210, 0), "D20": (0, 220, 255), "D40": (200, 90, 255)}


# --------------------------------------------------------------------------- reading
def find_layout(root: Path) -> Path:
    """The folder holding train/ (and test/): root itself, or India/, one or two levels below."""
    for pat in ("", "*", "*/*", "*/*/*"):
        for d in ([root] if not pat else sorted(root.glob(pat))):
            if (d / "train" / "images").is_dir() and (d / "train" / "annotations" / "xmls").is_dir():
                return d
    raise SystemExit(f"no train/images + train/annotations/xmls under {root}")


def read_voc(p: Path) -> dict:
    r = ET.parse(p).getroot()
    s = r.find("size")
    objs = []
    for i, o in enumerate(r.findall("object")):
        b = o.find("bndbox")
        box = [float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")] if b is not None else None
        extra = {k: o.findtext(k) for k in ("pose", "truncated", "difficult") if o.findtext(k) is not None}
        objs.append({"i": i, "name": (o.findtext("name") or "").strip(), "box": box, "extra": extra})
    return {"filename": (r.findtext("filename") or "").strip(),
            "W": int(float(s.findtext("width"))) if s is not None else None,
            "H": int(float(s.findtext("height"))) if s is not None else None, "objects": objs}


def write_voc(p: Path, filename: str, W: int, H: int, objects: list, folder: str = "images"):
    root = ET.Element("annotation")
    ET.SubElement(root, "folder").text = folder
    ET.SubElement(root, "filename").text = filename
    s = ET.SubElement(root, "size")
    for k, v in (("width", W), ("height", H), ("depth", 3)):
        ET.SubElement(s, k).text = str(v)
    ET.SubElement(root, "segmented").text = "0"
    for o in objects:
        e = ET.SubElement(root, "object")
        ET.SubElement(e, "name").text = o["name"]
        ex = o.get("extra") or {}
        for k, v in (("pose", "Unspecified"), ("truncated", "0"), ("difficult", "0")):
            ET.SubElement(e, k).text = ex.get(k, v)   # the official values are kept
        b = ET.SubElement(e, "bndbox")
        for k, v in zip(("xmin", "ymin", "xmax", "ymax"), o["box"]):
            ET.SubElement(b, k).text = str(int(round(v)))
    ET.indent(root)
    p.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(p, encoding="utf-8")


def iou(a, b) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - iw * ih
    return iw * ih / u if u > 0 else 0.0


def fmt_box(b) -> str:
    return " ".join(str(int(round(v))) for v in b) if b else ""


# --------------------------------------------------------------------------- image features
def image_info(p: Path) -> dict:
    raw = p.read_bytes()
    d = {"split": p.parent.parent.name, "image": p.stem, "bytes": len(raw), "md5": hashlib.md5(raw).hexdigest(),
         "error": "", "truncated": not raw.rstrip(b"\0").endswith(b"\xff\xd9")}
    try:
        with Image.open(p) as im:
            d.update(format=im.format, mode=im.mode, W=im.size[0], H=im.size[1], exif_orientation=im.getexif().get(274) or 1)
            up = ImageOps.exif_transpose(im)
            g = up.convert("L")
            a = np.asarray(g.resize((17, 16), Image.BILINEAR), np.int16)
            d["_bits"] = (a[:, 1:] > a[:, :-1]).flatten()
            d["_small"] = np.asarray(g.resize((64, 64), Image.BILINEAR), np.float32)
            d["std"] = float(np.asarray(g, np.float32).std())
    except Exception as e:  # unreadable image
        d["error"] = f"{type(e).__name__}: {e}"
    return d


def near_duplicate_pairs(infos: list, r_min: float, max_ham: int = 48) -> list:
    """(i, j, hamming, correlation) for frames whose 64x64 grey images correlate >= r_min (dHash pre-filter)."""
    ok = [k for k, d in enumerate(infos) if "_bits" in d]
    bits = np.array([infos[k]["_bits"] for k in ok])
    small = np.array([infos[k]["_small"] for k in ok])
    z = (small - small.mean((1, 2), keepdims=True)) / (small.std((1, 2), keepdims=True) + 1e-6)
    out = []
    for a in range(len(ok)):
        ham = (bits[a + 1:] != bits[a]).sum(1)
        for b in np.where(ham <= max_ham)[0] + a + 1:
            r = float((z[a] * z[b]).mean())
            if r >= r_min:
                out.append((ok[a], ok[b], int(ham[b - a - 1]), round(r, 4)))
    return out


def groups_from_pairs(n: int, pairs) -> list:
    par = list(range(n))

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    for a, b, *_ in pairs:
        par[find(a)] = find(b)
    return [find(k) for k in range(n)]


# --------------------------------------------------------------------------- content flags
def paint_fraction(im: Image.Image, box) -> float:
    """Share of bright, low-saturation pixels (white road paint) inside the box."""
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    c = np.asarray(im.crop((x1, y1, max(x2, x1 + 1), max(y2, y1 + 1))).convert("HSV"), np.float32)
    return float(((c[..., 2] > 200) & (c[..., 1] < 40)).mean()) if c.size else 0.0


def object_flags(stem, W, H, objs, cross_iou=0.7, dup_iou=0.85):
    """Per-image structural flags: list of (issue, object indices, detail)."""
    fl = []
    for o in objs:
        if o["box"] is None:
            fl.append(("NO_BOX", [o["i"]], "object without bndbox"))
            continue
        x1, y1, x2, y2 = o["box"]
        if o["name"] not in KNOWN:
            fl.append(("INVALID_CLASS", [o["i"]], f"class code '{o['name']}' is not an RDD code"))
        if x2 - x1 < 1 or y2 - y1 < 1:
            fl.append(("DEGENERATE_BOX", [o["i"]], fmt_box(o["box"])))
        if x1 < 0 or y1 < 0 or x2 > W or y2 > H:
            fl.append(("OUT_OF_BOUNDS", [o["i"]], fmt_box(o["box"])))
        if 0 < min(x2 - x1, y2 - y1) < 4:
            fl.append(("TINY_BOX", [o["i"]], f"{x2 - x1:.0f} x {y2 - y1:.0f} px"))
        if o["name"] in FOUR and (x2 - x1) >= 0.9 * W:
            fl.append(("GROUP_BOX", [o["i"]], f"{o['name']} box spans {(x2 - x1) / W:.0%} of the image width"))
    boxed = [o for o in objs if o["box"]]
    n = len(boxed)
    if n >= 2 and n % 2 == 0 and all(boxed[k]["name"] == boxed[k + n // 2]["name"] and
                                     iou(boxed[k]["box"], boxed[k + n // 2]["box"]) >= 0.5 for k in range(n // 2)):
        fl.append(("DOUBLED_ANNOTATION", [o["i"] for o in boxed], "the second half of the objects repeats the first"))
    for a in range(n):
        for b in range(a + 1, n):
            A, B = boxed[a], boxed[b]
            v = iou(A["box"], B["box"])
            if A["box"] == B["box"] and A["name"] == B["name"]:
                fl.append(("EXACT_DUPLICATE_BOX", [A["i"], B["i"]], A["name"]))
            elif A["name"] == B["name"] and v >= dup_iou:
                fl.append(("SAME_CLASS_DUPLICATE", [A["i"], B["i"]], f"{A['name']} IoU {v:.2f}"))
            elif A["name"] != B["name"] and v >= cross_iou:
                four = A["name"] in FOUR and B["name"] in FOUR
                fl.append(("CLASS_CONFLICT" if four else "CLASS_CONFLICT_OTHER", [A["i"], B["i"]],
                           f"{A['name']} vs {B['name']} IoU {v:.2f}"))
    return fl


# --------------------------------------------------------------------------- audit
def cmd_audit(a):
    root, out = find_layout(Path(a.root)), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    imgs = sorted(root.glob("*/images/*"))
    xml_dir = root / "train" / "annotations" / "xmls"
    xmls = {p.stem: p for p in xml_dir.glob("*.xml")}
    with ThreadPoolExecutor(a.workers) as ex:
        infos = list(ex.map(image_info, imgs))
    by_stem = {d["image"]: d for d in infos}
    flags, objects = [], []

    def flag(split, stem, issue, idx="", detail=""):
        flags.append({"split": split, "image": stem, "issue": issue, "objects": idx, "detail": detail})

    for d in infos:
        if d["error"]:
            flag(d["split"], d["image"], "UNREADABLE_IMAGE", detail=d["error"])
            continue
        if d["truncated"]:
            flag(d["split"], d["image"], "TRUNCATED_JPEG")
        if d["exif_orientation"] != 1:
            flag(d["split"], d["image"], "EXIF_ROTATED", detail=f"orientation tag {d['exif_orientation']}: stored pixels "
                 "are rotated; tools that ignore EXIF see a sideways/upside-down image")
        if d.get("std", 99) < 5:
            flag(d["split"], d["image"], "BLANK_IMAGE", detail=f"grey std {d['std']:.1f}")
    for s in sorted({d["image"] for d in infos if d["split"] == "train"} - set(xmls)):
        flag("train", s, "IMAGE_WITHOUT_XML")
    for s in sorted(set(xmls) - set(by_stem)):
        flag("train", s, "XML_WITHOUT_IMAGE")
    md5 = defaultdict(list)
    for d in infos:
        md5[d["md5"]].append(d)
    for v in md5.values():
        for d in v[1:]:
            flag(d["split"], d["image"], "EXACT_DUPLICATE_IMAGE", detail=f"same file as {v[0]['split']}/{v[0]['image']}")
    ann = {}
    for s, p in sorted(xmls.items()):
        try:
            v = read_voc(p)
        except Exception as e:
            flag("train", s, "XML_PARSE_ERROR", detail=str(e))
            continue
        ann[s] = v
        d = by_stem.get(s, {})
        if v["filename"] and Path(v["filename"]).stem != s:
            flag("train", s, "XML_FILENAME_MISMATCH", detail=v["filename"])
        if d.get("W") and (v["W"], v["H"]) != (d["W"], d["H"]):
            flag("train", s, "XML_SIZE_MISMATCH", detail=f"xml {v['W']}x{v['H']}, image {d['W']}x{d['H']}")
        W, H = d.get("W") or v["W"], d.get("H") or v["H"]
        if d.get("exif_orientation", 1) != 1 and v["objects"]:
            flag("train", s, "EXIF_ROTATED_WITH_BOXES", detail="check which orientation the boxes were drawn on")
        paint = None
        for o in v["objects"]:
            row = {"image": s, "object": o["i"], "class": o["name"], "box": fmt_box(o["box"])}
            if o["box"]:
                x1, y1, x2, y2 = o["box"]
                row.update(w=x2 - x1, h=y2 - y1, area_frac=round((x2 - x1) * (y2 - y1) / (W * H), 5))
                if o["name"] == "D40" and not a.skip_paint:
                    if paint is None:
                        paint = ImageOps.exif_transpose(Image.open(root / "train" / "images" / f"{s}.jpg")).convert("RGB")
                    row["paint_frac"] = round(paint_fraction(paint, o["box"]), 4)
                    if row["paint_frac"] >= a.paint_frac:
                        flag("train", s, "PAINT_IN_POTHOLE", str(o["i"]), f"{row['paint_frac']:.0%} white-paint pixels")
            objects.append(row)
        for issue, idx, detail in object_flags(s, W, H, v["objects"], a.cross_iou, a.dup_iou):
            flag("train", s, issue, ",".join(map(str, idx)), detail)
    pairs = [] if a.skip_neardup else near_duplicate_pairs(infos, a.near_dup_r)
    with open(out / "near_duplicates.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["split_a", "image_a", "split_b", "image_b", "hamming256", "corr64"])
        for i, j, h, r in pairs:
            w.writerow([infos[i]["split"], infos[i]["image"], infos[j]["split"], infos[j]["image"], h, r])
    gid = groups_from_pairs(len(infos), pairs)
    sizes = Counter(gid)
    with open(out / "images.csv", "w", newline="") as fh:
        keys = ["split", "image", "bytes", "md5", "format", "mode", "W", "H", "exif_orientation", "truncated", "error",
                "dup_group", "dup_group_size", "n_objects", "n_objects_4cls"]
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for k, d in enumerate(infos):
            objs = ann.get(d["image"], {}).get("objects", [])
            w.writerow({**d, "dup_group": f"g{gid[k]}" if sizes[gid[k]] > 1 else "",
                        "dup_group_size": sizes[gid[k]], "n_objects": len(objs),
                        "n_objects_4cls": sum(o["name"] in FOUR for o in objs)})
    _write_csv(out / "objects.csv", objects)
    _write_csv(out / "flags.csv", flags, ["split", "image", "issue", "objects", "detail"])
    s = summarise(infos, ann, flags, pairs)
    (out / "summary.json").write_text(json.dumps(s, indent=1))
    (out / "summary.md").write_text(summary_md(s, a.near_dup_r))
    print((out / "summary.md").read_text())


def _write_csv(path, rows, keys=None):
    keys = keys or sorted({k for r in rows for k in r}, key=lambda k: (k not in ("image", "object", "class"), k))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def summarise(infos, ann, flags, pairs):
    sp = Counter(d["split"] for d in infos)
    cls = Counter(o["name"] for v in ann.values() for o in v["objects"])
    n4 = sum(1 for v in ann.values() if any(o["name"] in FOUR for o in v["objects"]))
    issue = Counter(f["issue"] for f in flags)
    issue_img = {k: len({f["image"] for f in flags if f["issue"] == k}) for k in issue}
    sizes = Counter((d.get("W"), d.get("H")) for d in infos)
    cross = sum(1 for p in pairs if infos[p[0]]["split"] != infos[p[1]]["split"])
    gid = groups_from_pairs(len(infos), pairs)
    g = Counter(gid)
    return {"images": dict(sp), "annotated": len(ann), "with_4class_boxes": n4,
            "without_any_box": sum(1 for v in ann.values() if not v["objects"]),
            "image_sizes": {f"{w}x{h}": n for (w, h), n in sizes.items()}, "class_codes": dict(cls.most_common()),
            "issues": dict(issue), "issue_images": issue_img, "near_dup_pairs": len(pairs),
            "near_dup_pairs_train_test": cross, "near_dup_groups": sum(1 for v in g.values() if v > 1),
            "near_dup_images": sum(v for v in g.values() if v > 1), "largest_group": max(g.values()) if g else 0}


def summary_md(s, r):
    L = ["# RDD2022 India (official release): audit", "",
         f"Images: {s['images']}; annotated (train): {s['annotated']}; with at least one D00/D10/D20/D40 box: "
         f"{s['with_4class_boxes']}; annotated but without any box: {s['without_any_box']}.",
         f"Image sizes: {s['image_sizes']}.", "", "Class codes (all boxes): " +
         ", ".join(f"{k} {v}" for k, v in s["class_codes"].items()), "", "| issue | count | images |", "|---|---:|---:|"]
    L += [f"| {k} | {v} | {s['issue_images'][k]} |" for k, v in sorted(s["issues"].items())]
    L += ["", f"Near-duplicate frames (64x64 grey correlation >= {r}): {s['near_dup_pairs']} pairs "
          f"({s['near_dup_pairs_train_test']} between official train and test), {s['near_dup_groups']} groups holding "
          f"{s['near_dup_images']} images, largest group {s['largest_group']}."]
    return "\n".join(L) + "\n"


# --------------------------------------------------------------------------- decisions
def load_decisions(paths) -> list:
    rows = []
    for p in paths or []:
        if not p:
            continue
        for r in csv.DictReader(open(p, newline="")):
            if (r.get("action") or "").strip().lower() in ("", "keep"):
                continue
            r["_source_file"] = Path(p).name
            rows.append(r)
    return rows


def decision_box(r, W, H):
    if r.get("xmin") not in (None, ""):
        return [float(r[k]) for k in ("xmin", "ymin", "xmax", "ymax")]
    xc, yc, w, h = (float(r[k]) for k in ("xc", "yc", "w", "h"))
    return [(xc - w / 2) * W, (yc - h / 2) * H, (xc + w / 2) * W, (yc + h / 2) * H]


# --------------------------------------------------------------------------- fix
def rectify_objects(stem, W, H, objs, decisions, code_map, log, dup_iou=0.85):
    """Apply the fixes to one image's objects (list of {name, box}); returns the new list. Every change is logged."""
    cur = []
    for o in objs:
        name, box = o["name"], o["box"]
        if box is None:
            log(stem, "drop", name, None, None, "no_bndbox", "object without a box")
            continue
        if name not in KNOWN:
            new = code_map.get(name)
            if new is None:
                log(stem, "drop", name, box, None, "invalid_class", f"'{name}' is not an RDD class code")
                continue
            log(stem, "relabel", name, box, box, "invalid_class", f"'{name}' -> {new} (code_map)")
            name = new
        x1, y1, x2, y2 = box
        nb = [min(max(x1, 0), W), min(max(y1, 0), H), min(max(x2, 0), W), min(max(y2, 0), H)]
        if nb != box:
            log(stem, "clip", name, box, nb, "out_of_bounds", "box clipped to the image")
        if nb[2] - nb[0] < 1 or nb[3] - nb[1] < 1:
            log(stem, "drop", name, nb, None, "degenerate", "zero-size box")
            continue
        cur.append({"name": name, "box": nb, "extra": o.get("extra") or {}})
    for d in decisions:  # reviewed decisions (first matching box of the same class, IoU >= 0.9)
        db = decision_box(d, W, H)
        if d["action"].strip().lower() == "add":   # a missing label, e.g. confirmed from a model suggestion
            name = (d.get("new_class") or d["class"]).strip()
            nb = [min(max(db[0], 0), W), min(max(db[1], 0), H), min(max(db[2], 0), W), min(max(db[3], 0), H)]
            if name not in KNOWN or nb[2] - nb[0] < 1 or nb[3] - nb[1] < 1:
                log(stem, "unknown_action", name, db, None, d.get("source") or d["_source_file"], "add: bad class or box")
            elif any(o["name"] == name and iou(o["box"], nb) >= 0.9 for o in cur):
                log(stem, "unmatched_decision", name, nb, None, d.get("source") or d["_source_file"], "add: box already there")
            else:
                log(stem, "add", name, None, nb, d.get("source") or d["_source_file"], (d.get("reason") or "")[:200])
                cur.append({"name": name, "box": nb, "extra": {}})
            continue
        cand = [(iou(db, o["box"]), k) for k, o in enumerate(cur) if o["name"] == d["class"]]
        best = max(cand, default=(0, None))
        if best[0] < 0.9:
            log(stem, "unmatched_decision", d["class"], db, None, d.get("source") or d["_source_file"],
                f"no {d['class']} box with IoU >= 0.9")
            continue
        o, act, why = cur[best[1]], d["action"].strip().lower(), (d.get("reason") or "")[:200]
        src = d.get("source") or d["_source_file"]
        if act == "drop":
            log(stem, "drop", o["name"], o["box"], None, src, why)
            cur.pop(best[1])
        elif act == "relabel" and d.get("new_class"):
            log(stem, "relabel", f"{o['name']}->{d['new_class']}", o["box"], o["box"], src, why)
            o["name"] = d["new_class"]
        elif act == "adjust" and d.get("new_xmin"):
            nb = [float(d[k]) for k in ("new_xmin", "new_ymin", "new_xmax", "new_ymax")]
            log(stem, "adjust", o["name"], o["box"], nb, src, why)
            o["box"] = nb
        else:
            log(stem, "unknown_action", o["name"], o["box"], None, src, f"action '{act}' ignored")
    out = []
    for o in cur:  # exact duplicates
        if any(p["name"] == o["name"] and p["box"] == o["box"] for p in out):
            log(stem, "drop", o["name"], o["box"], None, "exact_duplicate", "identical box listed twice")
            continue
        out.append(o)
    n = len(out)
    if n >= 2 and n % 2 == 0 and all(out[k]["name"] == out[k + n // 2]["name"] and
                                     iou(out[k]["box"], out[k + n // 2]["box"]) >= 0.5 for k in range(n // 2)):
        merged = []
        for k in range(n // 2):
            p, q = out[k]["box"], out[k + n // 2]["box"]
            m = [(p[t] + q[t]) / 2 for t in range(4)]
            log(stem, "merge", out[k]["name"], p, m, "doubled_annotation", "image annotated twice; pair averaged")
            merged.append({"name": out[k]["name"], "box": m, "extra": out[k].get("extra") or {}})
        out = merged
    changed = True
    while changed:  # remaining same-class duplicates
        changed = False
        for i in range(len(out)):
            for j in range(i + 1, len(out)):
                if out[i]["name"] == out[j]["name"] and iou(out[i]["box"], out[j]["box"]) >= dup_iou:
                    p, q = out[i]["box"], out[j]["box"]
                    m = [(p[t] + q[t]) / 2 for t in range(4)]
                    log(stem, "merge", out[i]["name"], p, m, "same_class_duplicate", f"IoU >= {dup_iou}; averaged")
                    keep = {"name": out[i]["name"], "box": m, "extra": out[i].get("extra") or {}}
                    out = [o for k, o in enumerate(out) if k not in (i, j)] + [keep]
                    changed = True
                    break
            if changed:
                break
    return out


def make_split(stems, groups, labels4, fracs=(0.70, 0.15, 0.15), seed=0):
    """Grouped split: near-duplicate frames stay together; groups holding rare classes are spread first."""
    names = ("train", "val", "test")
    by_g = defaultdict(list)
    for s in stems:
        by_g[groups.get(s, s)].append(s)
    tot = Counter(c for s in stems for c in labels4.get(s, []))
    rng = random.Random(seed)
    gl = list(by_g.values())
    rng.shuffle(gl)

    def rarity(g):
        cs = {c for s in g for c in labels4.get(s, [])}
        return min((tot[c] for c in cs), default=10 ** 9)
    gl.sort(key=rarity)
    n_img, n_cls, out = Counter(), defaultdict(Counter), {}
    N = len(stems)
    for g in gl:
        cs = Counter(c for s in g for c in labels4.get(s, []))
        if cs:
            c = min(cs, key=lambda c: tot[c])
            k = max(range(3), key=lambda k: fracs[k] * tot[c] - n_cls[names[k]][c])
        else:
            k = max(range(3), key=lambda k: fracs[k] * N - n_img[names[k]])
        for s in g:
            out[s] = names[k]
        n_img[names[k]] += len(g)
        n_cls[names[k]].update(cs)
    return out


def read_split_map(path):
    m = {}
    for r in csv.DictReader(open(path, newline="")):
        m[r["image"]] = r["split"]
    return m


def cmd_fix(a):
    root, out, aud = find_layout(Path(a.root)), Path(a.out), Path(a.audit)
    code_map = json.loads(a.code_map)
    decisions = load_decisions(a.decisions)
    dec_by = defaultdict(list)
    for d in decisions:
        dec_by[d["image"]].append(d)
    images = {r["image"]: r for r in csv.DictReader(open(aud / "images.csv", newline=""))}
    changes = []

    def log(stem, action, cls, old, new, rule, reason):
        changes.append({"image": stem, "action": action, "class": cls, "old_box": fmt_box(old), "new_box": fmt_box(new),
                        "rule": rule, "reason": reason})
    voc = out / "voc"
    labels4, fixed = {}, {}
    for p in sorted((root / "train" / "annotations" / "xmls").glob("*.xml")):
        s = p.stem
        v = read_voc(p)
        info = images.get(s, {})
        W, H = int(info.get("W") or v["W"]), int(info.get("H") or v["H"])
        objs = rectify_objects(s, W, H, v["objects"], dec_by.get(s, []), code_map, log, a.dup_iou)
        fixed[s] = (W, H, objs)
        labels4[s] = [FOUR[o["name"]] for o in objs if o["name"] in FOUR]
        write_voc(voc / "train" / "annotations" / "xmls" / f"{s}.xml", f"{s}.jpg", W, H, objs)
    for d in decisions:
        if d["image"] not in fixed:
            log(d["image"], "unmatched_decision", d.get("class"), None, None, d["_source_file"], "image not in train")
    # images: copied byte for byte; EXIF-rotated ones without boxes are stored upright without the tag
    for split in ("train", "test"):
        for p in sorted((root / split / "images").glob("*")):
            dst = voc / split / "images" / p.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            o = int(images.get(p.stem, {}).get("exif_orientation") or 1)
            if o != 1 and not (fixed.get(p.stem, (0, 0, []))[2]):
                with Image.open(p) as im:
                    ImageOps.exif_transpose(im).convert("RGB").save(dst, quality=95)
                log(p.stem, "rotate_pixels", "", None, None, "exif_rotated", f"orientation {o} applied to the pixels")
            elif not dst.exists():
                shutil.copy2(p, dst)
    # split
    groups = {}
    if (aud / "near_duplicates.csv").exists():
        stems = list(images)
        idx = {s: k for k, s in enumerate(stems)}
        pairs = [(idx[r["image_a"]], idx[r["image_b"]]) for r in csv.DictReader(open(aud / "near_duplicates.csv"))
                 if float(r["corr64"]) >= a.near_dup_r]
        gid = groups_from_pairs(len(stems), pairs)
        groups = {s: gid[idx[s]] for s in stems}
    stems = sorted(fixed)
    if a.split_map:
        split = {s: v for s, v in read_split_map(a.split_map).items() if s in fixed}
        missing = [s for s in stems if s not in split]
        assert not missing, f"{len(missing)} images missing from {a.split_map}, e.g. {missing[:3]}"
        members = defaultdict(list)
        for s in stems:
            if s in groups:
                members[groups[s]].append(s)
        leaks = []
        for s in stems:  # a val/test frame whose near-duplicate sits in another split
            if split[s] == "train" or s not in groups:
                continue
            mates = [t for t in members[groups[s]] if t != s and split[t] != split[s]]
            if mates:
                leaks.append((s, split[s], mates))
        with open(out / "split_leaks.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["image", "split", "near_duplicates_in_other_splits", "action"])
            for s, sp, mates in leaks:
                w.writerow([s, sp, " ".join(f"{t}({split[t]})" for t in mates), a.leak_policy])
        if a.leak_policy == "move":
            for s, sp, _ in leaks:
                log(s, "move_split", "", None, None, "near_duplicate_leak", f"{sp} -> train")
                split[s] = "train"
        print(f"split from {a.split_map}: {len(leaks)} val/test images have a near-duplicate in another split "
              f"({'moved to train' if a.leak_policy == 'move' else 'listed in split_leaks.csv'})")
    else:
        split = make_split(stems, groups, labels4, tuple(a.fracs), a.seed)
    with open(out / "split.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image", "split", "dup_group"])
        for s in stems:
            w.writerow([s, split[s], groups.get(s, "")])
    # YOLO 4-class copy
    y = out / "yolo4"
    for s in stems:
        W, H, objs = fixed[s]
        sp = split[s]
        (y / sp / "images").mkdir(parents=True, exist_ok=True)
        (y / sp / "labels").mkdir(parents=True, exist_ok=True)
        src, dst = voc / "train" / "images" / f"{s}.jpg", y / sp / "images" / f"{s}.jpg"
        if not dst.exists():
            try:
                dst.hardlink_to(src)
            except OSError:
                shutil.copy2(src, dst)
        lines = [f"{FOUR[o['name']]} {(o['box'][0] + o['box'][2]) / 2 / W:.6f} {(o['box'][1] + o['box'][3]) / 2 / H:.6f} "
                 f"{(o['box'][2] - o['box'][0]) / W:.6f} {(o['box'][3] - o['box'][1]) / H:.6f}"
                 for o in objs if o["name"] in FOUR]
        (y / sp / "labels" / f"{s}.txt").write_text("".join(l + "\n" for l in lines))
    # no `path:` key, so Ultralytics resolves the folders next to data.yaml wherever the dataset is moved
    (y / "data.yaml").write_text("train: train/images\nval: val/images\ntest: test/images\nnc: 4\n"
                                 "names:\n" + "".join(f"  {k}: {v}\n" for k, v in NAMES4.items()))
    _write_csv(out / "changes.csv", changes, ["image", "action", "class", "old_box", "new_box", "rule", "reason"])
    rep = fix_report(fixed, split, changes, labels4)
    (out / "README.md").write_text(rep)
    print(rep)


def fix_report(fixed, split, changes, labels4):
    act = Counter((c["action"], c["rule"]) for c in changes)
    L = ["# RDD2022 India, rectified", "", "## Changes (changes.csv has one row per change)", "",
         "| action | rule | count |", "|---|---|---:|"]
    L += [f"| {k[0]} | {k[1]} | {v} |" for k, v in sorted(act.items())]
    L += ["", "## 4-class boxes per split (YOLO copy)", "", "| split | images | with boxes | D00 | D10 | D20 | D40 |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for sp in ("train", "val", "test"):
        st = [s for s in fixed if split[s] == sp]
        c = Counter(k for s in st for k in labels4[s])
        L.append(f"| {sp} | {len(st)} | {sum(1 for s in st if labels4[s])} | " + " | ".join(str(c[k]) for k in range(4)) + " |")
    L += ["", "Folders: `voc/` (Pascal VOC, every official class, corrected), `yolo4/` (D00, D10, D20, D40; data.yaml), "
          "`split.csv`, `changes.csv`."]
    return "\n".join(L) + "\n"


# --------------------------------------------------------------------------- review sheets
REVIEW_ISSUES = ("CLASS_CONFLICT", "PAINT_IN_POTHOLE", "GROUP_BOX", "EXIF_ROTATED_WITH_BOXES", "MODEL_MISSING",
                 "MODEL_FALSE", "MODEL_CLASS")


def _font(n):
    for f in ("DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(f, n)
        except OSError:
            pass
    return ImageFont.load_default()


def render_case(root, stem, objs, hl, extra=None, tile=360):
    """Left: whole image, every box (highlighted ones thick). Right: close-up of the highlighted boxes."""
    split = "train" if (root / "train" / "images" / f"{stem}.jpg").exists() else "test"
    im = ImageOps.exif_transpose(Image.open(root / split / "images" / f"{stem}.jpg")).convert("RGB")
    W, H = im.size
    font = _font(max(12, W // 45))
    full = im.copy()
    d = ImageDraw.Draw(full)
    boxes = [(o["i"], o["name"], o["box"]) for o in objs if o["box"]] + [(f"p{k}", n, b) for k, (n, b) in enumerate(extra or [])]
    for i, n, b in boxes:
        c = COLORS.get(n.split(" ")[0], (255, 255, 255))
        d.rectangle(b, outline=c, width=6 if i in hl or str(i).startswith("p") else 2)
        d.text((b[0] + 4, b[1] + 2), f"{i}:{n}", fill=c, font=font, stroke_width=2, stroke_fill=(0, 0, 0))
    sel = [b for i, n, b in boxes if i in hl or str(i).startswith("p")] or [[0, 0, W, H]]
    x1, y1 = min(b[0] for b in sel), min(b[1] for b in sel)
    x2, y2 = max(b[2] for b in sel), max(b[3] for b in sel)
    m = 0.3 * max(x2 - x1, y2 - y1, 60)
    cx, cy = int(max(0, x1 - m)), int(max(0, y1 - m))
    crop = im.crop((cx, cy, int(min(W, x2 + m)), int(min(H, y2 + m))))
    t = Image.new("RGB", (2 * tile, tile), "white")
    t.paste(full.resize((tile, tile)), (0, 0))
    s = tile / max(crop.size)
    crop = crop.resize((max(1, int(crop.width * s)), max(1, int(crop.height * s))))
    dc = ImageDraw.Draw(crop)
    for i, n, b in boxes:  # thin outline of the boxes under review, so the close-up shows what is asked
        if i in hl or str(i).startswith("p"):
            dc.rectangle([(b[0] - cx) * s, (b[1] - cy) * s, (b[2] - cx) * s, (b[3] - cy) * s],
                         outline=COLORS.get(n.split(" ")[0], (255, 255, 255)), width=2)
    t.paste(crop, (tile, 0))
    return t


def cmd_sheets(a):
    root, aud, out = find_layout(Path(a.root)), Path(a.audit), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    flags = list(csv.DictReader(open(aud / "flags.csv", newline="")))
    for extra in a.extra_flags or []:
        flags += list(csv.DictReader(open(extra, newline="")))
    decided = defaultdict(list)  # image -> [(class, box)] already decided (drop/relabel/adjust/keep): not asked again
    for p in a.decided or []:
        for r in csv.DictReader(open(p, newline="")):
            if (r.get("action") or "").strip().lower() in ("drop", "relabel", "adjust", "keep", "add"):
                norm = r.get("xmin") in (None, "")
                decided[r["image"]].append((r["class"], decision_box(r, 1, 1), norm))
    xml_dir = root / "train" / "annotations" / "xmls"
    cache = {}

    def is_decided(s, o, W, H):
        for c, b, norm in decided.get(s, []):
            bb = [b[0] * W, b[1] * H, b[2] * W, b[3] * H] if norm else b
            if c == o["name"] and o["box"] and iou(bb, o["box"]) >= 0.9:
                return True
        return False
    tmpl, font = [], _font(18)
    for issue in (a.issues or REVIEW_ISSUES):
        rows = []
        for f in flags:
            if f["issue"] != issue:
                continue
            s = f["image"]
            if s not in cache:
                cache[s] = read_voc(xml_dir / f"{s}.xml") if (xml_dir / f"{s}.xml").exists() else \
                    {"objects": [], "W": 720, "H": 720}
            hl = {int(i) for i in (f.get("objects") or "").split(",") if i.strip().isdigit()}
            v = cache[s]
            if any(is_decided(s, o, v["W"], v["H"]) for o in v["objects"] if o["i"] in hl):
                continue   # already reviewed
            if not hl and f.get("pred") and all(is_decided(s, {"name": n.split(" ")[0], "box": b}, v["W"], v["H"])
                                                for n, b in json.loads(f["pred"])):
                continue   # model suggestion already answered (add or keep)
            rows.append(f)
        if not rows:
            continue
        rng = random.Random(0)
        if len(rows) > a.max_per_issue:
            rows = sorted(rng.sample(rows, a.max_per_issue), key=lambda f: f["image"])
        tiles = []
        for n, f in enumerate(rows, 1):
            s = f["image"]
            objs = cache[s]["objects"]
            hl = {int(i) for i in (f.get("objects") or "").split(",") if i.strip().isdigit()}
            extra = json.loads(f["pred"]) if f.get("pred") else None
            t = render_case(root, s, objs, hl, extra, a.tile)
            ImageDraw.Draw(t).text((6, 4), f"{issue[:3]}{n}  {s}  {f.get('detail', '')[:60]}", fill=(255, 255, 0),
                                   font=font, stroke_width=2, stroke_fill=(0, 0, 0))
            tiles.append(t)
            for i in sorted(hl):
                o = next(o for o in objs if o["i"] == i)
                tmpl.append({"case_id": f"{issue[:3]}{n}", "issue": issue, "image": s, "class": o["name"],
                             "xmin": fmt_box(o["box"]).split()[0], "ymin": fmt_box(o["box"]).split()[1],
                             "xmax": fmt_box(o["box"]).split()[2], "ymax": fmt_box(o["box"]).split()[3],
                             "action": "", "new_class": "", "new_xmin": "", "new_ymin": "", "new_xmax": "", "new_ymax": "",
                             "reason": f.get("detail", "")})
            if extra:
                for k, (nm, b) in enumerate(extra):
                    tmpl.append({"case_id": f"{issue[:3]}{n}", "issue": issue, "image": s, "class": nm.split(" ")[0],
                                 "xmin": int(b[0]), "ymin": int(b[1]), "xmax": int(b[2]), "ymax": int(b[3]),
                                 "action": "", "new_class": "", "new_xmin": "", "new_ymin": "", "new_xmax": "",
                                 "new_ymax": "", "reason": "predicted box (action add = new label)"})
        per = a.cols * a.rows
        for k in range(0, len(tiles), per):
            chunk = tiles[k:k + per]
            sheet = Image.new("RGB", (a.cols * 2 * a.tile, ((len(chunk) + a.cols - 1) // a.cols) * a.tile), "white")
            for j, t in enumerate(chunk):
                sheet.paste(t, ((j % a.cols) * 2 * a.tile, (j // a.cols) * a.tile))
            sheet.save(out / f"{issue}_{k // per + 1:02d}.jpg", quality=85)
        print(f"{issue}: {len(tiles)} cases")
    _write_csv(out / "review_template.csv", tmpl,
               ["case_id", "issue", "image", "class", "xmin", "ymin", "xmax", "ymax", "action", "new_class",
                "new_xmin", "new_ymin", "new_xmax", "new_ymax", "reason"])
    print("wrote", out / "review_template.csv", f"({len(tmpl)} boxes)")


# --------------------------------------------------------------------------- model check
def model_flags(gt: dict, preds: dict, conf_missing=0.5, conf_any=0.05, conf_class=0.5):
    """gt/preds: image -> list of (class_name, box) / (class_name, conf, box). Returns flag rows."""
    rows = []
    for s, P in preds.items():
        G = [(n, b) for n, b in gt.get(s, []) if n in FOUR]
        for n, c, b in P:  # confident prediction where nothing is labelled
            if c >= conf_missing and all(iou(b, g) < 0.1 for _, g in gt.get(s, [])):
                rows.append({"split": "train", "image": s, "issue": "MODEL_MISSING", "objects": "",
                             "detail": f"{n} conf {c:.2f}, no label here", "pred": json.dumps([[f"{n} {c:.2f}", b]])})
        for k, (n, g) in enumerate(G):
            idx = next(i for i, (nn, bb) in enumerate(gt[s]) if nn == n and bb == g)
            near = [(pn, pc) for pn, pc, pb in P if iou(pb, g) >= 0.3 and pc >= conf_any]
            if not near:
                rows.append({"split": "train", "image": s, "issue": "MODEL_FALSE", "objects": str(idx),
                             "detail": f"{n}: no prediction >= {conf_any} overlaps it", "pred": ""})
                continue
            same = max((pc for pn, pc, pb in P if pn == n and iou(pb, g) >= 0.5), default=0)
            other = max(((pc, pn) for pn, pc, pb in P if pn != n and iou(pb, g) >= 0.5), default=(0, ""))
            if other[0] >= conf_class and same < 0.25:
                rows.append({"split": "train", "image": s, "issue": "MODEL_CLASS", "objects": str(idx),
                             "detail": f"labelled {n}, predicted {other[1]} conf {other[0]:.2f}", "pred": ""})
    return rows


def cmd_modelcheck(a):
    root = find_layout(Path(a.root))
    preds = {s: [(n, c, b) for n, c, b in v] for s, v in json.load(open(a.pred)).items()}
    gt = {}
    for s in preds:
        p = root / "train" / "annotations" / "xmls" / f"{s}.xml"
        gt[s] = [(o["name"], o["box"]) for o in read_voc(p)["objects"] if o["box"]] if p.exists() else []
    rows = model_flags(gt, preds, a.conf_missing, a.conf_any, a.conf_class)
    _write_csv(Path(a.out), rows, ["split", "image", "issue", "objects", "detail", "pred"])
    print(Counter(r["issue"] for r in rows), "->", a.out)


# --------------------------------------------------------------------------- CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("audit")
    p.add_argument("--root", required=True, help="folder holding India/ (or train/ test/)")
    p.add_argument("--out", required=True)
    p.add_argument("--near-dup-r", type=float, default=0.98, help="64x64 grey correlation for near-duplicate frames")
    p.add_argument("--cross-iou", type=float, default=0.7)
    p.add_argument("--dup-iou", type=float, default=0.85)
    p.add_argument("--paint-frac", type=float, default=0.10)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--skip-paint", action="store_true")
    p.add_argument("--skip-neardup", action="store_true")
    p = sub.add_parser("fix")
    p.add_argument("--root", required=True)
    p.add_argument("--audit", required=True, help="output folder of `audit`")
    p.add_argument("--out", required=True)
    p.add_argument("--decisions", nargs="*", default=[], help="decision CSVs, applied in order")
    p.add_argument("--code-map", default='{"D0w0": null}', help="JSON map for invalid class codes (null = drop)")
    p.add_argument("--dup-iou", type=float, default=0.85)
    p.add_argument("--near-dup-r", type=float, default=0.98)
    p.add_argument("--split-map", default=None, help="CSV image,split to keep an existing split")
    p.add_argument("--leak-policy", choices=["report", "move"], default="report",
                   help="with --split-map: list val/test frames that have a near-duplicate elsewhere, or move them to train")
    p.add_argument("--fracs", type=float, nargs=3, default=[0.70, 0.15, 0.15])
    p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("sheets")
    p.add_argument("--root", required=True)
    p.add_argument("--audit", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--extra-flags", nargs="*", default=[], help="more flag CSVs, e.g. from modelcheck")
    p.add_argument("--decided", nargs="*", default=[], help="decision CSVs whose boxes are not asked again")
    p.add_argument("--issues", nargs="*", default=None, help="only these issues (default: all that need a person)")
    p.add_argument("--max-per-issue", type=int, default=60)
    p.add_argument("--tile", type=int, default=360)
    p.add_argument("--cols", type=int, default=2)
    p.add_argument("--rows", type=int, default=4)
    p = sub.add_parser("modelcheck")
    p.add_argument("--root", required=True)
    p.add_argument("--pred", required=True, help="JSON: image -> [[class, conf, [x1,y1,x2,y2]], ...]")
    p.add_argument("--out", required=True)
    p.add_argument("--conf-missing", type=float, default=0.5)
    p.add_argument("--conf-any", type=float, default=0.05)
    p.add_argument("--conf-class", type=float, default=0.5)
    a = ap.parse_args(argv)
    {"audit": cmd_audit, "fix": cmd_fix, "sheets": cmd_sheets, "modelcheck": cmd_modelcheck}[a.cmd](a)


if __name__ == "__main__":
    main()

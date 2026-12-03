#!/usr/bin/env python3
"""
Aggregate results.jsonl (one row per trained run) into paper-ready tables:
mean +/- standard deviation over seeds for every (arch, assign, imgsz) cell.

    python scripts/aggregate.py runs_lint/results.jsonl --out runs_lint/tables.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

MAIN = ["mAP50", "mAP50_95", "AP50_rel_small", "AP50_rel_medium", "AP50_rel_large", "AP50_elong_thin",
        "AP50_D00", "AP50_D20", "AP50_D40", "F1_at_op", "small_lowconf_share", "params_M", "GFLOPs"]


def fmt(vals, pct=True):
    v = np.asarray([x for x in vals if x is not None and x == x], dtype=float)
    if v.size == 0:
        return "-"
    k = 100 if pct else 1
    return f"{k * v.mean():.1f} ± {k * v.std(ddof=1):.1f}" if v.size > 1 else f"{k * v.mean():.1f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rows = [json.loads(x) for x in Path(a.jsonl).read_text().splitlines() if x.strip()]
    groups = {}
    for r in rows:
        key = (r["arch"], r["assign"], r["imgsz"], r.get("tau_l"), r.get("base_weights", "yolo11n.pt"),
               r.get("teacher", ""), r.get("cls_pw", 0.0), r.get("nms_iou", 0.7), r.get("data", "clean"))
        groups.setdefault(key, []).append(r)
    head = "| data | arch | assign | base | KD teacher | cls_pw | NMS | imgsz | seeds | " + " | ".join(MAIN) + " |"
    lines = [head, "|" + "---|" * (9 + len(MAIN))]
    for (arch, assign, imgsz, tau_l, base, teacher, cls_pw, nms, dname), g in sorted(groups.items(), key=lambda kv: str(kv[0])):
        cells = []
        for m in MAIN:
            pct = m not in ("params_M", "GFLOPs")
            if m in ("params_M", "GFLOPs"):
                cells.append(f"{np.mean([r[m] for r in g]):.2f}")
            else:
                cells.append(fmt([r.get(m) for r in g], pct))
        lines.append(f"| {dname} | {arch} | {assign}{'' if assign not in ('ntta', 'ntta_iso') else f' (tau_l={tau_l})'} | "
                     f"{base} | {teacher or '-'} | {cls_pw or 0} | {nms} | {imgsz} | {len(g)} | " + " | ".join(cells) + " |")
    txt = ("Values are mean ± sample std over seeds, in % except params (M) and GFLOPs.\n"
           "AP50_rel_* = AP50 by relative area (small <1%, medium 1-5%, large >=5% of the image); "
           "small_lowconf_share = share of small objects found (IoU>=0.5) but below the val-chosen threshold.\n\n"
           + "\n".join(lines) + "\n")
    print(txt)
    if a.out:
        Path(a.out).write_text(txt)


if __name__ == "__main__":
    main()

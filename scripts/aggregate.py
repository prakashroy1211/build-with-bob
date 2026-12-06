#!/usr/bin/env python3
"""
Aggregate results.jsonl (one row per trained run) into paper-ready tables: mean +/- standard deviation over seeds
for every recipe. A recipe is the run name without its seed (yolo11__tal__s1__640 -> yolo11__tal__640), so runs
that differ in anything else (assigner, teacher, pretraining, fine-tuning settings, image size) stay apart.

"mAP50 (3 cl.)" is the mean AP50 over D00, D20 and D40: the test split holds only 7 transverse cracks (D10), so the
4-class mAP50 moves with one or two D10 detections. Report both.

    python scripts/aggregate.py runs_v2/results.jsonl --out runs_v2/tables.md
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

MAIN = ["mAP50", "mAP50_3cls", "mAP50_95", "P", "R", "AP50_D00", "AP50_D10", "AP50_D20", "AP50_D40",
        "AP50_rel_small", "AP50_elong_thin", "F1_at_op", "small_lowconf_share", "val_mAP50_best", "params_M", "GFLOPs"]
HEAD = {"mAP50": "mAP50", "mAP50_3cls": "mAP50 (3 cl.)", "mAP50_95": "mAP50-95", "val_mAP50_best": "val mAP50"}


def recipe(run: str) -> str:
    return re.sub(r"__s\d+__", "__", run)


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
        cls3 = [r.get(f"AP50_{c}") for c in ("D00", "D20", "D40")]
        r["mAP50_3cls"] = float(np.mean(cls3)) if all(v is not None for v in cls3) else None
        groups.setdefault((recipe(r["run"]), r.get("data", "")), []).append(r)
    head = "| recipe | data | seeds | " + " | ".join(HEAD.get(m, m) for m in MAIN) + " |"
    lines = [head, "|" + "---|" * (3 + len(MAIN))]
    for (rec, dname), g in sorted(groups.items()):
        cells = []
        for m in MAIN:
            if m in ("params_M", "GFLOPs"):
                vals = [r[m] for r in g if r.get(m) is not None]
                cells.append(f"{np.mean(vals):.2f}" if vals else "-")
            else:
                cells.append(fmt([r.get(m) for r in g]))
        lines.append(f"| {rec} | {dname} | {len(g)} | " + " | ".join(cells) + " |")
    txt = ("Values are mean ± sample std over seeds, in % except params (M) and GFLOPs. Test split unless marked "
           "\"val\"; pretraining runs are scored on their own (non-India) validation split.\n"
           "mAP50 (3 cl.) = mean AP50 over D00, D20, D40 (the test split has only 7 D10 boxes). "
           "AP50_rel_small = AP50 of objects under 1% of the image area; small_lowconf_share = share of small objects "
           "found (IoU>=0.5) but below the val-chosen threshold.\n\n"
           + "\n".join(lines) + "\n")
    print(txt)
    if a.out:
        Path(a.out).write_text(txt)


if __name__ == "__main__":
    main()

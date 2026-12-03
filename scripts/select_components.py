#!/usr/bin/env python3
"""
Choose which Phase-2 components go into the final model, using VALIDATION scores only.

Each candidate was trained once (seed 0) as "LiNT + TAL + one change". A change is kept if its best validation
mAP50 beats the LiNT + TAL reference (same seed) by at least the margin. The margin is the larger of --margin and
the seed-to-seed standard deviation of the reference (from its seed 0/1/2 runs, if present), so a change has to beat
training noise. From the assigner candidates only the best one is kept. The test split is never looked at here, so
the final test numbers stay unbiased. (All validation scores are Ultralytics' per-epoch values during training,
so they share one protocol.)

    python scripts/select_components.py --results runs_lint/results.jsonl --project runs_lint \
        --teacher runs_lint/teacher_yolo11m__tal__s0__640/weights/best.pt \
        --pretrain runs_lint/pretrain_lint__tal__rdd2022_noindia/weights/best.pt

Prints a JSON object: {"reference", "table", "chosen", "tag"}; "chosen" holds run_experiment.py arguments.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

CANDIDATES = [  # (group, run name pattern, run_experiment arguments, tag)
    ("assigner", "lint__ntta__s0__{sz}", {"assign": "ntta"}, "ntta"),
    ("assigner", "lint__nctal__s0__{sz}", {"assign": "nctal"}, "nctal"),
    ("assigner", "lint__ntta_nc__s0__{sz}", {"assign": "ntta_nc"}, "nttanc"),
    ("assigner", "lint__nctal_ncp0.5__s0__{sz}", {"assign": "nctal", "nc_power": 0.5}, "nctal05"),
    ("distill", "lint__tal_kd__s0__{sz}", {"distill_model": "<teacher>", "dis": 6.0}, "kd"),
    ("resolution", "lint__tal__s0__800", {"imgsz": 800, "batch": 16}, "800"),
    ("class_weights", "lint__tal_pw0.5__s0__{sz}", {"cls_pw": 0.5}, "pw"),
    ("pretrain", "lint__tal_pre__s0__{sz}", {"weights": "<pretrain>"}, "pre"),
]


def val_score(name: str, rows: dict, project: Path | None):
    r = rows.get(name)
    if r and r.get("val_mAP50_best") is not None:
        return float(r["val_mAP50_best"])
    if project is not None:  # older rows: read the run's training log if it is present
        f = project / name / "results.csv"
        if f.exists():
            import csv

            vals = [float({k.strip(): v for k, v in row.items()}["metrics/mAP50(B)"]) for row in csv.DictReader(open(f))]
            return max(vals) if vals else None
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    ap.add_argument("--project", default=None)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--reference", default="lint__tal__s{seed}__{sz}")
    ap.add_argument("--margin", type=float, default=0.005, help="minimum validation mAP50 gain to keep a component")
    ap.add_argument("--no-seed-noise", action="store_true", help="do not raise the margin to the reference's seed std")
    ap.add_argument("--teacher", default=None)
    ap.add_argument("--pretrain", default=None)
    a = ap.parse_args()
    rows = {}
    p = Path(a.results)
    if p.exists():
        for line in p.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                rows[r["run"]] = r
    project = Path(a.project) if a.project else None
    ref_name = a.reference.format(seed=0, sz=a.imgsz)
    ref = val_score(ref_name, rows, project)
    if ref is None:
        raise SystemExit(f"reference run {ref_name} has no validation score: attach the run that trained it "
                         "(PREV_OUT) or choose the components by hand")
    seeds = [v for v in (val_score(a.reference.format(seed=s, sz=a.imgsz), rows, project) for s in (0, 1, 2))
             if v is not None]
    seed_std = statistics.stdev(seeds) if len(seeds) >= 2 else None
    margin = a.margin if (a.no_seed_noise or seed_std is None) else max(a.margin, seed_std)
    table, best = [], {}
    for group, pat, args, tag in CANDIDATES:
        name = pat.format(sz=a.imgsz)
        v = val_score(name, rows, project)
        gain = None if v is None else v - ref
        keep = gain is not None and gain >= margin
        if "<teacher>" in json.dumps(args) and not a.teacher:
            keep = False
        if "<pretrain>" in json.dumps(args) and not a.pretrain:
            keep = False
        table.append({"group": group, "run": name, "val_mAP50": v, "gain_vs_ref": gain, "passes": keep})
        if keep and (group not in best or v > best[group][0]):
            best[group] = (v, args, tag)
    chosen, tags = {"arch": "lint", "assign": "tal"}, []
    for group in ("assigner", "distill", "resolution", "class_weights", "pretrain"):
        if group in best:
            _, args, tag = best[group]
            args = {k: (a.teacher if v == "<teacher>" else a.pretrain if v == "<pretrain>" else v) for k, v in args.items()}
            chosen.update(args)
            tags.append(tag)
    out = {"reference": {"run": ref_name, "val_mAP50": ref, "seed_values": seeds, "seed_std": seed_std},
           "margin_used": margin, "table": table, "chosen": chosen,
           "tag": "_".join(tags) or "tal"}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

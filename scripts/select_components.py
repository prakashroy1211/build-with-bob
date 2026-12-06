#!/usr/bin/env python3
"""
Choose which training changes go into the final model, using VALIDATION scores only.

Each candidate run is "base model + TAL + one change" (seed 0, more seeds if they exist). A change is kept if its
mean best validation mAP50 beats the plain base model (same size, mean over its seeds) by at least the margin.
The margin is the larger of --margin and the seed-to-seed standard deviation of the base model (from its seed 0/1/2
runs, if present), so a change has to beat training noise. From each group (assigner, resolution, pretraining) only
the best candidate is kept. The test split is never looked at here, so the final test numbers stay unbiased.
(All validation scores are Ultralytics' per-epoch values during training, so they share one protocol.)

Run names follow <base>__<recipe>__s<seed>__<imgsz>, e.g. yolo11__tal__s0__640 (reference) and
yolo11__nctal__s0__640 (candidate). LiNT-YOLO did not beat YOLO11n in phase P1, so the default base is "yolo11".

    python scripts/select_components.py --results runs_v2/results.jsonl --project runs_v2 \
        --teacher runs_v2/teacher_yolo11m__tal__s0__640/weights/best.pt \
        --pretrain runs_v2/pretrain_yolo11__tal__rdd2022split_noindia/weights/best.pt --ft-extra '{"optimizer": "SGD"}'

Prints a JSON object: {"reference", "table", "chosen", "tag"}; "chosen" holds run_experiment.py arguments.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

CANDIDATES = [  # (group, run name pattern, run_experiment arguments, tag)
    ("assigner", "{b}__ntta__s{seed}__{sz}", {"assign": "ntta"}, "ntta"),
    ("assigner", "{b}__nctal__s{seed}__{sz}", {"assign": "nctal"}, "nctal"),
    ("assigner", "{b}__ntta_nc__s{seed}__{sz}", {"assign": "ntta_nc"}, "nttanc"),
    ("assigner", "{b}__nctal_ncp0.5__s{seed}__{sz}", {"assign": "nctal", "nc_power": 0.5}, "nctal05"),
    ("distill", "{b}__tal_kd__s{seed}__{sz}", {"distill_model": "<teacher>", "dis": 6.0}, "kd"),
    ("resolution", "{b}__tal__s{seed}__800", {"imgsz": 800, "batch": 16}, "800"),
    ("resolution", "{b}__tal__s{seed}__960", {"imgsz": 960, "batch": 16}, "960"),
    ("class_weights", "{b}__tal_pw0.5__s{seed}__{sz}", {"cls_pw": 0.5}, "pw"),
    ("pretrain", "{b}__tal_pre__s{seed}__{sz}", {"weights": "<pretrain>"}, "pre"),
    ("pretrain", "{b}__tal_preft__s{seed}__{sz}", {"weights": "<pretrain>", "epochs": 100, "extra": "<ft_extra>"},
     "preft"),
]
GROUPS = ("assigner", "distill", "resolution", "class_weights", "pretrain")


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


def seed_scores(pattern: str, sz: int, rows: dict, project: Path | None, base: str) -> list[float]:
    vals = (val_score(pattern.format(b=base, seed=s, sz=sz), rows, project) for s in (0, 1, 2))
    return [v for v in vals if v is not None]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    ap.add_argument("--project", default=None)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--base", default="yolo11", help="run-name prefix of the base model (yolo11 = YOLO11n)")
    ap.add_argument("--arch", default="yolo11", help="--arch passed to run_experiment.py for the final model")
    ap.add_argument("--margin", type=float, default=0.005, help="minimum validation mAP50 gain to keep a component")
    ap.add_argument("--no-seed-noise", action="store_true", help="do not raise the margin to the reference's seed std")
    ap.add_argument("--teacher", default=None)
    ap.add_argument("--pretrain", default=None)
    ap.add_argument("--ft-extra", default="{}", help="JSON train() arguments of the gentle fine-tune (preft)")
    a = ap.parse_args()
    rows = {}
    p = Path(a.results)
    if p.exists():
        for line in p.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                rows[r["run"]] = r
    project = Path(a.project) if a.project else None
    ref_pat = "{b}__tal__s{seed}__{sz}"
    ref_seeds = seed_scores(ref_pat, a.imgsz, rows, project, a.base)
    if not ref_seeds:
        raise SystemExit(f"reference run {ref_pat.format(b=a.base, seed=0, sz=a.imgsz)} has no validation score: run "
                         "phase B (or attach the run in PREV_OUT), or choose the components by hand")
    ref = statistics.mean(ref_seeds)
    seed_std = statistics.stdev(ref_seeds) if len(ref_seeds) >= 2 else None
    margin = a.margin if (a.no_seed_noise or seed_std is None) else max(a.margin, seed_std)
    table, best = [], {}
    for group, pat, args, tag in CANDIDATES:
        vals = seed_scores(pat, a.imgsz, rows, project, a.base)
        v = statistics.mean(vals) if vals else None
        gain = None if v is None else v - ref
        keep = gain is not None and gain >= margin
        if ("<teacher>" in json.dumps(args) and not a.teacher) or ("<pretrain>" in json.dumps(args) and not a.pretrain):
            keep = False
        table.append({"group": group, "run": pat.format(b=a.base, seed=0, sz=a.imgsz), "seeds": len(vals),
                      "val_mAP50": v, "gain_vs_ref": gain, "passes": keep})
        if keep and (group not in best or v > best[group][0]):
            best[group] = (v, args, tag)
    sub = {"<teacher>": a.teacher, "<pretrain>": a.pretrain, "<ft_extra>": a.ft_extra}
    chosen, tags = {"arch": a.arch, "assign": "tal"}, []
    for group in GROUPS:
        if group in best:
            _, args, tag = best[group]
            chosen.update({k: sub.get(v, v) if isinstance(v, str) else v for k, v in args.items()})
            tags.append(tag)
    out = {"reference": {"run": ref_pat.format(b=a.base, seed=0, sz=a.imgsz), "val_mAP50": ref,
                         "seed_values": ref_seeds, "seed_std": seed_std},
           "margin_used": margin, "table": table, "chosen": chosen, "tag": "_".join(tags) or "tal"}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

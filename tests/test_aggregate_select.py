"""Tables group runs by recipe (seed removed); component selection is based on YOLO11n and uses seed means."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _rows(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _row(run, val, test=0.3, **kw):
    r = {"run": run, "data": "clean_v2", "val_mAP50_best": val, "mAP50": test, "mAP50_95": test / 2.5, "P": 0.4,
         "R": 0.3, "AP50_D00": 0.3, "AP50_D10": 0.0, "AP50_D20": 0.6, "AP50_D40": 0.45, "params_M": 2.6, "GFLOPs": 6.4}
    r.update(kw)
    return r


def test_aggregate_groups_by_recipe(tmp_path):
    j = tmp_path / "results.jsonl"
    _rows(j, [_row("yolo11__tal__s0__640", 0.38, 0.35), _row("yolo11__tal__s1__640", 0.39, 0.33),
              _row("yolo11__tal_pre__s0__640", 0.39, 0.33), _row("yolo11__tal_preft__s0__640", 0.40, 0.36)])
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "aggregate.py"), str(j)], capture_output=True,
                         text=True, check=True).stdout
    lines = {l.split("|")[1].strip(): l for l in out.splitlines() if l.startswith("| yolo11")}
    assert set(lines) == {"yolo11__tal__640", "yolo11__tal_pre__640", "yolo11__tal_preft__640"}
    assert "| 2 | 34.0 ± 1.4 | 45.0 ± 0.0 |" in lines["yolo11__tal__640"]   # seeds, mAP50, mean of D00/D20/D40


def test_selection_uses_yolo11_base_and_seed_means(tmp_path):
    j = tmp_path / "results.jsonl"
    _rows(j, [_row("yolo11__tal__s0__640", 0.378), _row("yolo11__tal__s1__640", 0.391), _row("yolo11__tal__s2__640", 0.374),
              _row("yolo11__tal_pre__s0__640", 0.387), _row("yolo11__tal_pre__s1__640", 0.395),
              _row("yolo11__tal_pre__s2__640", 0.379),                       # mean +0.006 < seed std 0.009: rejected
              _row("yolo11__tal_preft__s0__640", 0.400),                     # +0.019: kept, beats "pre" in its group
              _row("yolo11__tal__s0__960", 0.395), _row("yolo11__tal__s0__800", 0.389),
              _row("yolo11__nctal__s0__640", 0.384)])                        # +0.003: rejected
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "select_components.py"), "--results", str(j),
                        "--pretrain", "pre.pt", "--ft-extra", '{"optimizer": "SGD"}'], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    sel = json.loads(r.stdout)
    assert abs(sel["reference"]["val_mAP50"] - 0.381) < 1e-3 and len(sel["reference"]["seed_values"]) == 3
    assert sel["tag"] == "960_preft"
    assert sel["chosen"] == {"arch": "yolo11", "assign": "tal", "imgsz": 960, "batch": 16, "weights": "pre.pt",
                             "epochs": 100, "extra": '{"optimizer": "SGD"}'}


def test_selection_needs_baseline(tmp_path):
    j = tmp_path / "results.jsonl"
    _rows(j, [_row("yolo11__nctal__s0__640", 0.4)])
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "select_components.py"), "--results", str(j)],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "phase B" in r.stderr

#!/usr/bin/env python3
"""Generate kaggle/LiNT_YOLO_kaggle.ipynb (run: python kaggle/make_notebook.py)."""
import json
from pathlib import Path

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})


md(r"""
# LiNT-YOLO on RDD2022-India: audit, clean, train, evaluate

End-to-end pipeline for the paper experiments. Turn on **GPU T4 x2** (or T4 x1) and **Internet** in the
notebook settings.

**Labels v2.** Class 3 of the Hugging Face dataset holds no potholes (it is the official D44/D01/D43/D11/D50 classes;
the 3,187 official potholes are missing). Section 2 therefore replaces every label with the official RDD annotations
(`data_tools/fixed_labels/india_labels_v2_official.zip`, built by `data_tools/rebuild_from_official.py`) and applies
the reviewed decisions (`data_tools/audit_results/label_decisions_v2.csv`, train/val only). Results from runs on the
old labels (Phase A0, folder `runs_lint`) are not comparable and are not merged. See `docs/LABEL_FIX_V2.md`.

* One Kaggle session lasts at most 12 h, so the experiment matrix is split into **phases**. Run a phase, save
  the version (outputs persist), then attach the previous output as an input to continue: finished runs are
  skipped automatically (they are read from `results.jsonl`).
* Priority order: Phase **A** (main 2x2 ablation, 3 seeds) is the paper's core table. Then **C** (assigner
  comparison), **B** (architecture components), **D** (tolerance sensitivity), **E** (effect of cleaning),
  **F** (other detectors).
* Model selection uses **val** only; the test split is touched once per run for the final numbers.
""")

code(r"""
# ---------------- CONFIG ----------------
PHASE      = "A"            # A | B | C | D | E | F | "A0" (seed 0 of A only, quick look)
SEEDS      = [0, 1, 2]
EPOCHS     = 150            # with patience 50; your earlier best epoch was ~76
IMGSZ      = 640            # 736 keeps the native 720x720 resolution (+32% FLOPs); report separately
BATCH      = 32
DEVICE     = "0,1"          # "0" on a single T4
WORKERS    = 4
REPO_URL   = "https://github.com/prakashroy1211/build-with-bob.git"
REPO_BRANCH= "claude/upbeat-hypatia-67vcos"
HF_DATASET = "aiswarya9302/RDD_2022India_balanced_augmented"
LOCAL_DATA = None           # e.g. "/kaggle/input/rdd2022-india-aug" to skip the download
DECISIONS  = "data_tools/audit_results/label_decisions_v2.csv"   # reviewed label decisions (train/val), or None
PREV_OUT   = None           # e.g. "/kaggle/input/lint-yolo-phase-a" (previous version's output) to resume
WORK       = "/kaggle/working"
""")

code(r"""
!pip -q install ultralytics pycocotools onnxruntime
import os, sys, json, subprocess, shutil
from pathlib import Path
""")

md("## 1. Code")
code(r"""
REPO = Path(WORK) / "build-with-bob"
if not REPO.exists():
    url = REPO_URL
    try:  # private repo: add a GitHub token as a Kaggle secret named GITHUB_TOKEN
        from kaggle_secrets import UserSecretsClient
        tok = UserSecretsClient().get_secret("GITHUB_TOKEN")
        url = url.replace("https://", f"https://{tok}@")
    except Exception:
        pass
    subprocess.run(["git", "clone", "-b", REPO_BRANCH, "--depth", "1", url, str(REPO)], check=True)
sys.path.insert(0, str(REPO))
os.environ["PYTHONPATH"] = str(REPO) + os.pathsep + os.environ.get("PYTHONPATH", "")
!cd {REPO} && python -m pytest -q tests -p no:cacheprovider
""")

md("## 2. Data")
code(r"""
DATA = Path(WORK) / "data"
AUG = Path(LOCAL_DATA) if LOCAL_DATA else DATA / "augmented"
if not LOCAL_DATA and not (AUG / "train").exists():
    from huggingface_hub import snapshot_download
    token = None
    try:
        from kaggle_secrets import UserSecretsClient
        token = UserSecretsClient().get_secret("HF_TOKEN")  # avoids HTTP 429 rate limits
    except Exception:
        pass
    snapshot_download(HF_DATASET, repo_type="dataset", local_dir=str(AUG), token=token, max_workers=8)
for sp in ("train", "val", "test"):
    print(sp, len(list((AUG / sp / "images").glob("*"))), "images")
# labels v2: official annotations (correct class map) + the reviewed decisions; images stay the dataset's own
LABELS_ZIP = REPO / "data_tools/fixed_labels/india_labels_v2_official.zip"
def labels_v2(out, decisions):
    if not (Path(out) / "data.yaml").exists():
        cmd = [sys.executable, f"{REPO}/data_tools/rebuild_from_official.py", "apply", "--root", str(AUG),
               "--labels-zip", str(LABELS_ZIP), "--out", str(out)]
        if decisions:
            cmd += ["--decisions", str(decisions if Path(decisions).is_absolute() else REPO / decisions)]
        subprocess.run(cmd, check=True)
    return Path(out)
RAW = labels_v2(DATA / "rdd_v2", DECISIONS)            # reviewed labels (main experiments)
RAW_OFF = labels_v2(DATA / "rdd_v2_official", None)    # official labels without the review (Phase E)
""")

md("""## 3. Label audit (read-only) and review sheets

Writes `audit/summary.md`, `flags.csv`, `objects.csv`, PNG review sheets and
`review_decisions_template.csv`. Fill its `action` column (keep / drop / relabel / adjust) offline, upload it,
set `DECISIONS`, and re-run section 4 to apply your manual fixes.""")
code(r"""
AUD = Path(WORK) / "audit"
if not (AUD / "summary.md").exists():
    !python {REPO}/data_tools/rdd_audit.py audit --root {RAW} --out {AUD}
    !python {REPO}/data_tools/rdd_audit.py review --root {RAW} --audit {AUD} --max-per-issue 48
    !python {REPO}/data_tools/rdd_audit.py template --audit {AUD}
print(open(AUD / "summary.md").read())
""")

md("""## 4. Cleaned dataset

Automatic fixes only touch unambiguous problems: doubled annotation sets, same-class duplicates (IoU >= 0.85)
and boxes outside the image. The reviewed decisions were applied in section 2 (`rdd_v2/changes_vs_official.csv`).
Every automatic change is logged in `changes.csv` (report both in the paper).""")
code(r"""
CLEAN, CLEAN_OFF = DATA / "clean_v2", DATA / "clean_v2_official"
for raw, out in ((RAW, CLEAN), (RAW_OFF, CLEAN_OFF)):
    if not (out / "data.yaml").exists():
        !python {REPO}/data_tools/rdd_audit.py clean --root {raw} --out {out}
print(open(CLEAN / "changes.csv").read()[:3000])
# DATA_ORIG: official labels without the review (Phase E trains on it; section 6 also evaluates on its test split)
DATA_CLEAN = str(CLEAN / "data.yaml"); DATA_ORIG = str(CLEAN_OFF / "data.yaml")
""")

md("""## 5. Experiment matrix

Each cell = (architecture, assigner). `yolo11+tal` is plain YOLO11n. All cells start from the same COCO
weights, data, schedule and seeds.""")
code(r"""
PHASES = {
  # core 2x2: does each contribution help on its own, and together?
  "A": [("yolo11", "tal", {}), ("yolo11", "ntta", {}), ("lint", "tal", {}), ("lint", "ntta", {})],
  # architecture components (same deployed graph for dlrb / dlrb_plain / dlrb_acnet)
  "B": [("dlrb_plain", "ntta", {}), ("dlrb_acnet", "ntta", {}), ("dlrb", "ntta", {}), ("sdi", "ntta", {}),
        ("lint_plus", "ntta", {})],
  # assigner comparison on the full architecture
  "C": [("lint", "iou", {}), ("lint", "nwd", {}), ("lint", "inner", {}), ("lint", "ntta_iso", {})],
  # tolerance sensitivity (tau_s = 0.05 and tau_l are settings; the doubled-annotation proxy is not a pothole measurement)
  "D": [("lint", "ntta", {"tau_l": 0.10}), ("lint", "ntta", {"tau_l": 0.30}), ("lint", "ntta", {"tau_s": 0.02})],
  # effect of the label review: train on the official labels without the reviewed decisions
  "E": [("yolo11", "tal", {"data": "orig"}), ("lint", "ntta", {"data": "orig"})],
  # other detectors with the default loss, and NT-TAL on YOLOv8n / YOLO11s (generality)
  "F": [("yolo11", "tal", {"weights": "yolov8n.pt"}), ("yolo11", "ntta", {"weights": "yolov8n.pt"}),
        ("yolo11", "tal", {"weights": "yolo11s.pt"}), ("yolo11", "ntta", {"weights": "yolo11s.pt"}),
        ("yolo11", "tal", {"weights": "yolo26n.pt"})],
}
cells = PHASES["A"] if PHASE == "A0" else PHASES[PHASE]
seeds = [0] if PHASE in ("A0", "D") else SEEDS
PROJECT = Path(WORK) / "runs_v2"     # new folder: runs on the old labels (runs_lint) are not comparable
PROJECT.mkdir(exist_ok=True)
if PREV_OUT:  # resume: bring previous runs and results into this session
    for f in ("results.jsonl", "results.csv"):
        src = Path(PREV_OUT) / "runs_v2" / f
        if src.exists() and not (PROJECT / f).exists():
            shutil.copy(src, PROJECT / f)
done = set()
if (PROJECT / "results.jsonl").exists():
    done = {json.loads(l)["run"] for l in open(PROJECT / "results.jsonl") if l.strip()}

for arch, assign, opt in cells:
    for seed in seeds:
        w = opt.get("weights", "yolo11n.pt")
        tag = "" if w == "yolo11n.pt" else "_" + w.split(".")[0]
        tag += "" if opt.get("data") != "orig" else "_officiallabels"
        tag += "".join(f"_{k}{v}" for k, v in opt.items() if k.startswith("tau"))
        name = f"{arch}__{assign}{tag}__s{seed}__{IMGSZ}"
        if name in done:
            print("skip (done):", name); continue
        cmd = [sys.executable, f"{REPO}/scripts/run_experiment.py", "--data", DATA_ORIG if opt.get("data") == "orig" else DATA_CLEAN,
               "--arch", arch, "--assign", assign, "--seed", str(seed), "--epochs", str(EPOCHS), "--imgsz", str(IMGSZ),
               "--batch", str(BATCH), "--device", DEVICE, "--workers", str(WORKERS), "--project", str(PROJECT),
               "--name", name, "--weights", w]
        for k in ("tau_l", "tau_s"):
            if k in opt: cmd += [f"--{k.replace('_', '-')}", str(opt[k])]
        print(" ".join(cmd)); subprocess.run(cmd, check=True)
""")

md("## 6. Tables, significance and speed")
code(r"""
!python {REPO}/scripts/aggregate.py {PROJECT}/results.jsonl --out {PROJECT}/tables.md
""")
code(r"""
# paired bootstrap over test images (seed 0): baseline vs each Phase-A cell, per size/elongation stratum
base = PROJECT / f"yolo11__tal__s0__{IMGSZ}" / "lint_eval_test.json"
for other in (f"yolo11__ntta__s0__{IMGSZ}", f"lint__tal__s0__{IMGSZ}", f"lint__ntta__s0__{IMGSZ}"):
    f = PROJECT / other / "lint_eval_test.json"
    if base.exists() and f.exists():
        print("\n###", other, "vs yolo11__tal")
        !python -m lint_yolo.evaluate compare --a {base} --b {f} --n-boot 1000 --out {PROJECT}/{other}_vs_base.json
""")
code(r"""
# supplementary: evaluate the main models also on a test split with the same review applied (the headline numbers
# above use the official test labels)
if DECISIONS and not (DATA / "rdd_v2_testrev" / "data.yaml").exists():
    subprocess.run([sys.executable, f"{REPO}/data_tools/rebuild_from_official.py", "apply", "--root", str(AUG),
                    "--labels-zip", str(LABELS_ZIP), "--out", str(DATA / "rdd_v2_testrev"), "--decision-splits", "train,val,test",
                    "--decisions", str(DECISIONS if Path(DECISIONS).is_absolute() else REPO / DECISIONS)], check=True)
DATA_TESTREV = str(DATA / "rdd_v2_testrev" / "data.yaml")
for run in (f"yolo11__tal__s0__{IMGSZ}", f"lint__tal__s0__{IMGSZ}", f"lint__ntta__s0__{IMGSZ}"):
    wts = PROJECT / run / "weights" / "best.pt"
    if DECISIONS and wts.exists():
        !python -m lint_yolo.evaluate run --weights {wts} --data {DATA_TESTREV} --split test --imgsz {IMGSZ} --device 0 --nms-iou 0.5 --out {PROJECT}/{run}/lint_eval_test_relabelled.json
""")
code(r"""
# deployment speed on the T4 (FP16) and ONNX Runtime on CPU, fused models
wts = [str(PROJECT / r / "weights/best.pt") for r in (f"yolo11__tal__s0__{IMGSZ}", f"lint__ntta__s0__{IMGSZ}")
       if (PROJECT / r / "weights/best.pt").exists()]
if wts:
    !python {REPO}/scripts/benchmark.py --weights {" ".join(wts)} --device 0 --half --runs 300 --onnx --imgsz {IMGSZ} --out {PROJECT}/benchmark_t4.json
""")
code(r"""
!cd {WORK} && zip -qr lint_results.zip runs_v2/results.* runs_v2/tables.md runs_v2/*_vs_base.json runs_v2/benchmark_t4.json audit/summary.md audit/flags.csv data/clean_v2/changes.csv data/rdd_v2/changes_vs_official.csv 2>/dev/null; ls -la {WORK}/lint_results.zip
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = Path(__file__).with_name("LiNT_YOLO_kaggle.ipynb")
out.write_text(json.dumps(nb, indent=1))
print("wrote", out)

#!/usr/bin/env python3
"""Generate kaggle/LiNT_YOLO_phase2.ipynb (run: python kaggle/make_notebook_phase2.py)."""
import json
from pathlib import Path

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})


md(r"""
# LiNT-YOLO, Phase 2: raising precision and accuracy

Phase A0 (seed 0) results and the error analysis are in `docs/RESULTS_PHASE_A0.md`. Summary of what to run next,
in priority order (GPU T4 x2, Internet on). Each phase skips runs that already finished (`results.jsonl`).

| PHASE | Runs | Why | ~GPU-h |
|---|---|---|---|
| `P1` seeds | YOLO11n+TAL and LiNT+TAL, seeds 1, 2 | the paper's main claim needs 3 seeds | 10 |
| `P5a` teacher | YOLO11m+TAL (seed 0) | teacher for distillation | 5 |
| `P5b` distill | LiNT+TAL distilled from YOLO11m, seeds 0-2; YOLO11n+TAL distilled (seed 0) | precision at zero inference cost | 10 |
| `P3` assigner v2 | LiNT + NC-TAL, LiNT + ntta_nc, LiNT + NC-TAL (power 0.5) | keep NT-TAL's small-object recall without its precision loss | 8 |
| `P4` resolution | LiNT+TAL and YOLO11n+TAL trained at 800 px | small damage; only training-time resolution can help | 8 |
| `P6` pretrain | RDD2022 without India (40 ep) -> fine-tune LiNT on India, seeds 0-2 | more D10 and small damage examples | 12 |
| `P2` arch ablation | dlrb_plain / dlrb_acnet / dlrb / sdi / lint_plus (all +TAL) | which block matters (paper table) | 12 |
| `P7` class weights | LiNT+TAL with cls_pw 0.5 | rare D10 | 2.5 |
| `P8` RF-DETR | RF-DETR-S at 704 px | transformer baseline / possible teacher | 5 |

All evaluation uses **NMS IoU 0.5** (chosen on validation; removes duplicate false positives) for every model.
""")

code(r"""
# ---------------- CONFIG ----------------
PHASE      = "P1"
EPOCHS     = 150
IMGSZ      = 640
BATCH      = 32
DEVICE     = "0,1"           # "0" on a single T4
WORKERS    = 4
NMS_IOU    = 0.5
REPO_URL   = "https://github.com/prakashroy1211/build-with-bob.git"
REPO_BRANCH= "claude/upbeat-hypatia-67vcos"
HF_DATASET = "aiswarya9302/RDD_2022India_balanced_augmented"
HF_CKPT_REPO = "aiswarya9302/lint-yolo-checkpoints"   # checkpoints are uploaded here after every save (needs HF_TOKEN)
RDD2022_ROOT = "/kaggle/input/rdd2022/RDD2022"        # attach an RDD2022 dataset for P6; folder with Japan/, Czech/ ...
TEACHER    = None            # set to a trained teacher best.pt for P5b, or leave None to use P5a's output
DECISIONS  = None            # your filled review_decisions_template.csv, or None
PREV_OUT   = None            # previous version's output folder, to resume
WORK       = "/kaggle/working"
""")

code(r"""
!pip -q install ultralytics==8.4.223 pycocotools onnxruntime huggingface_hub
import os, sys, json, subprocess, shutil
from pathlib import Path
try:
    from kaggle_secrets import UserSecretsClient
    _s = UserSecretsClient()
    for k in ("HF_TOKEN", "GITHUB_TOKEN"):
        try: os.environ[k] = _s.get_secret(k)
        except Exception: pass
except Exception:
    pass
if os.environ.get("HF_TOKEN") and HF_CKPT_REPO:
    os.environ["LINT_HF_REPO_ID"] = HF_CKPT_REPO   # LiNTTrainer uploads last/best after every save
""")

code(r"""
REPO = Path(WORK) / "build-with-bob"
if not REPO.exists():
    url = REPO_URL.replace("https://", f"https://{os.environ['GITHUB_TOKEN']}@") if os.environ.get("GITHUB_TOKEN") else REPO_URL
    subprocess.run(["git", "clone", "-b", REPO_BRANCH, "--depth", "1", url, str(REPO)], check=True)
sys.path.insert(0, str(REPO))
os.environ["PYTHONPATH"] = str(REPO) + os.pathsep + os.environ.get("PYTHONPATH", "")
!cd {REPO} && python -m pytest -q tests -p no:cacheprovider
""")

code(r"""
DATA = Path(WORK) / "data"; AUG = DATA / "augmented"; CLEAN = DATA / "clean"
if not (AUG / "train").exists():
    from huggingface_hub import snapshot_download
    snapshot_download(HF_DATASET, repo_type="dataset", local_dir=str(AUG), token=os.environ.get("HF_TOKEN"), max_workers=8)
if not (CLEAN / "data.yaml").exists():
    dec = f"--decisions {DECISIONS}" if DECISIONS else ""
    !python {REPO}/data_tools/rdd_audit.py clean --root {AUG} --out {CLEAN} {dec}
DATA_CLEAN = str(CLEAN / "data.yaml")
PROJECT = Path(WORK) / "runs_lint"; PROJECT.mkdir(exist_ok=True)
if PREV_OUT:
    for f in ("results.jsonl", "results.csv"):
        src = Path(PREV_OUT) / "runs_lint" / f
        if src.exists() and not (PROJECT / f).exists():
            shutil.copy(src, PROJECT / f)
def done_runs():
    p = PROJECT / "results.jsonl"
    return {json.loads(l)["run"] for l in open(p) if l.strip()} if p.exists() else set()
def run(name, **kw):
    if name in done_runs():
        print("skip (done):", name); return
    args = dict(data=DATA_CLEAN, arch="lint", assign="tal", seed=0, epochs=EPOCHS, imgsz=IMGSZ, batch=BATCH,
                device=DEVICE, workers=WORKERS, project=str(PROJECT), nms_iou=NMS_IOU, name=name, weights="yolo11n.pt")
    args.update(kw)
    cmd = [sys.executable, f"{REPO}/scripts/run_experiment.py"]
    for k, v in args.items():
        if v is None: continue
        cmd += [f"--{k.replace('_', '-')}", str(v)]
    print(" ".join(cmd)); subprocess.run(cmd, check=True)
""")

md("## Phases")
code(r"""
if PHASE == "P1":   # seeds for the main comparison
    for s in (1, 2):
        run(f"yolo11__tal__s{s}__{IMGSZ}", arch="yolo11", seed=s)
        run(f"lint__tal__s{s}__{IMGSZ}", arch="lint", seed=s)

if PHASE == "P5a":  # teacher (bigger model, same data, same protocol)
    run(f"teacher_yolo11m__tal__s0__{IMGSZ}", arch="yolo11", weights="yolo11m.pt", batch=16)

if PHASE == "P5b":  # distillation into the nano students (teacher not deployed)
    t = TEACHER or str(PROJECT / f"teacher_yolo11m__tal__s0__{IMGSZ}" / "weights" / "best.pt")
    for s in (0, 1, 2):
        run(f"lint__tal_kd__s{s}__{IMGSZ}", arch="lint", seed=s, distill_model=t, dis=6.0)
    run(f"yolo11__tal_kd__s0__{IMGSZ}", arch="yolo11", distill_model=t, dis=6.0)

if PHASE == "P3":   # assigner v2
    run(f"lint__nctal__s0__{IMGSZ}", assign="nctal")
    run(f"lint__ntta_nc__s0__{IMGSZ}", assign="ntta_nc")
    run(f"lint__nctal_ncp0.5__s0__{IMGSZ}", assign="nctal", nc_power=0.5)

if PHASE == "P4":   # training-time resolution
    run("lint__tal__s0__800", imgsz=800, batch=16)
    run("yolo11__tal__s0__800", arch="yolo11", imgsz=800, batch=16)

if PHASE == "P7":
    run(f"lint__tal_pw0.5__s0__{IMGSZ}", cls_pw=0.5)

if PHASE == "P2":   # architecture components, all with TAL
    for arch in ("dlrb_plain", "dlrb_acnet", "dlrb", "sdi", "lint_plus"):
        run(f"{arch}__tal__s0__{IMGSZ}", arch=arch)
""")

md("""### P6: multi-country pretraining (attach an RDD2022 dataset with the original Pascal VOC folders)
India is excluded from pretraining, so no India validation/test image is seen before fine-tuning.""")
code(r"""
if PHASE == "P6":
    PRE = Path(WORK) / "rdd2022_noindia"
    if not (PRE / "data.yaml").exists():
        subprocess.run([sys.executable, f"{REPO}/data_tools/rdd2022_to_yolo.py", "--root", RDD2022_ROOT, "--out", str(PRE),
                        "--countries", "Japan", "Czech", "United_States", "China_MotorBike", "Norway",
                        "--val-frac", "0.05"], check=True)
    run("pretrain_lint__tal__rdd2022_noindia", data=str(PRE / "data.yaml"), epochs=40, test_split="val")
    pre_best = PROJECT / "pretrain_lint__tal__rdd2022_noindia" / "weights" / "best.pt"
    for s in (0, 1, 2):
        run(f"lint__tal_pre__s{s}__{IMGSZ}", weights=str(pre_best), seed=s)
""")

md("""### P8: RF-DETR baseline (transformer, ~32 M parameters)
Uses the same cleaned split and the same evaluator. The first run is a 1-epoch smoke test.""")
code(r"""
if PHASE == "P8":
    subprocess.run([sys.executable, "-m", "pip", "-q", "install", "rfdetr[train,loggers]"], check=True)
    out = Path(WORK) / "runs_rfdetr"
    rf = [sys.executable, f"{REPO}/scripts/rfdetr_baseline.py"]
    common = ["--data", DATA_CLEAN, "--variant", "small", "--resolution", "704", "--batch", "8", "--grad-accum", "2"]
    subprocess.run(rf + ["train", *common, "--epochs", "1", "--out", str(out / "smoke")], check=True)   # smoke test
    subprocess.run(rf + ["train", *common, "--epochs", "60", "--out", str(out / "small_704")], check=True)
    subprocess.run(rf + ["eval", "--checkpoint", str(out / "small_704" / "checkpoint_best_total.pth"), "--data", DATA_CLEAN,
                         "--resolution", "704", "--out", str(out / "small_704" / "eval_test.json")], check=True)
""")

md("## Tables and significance")
code(r"""
!python {REPO}/scripts/aggregate.py {PROJECT}/results.jsonl --out {PROJECT}/tables.md
# paired bootstrap of every run against the seed-matched YOLO11n + TAL baseline
import glob
for f in sorted(glob.glob(str(PROJECT / "*" / "lint_eval_test.json"))):
    name = Path(f).parent.name
    seed = name.split("__s")[-1].split("__")[0] if "__s" in name else "0"
    base = PROJECT / f"yolo11__tal__s{seed}__{IMGSZ}" / "lint_eval_test.json"
    if base.exists() and Path(f).parent.name != base.parent.name:
        print("\n###", name)
        !python -m lint_yolo.evaluate compare --a {base} --b {f} --n-boot 1000 --out {Path(f).parent}/vs_baseline.json
""")
code(r"""
!cd {WORK} && zip -qr phase2_results.zip runs_lint/results.* runs_lint/tables.md runs_lint/*/vs_baseline.json runs_lint/*/lint_eval_test.json 2>/dev/null; ls -la {WORK}/phase2_results.zip
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = Path(__file__).with_name("LiNT_YOLO_phase2.ipynb")
out.write_text(json.dumps(nb, indent=1))
print("wrote", out)

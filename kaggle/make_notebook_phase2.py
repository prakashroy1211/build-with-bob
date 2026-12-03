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
| `PC` combine | final model = LiNT + every change that helped **on validation**, seeds 0-2, plus YOLO11n trained with the same recipe, seeds 0-2 | the paper's final model and its fair baseline | 15-20 |

All evaluation uses **NMS IoU 0.5** (chosen on validation; removes duplicate false positives) for every model.

**Resuming across Kaggle versions.** Kaggle stops a session after 12 h, so run one phase per version. Attach the
previous versions' outputs and list them in `PREV_OUT`: their run folders and `results.jsonl` rows are merged, and
finished runs are skipped. Runs that were evaluated with another NMS IoU (Phase A0 used 0.7) are re-evaluated once
at `NMS_IOU`, without retraining.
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
DECISIONS  = None            # reviewed label decisions, used by PC only, e.g.
                             # "data_tools/audit_results/proposed_label_fixes.csv" after you have checked it
PREV_OUT   = []              # earlier outputs to merge, e.g. ["/kaggle/input/lint-yolo-phase-a0", "/kaggle/input/lint-yolo-p1"]
PC_MARGIN  = 0.005           # PC: a change must add at least this much validation mAP50 (raised to the seed std)
PC_OVERRIDE= None            # PC: set a dict to choose by hand, e.g. {"arch": "lint", "assign": "nctal", "cls_pw": 0.5}
PC_TAG     = "custom"        # PC: run-name tag used with PC_OVERRIDE
PC_SEEDS   = (0, 1, 2)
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
DATA = Path(WORK) / "data"; AUG = DATA / "augmented"; CLEAN = DATA / "clean"; REVIEWED = DATA / "clean_reviewed"
if not (AUG / "train").exists():
    from huggingface_hub import snapshot_download
    snapshot_download(HF_DATASET, repo_type="dataset", local_dir=str(AUG), token=os.environ.get("HF_TOKEN"), max_workers=8)
if not (CLEAN / "data.yaml").exists():   # automatic fixes only (doubled annotations merged); used by every phase
    subprocess.run([sys.executable, f"{REPO}/data_tools/rdd_audit.py", "clean", "--root", str(AUG), "--out", str(CLEAN)], check=True)
DATA_CLEAN = str(CLEAN / "data.yaml")
DATA_REVIEWED = None                     # automatic fixes + your reviewed decisions (train/val only); used by PC
if DECISIONS:
    dec = Path(DECISIONS) if Path(DECISIONS).is_absolute() else REPO / DECISIONS
    if not (REVIEWED / "data.yaml").exists():
        subprocess.run([sys.executable, f"{REPO}/data_tools/rdd_audit.py", "clean", "--root", str(AUG), "--out", str(REVIEWED),
                        "--decisions", str(dec)], check=True)
    DATA_REVIEWED = str(REVIEWED / "data.yaml")
PROJECT = Path(WORK) / "runs_lint"; PROJECT.mkdir(exist_ok=True)

def read_rows():
    p = PROJECT / "results.jsonl"
    return [json.loads(l) for l in open(p) if l.strip()] if p.exists() else []
def done_runs():
    return {r["run"] for r in read_rows()}

def evaluate_only(r):
    # re-evaluate a finished run at NMS_IOU without retraining (appends a fresh results row)
    cmd = [sys.executable, f"{REPO}/scripts/run_experiment.py", "--skip-train", "--data", DATA_CLEAN, "--project", str(PROJECT),
           "--name", r["run"], "--arch", r.get("arch", "lint"), "--assign", r.get("assign", "tal"), "--seed", str(r.get("seed", 0)),
           "--imgsz", str(r.get("imgsz", IMGSZ)), "--device", DEVICE, "--nms-iou", str(NMS_IOU),
           "--weights", r.get("base_weights") or "yolo11n.pt"]
    if r.get("nc_power") is not None: cmd += ["--nc-power", str(r["nc_power"])]
    if r.get("teacher"): cmd += ["--distill-model", r["teacher"]]   # only recorded, nothing is distilled here
    if r.get("dis") is not None: cmd += ["--dis", str(r["dis"])]
    if r.get("cls_pw"): cmd += ["--cls-pw", str(r["cls_pw"])]
    print(" ".join(cmd)); subprocess.run(cmd, check=True)

# merge earlier versions: copy their run folders, keep their rows, re-evaluate rows made with another NMS IoU
prev = [PREV_OUT] if isinstance(PREV_OUT, (str, Path)) else list(PREV_OUT or [])
seen, stale = done_runs(), []
for d in prev:
    src = Path(d) / "runs_lint" if (Path(d) / "runs_lint").exists() else Path(d)
    for rd in (sorted(x for x in src.iterdir() if x.is_dir()) if src.exists() else []):
        if not (PROJECT / rd.name).exists():
            shutil.copytree(rd, PROJECT / rd.name)
    j = src / "results.jsonl"
    for l in (open(j) if j.exists() else []):
        if not l.strip(): continue
        r = json.loads(l)
        if r["run"] in seen: continue
        seen.add(r["run"])
        if (abs(float(r.get("nms_iou", 0.7)) - NMS_IOU) > 1e-9 and not r["run"].startswith("pretrain_")
                and (PROJECT / r["run"] / "weights" / "best.pt").exists()):
            stale.append(r)
        else:
            with open(PROJECT / "results.jsonl", "a") as fh: fh.write(json.dumps(r) + "\n")
for r in stale:
    evaluate_only(r)

def fetch_weights(name):
    # best.pt of a finished run: local (or merged from PREV_OUT) first, then the Hugging Face checkpoint repo
    p = PROJECT / name / "weights" / "best.pt"
    if p.exists(): return str(p)
    if HF_CKPT_REPO and os.environ.get("HF_TOKEN"):
        from huggingface_hub import hf_hub_download
        try:
            return hf_hub_download(HF_CKPT_REPO, f"runs/{name}/weights/best.pt", repo_type="model",
                                   token=os.environ["HF_TOKEN"], local_dir=str(Path(WORK) / "hf_ckpt"))
        except Exception as e:
            print(f"{name}: no checkpoint on {HF_CKPT_REPO} ({type(e).__name__})")
    return None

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
    t = TEACHER or fetch_weights(f"teacher_yolo11m__tal__s0__{IMGSZ}")
    assert t, "no teacher: run P5a first, attach its output in PREV_OUT, or set TEACHER"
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
def pretrain(arch):
    # 40 epochs on RDD2022 without India; returns the checkpoint to fine-tune from
    name = f"pretrain_{arch}__tal__rdd2022_noindia"
    w = fetch_weights(name)
    if w: return w
    PRE = Path(WORK) / "rdd2022_noindia"
    if not (PRE / "data.yaml").exists():
        subprocess.run([sys.executable, f"{REPO}/data_tools/rdd2022_to_yolo.py", "--root", RDD2022_ROOT, "--out", str(PRE),
                        "--countries", "Japan", "Czech", "United_States", "China_MotorBike", "Norway",
                        "--val-frac", "0.05"], check=True)
    run(name, arch=arch, data=str(PRE / "data.yaml"), epochs=40, test_split="val")
    return fetch_weights(name)

if PHASE == "P6":
    pre_best = pretrain("lint")
    for s in (0, 1, 2):
        run(f"lint__tal_pre__s{s}__{IMGSZ}", weights=pre_best, seed=s)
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

md("""### PC: combine the changes that helped, then train the final model and its fair baseline
1. **Select on validation only.** Each candidate from P3/P4/P5b/P6/P7 is "LiNT + TAL + one change" (seed 0). A
   change is kept if its best validation mAP50 beats LiNT + TAL (seed 0) by more than `PC_MARGIN` or the seed-to-seed
   std of LiNT + TAL (from P1), whichever is larger; of the assigners only the best is kept. Test scores are never
   used, so the final test numbers stay unbiased. The decision is saved to `runs_lint/pc_selection.json`.
2. **Final model**: LiNT with the selected changes, seeds 0-2, on the reviewed labels if `DECISIONS` is set.
3. **Fair baseline**: YOLO11n + TAL with the *same recipe* (same labels, resolution, teacher, class weights and
   pretraining), seeds 0-2, so the gain attributed to LiNT is not a gain from the recipe.
4. Paired bootstrap of each final seed against the same-recipe baseline and against LiNT + TAL (same seed).

Selected changes are trained together for the first time here; if they interact badly, the final model can score
below its parts. Check the seed-0 result first, and use `PC_OVERRIDE` to drop a component if needed.""")
code(r"""
if PHASE == "PC":
    if PC_OVERRIDE is not None:
        chosen, tag = dict(PC_OVERRIDE), PC_TAG
        print("components chosen by hand:", chosen)
    else:
        teacher = TEACHER or fetch_weights(f"teacher_yolo11m__tal__s0__{IMGSZ}")
        pre_lint = fetch_weights("pretrain_lint__tal__rdd2022_noindia")
        cmd = [sys.executable, f"{REPO}/scripts/select_components.py", "--results", str(PROJECT / "results.jsonl"),
               "--project", str(PROJECT), "--imgsz", str(IMGSZ), "--margin", str(PC_MARGIN)]
        cmd += ["--teacher", teacher] if teacher else []
        cmd += ["--pretrain", pre_lint] if pre_lint else []
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode:
            raise SystemExit(p.stderr)
        sel = json.loads(p.stdout)
        (PROJECT / "pc_selection.json").write_text(json.dumps(sel, indent=1))
        ref = sel["reference"]
        print(f"reference {ref['run']}: val mAP50 {ref['val_mAP50']:.4f}; seeds {ref['seed_values']}; "
              f"margin used {sel['margin_used']:.4f}\n")
        for t in sel["table"]:
            v = "not run" if t["val_mAP50"] is None else f"{t['val_mAP50']:.4f}"
            g = "" if t["gain_vs_ref"] is None else f"{t['gain_vs_ref']:+.4f}"
            print(f"{t['group']:<14}{t['run']:<34}{v:<9}{g:<9}{'KEEP' if t['passes'] else ''}")
        chosen, tag = sel["chosen"], sel["tag"]
    labels = DATA_REVIEWED or DATA_CLEAN
    rev = "_rev" if DATA_REVIEWED else ""
    sz = int(chosen.get("imgsz", IMGSZ))
    final = lambda s: f"final__{tag}{rev}__s{s}__{sz}"
    print("\nfinal model:", chosen, "| labels:", labels)

    # same recipe for YOLO11n: everything except LiNT's own parts (architecture and assigner)
    recipe = {k: v for k, v in chosen.items() if k in ("imgsz", "batch", "distill_model", "dis", "cls_pw")}
    btags = [t for t in tag.split("_") if t not in ("nctal", "nttanc", "nctal05")] if PC_OVERRIDE is None else [tag]
    if "weights" in chosen:          # pretraining was selected: the baseline is pretrained the same way
        recipe["weights"] = pretrain("yolo11")
    plain = not rev and all(k in ("imgsz",) and v == IMGSZ for k, v in recipe.items())
    base = lambda s: f"yolo11__tal__s{s}__{IMGSZ}" if plain else f"base_yolo11__{'_'.join(btags) or 'tal'}{rev}__s{s}__{sz}"
    print("same-recipe baseline:", recipe or "default", "->", base(0))

    for s in PC_SEEDS:               # seed by seed, so a stopped session still leaves complete pairs
        run(final(s), **{**chosen, "seed": s, "data": labels})
        run(base(s), **{**recipe, "arch": "yolo11", "assign": "tal", "seed": s, "data": labels})

    for s in PC_SEEDS:
        f = PROJECT / final(s) / "lint_eval_test.json"
        for ref_run, label in ((base(s), "vs_same_recipe_yolo11n"), (f"lint__tal__s{s}__{IMGSZ}", "vs_lint_tal")):
            b = PROJECT / ref_run / "lint_eval_test.json"
            if f.exists() and b.exists():
                print(f"\n### {final(s)} {label}")
                subprocess.run([sys.executable, "-m", "lint_yolo.evaluate", "compare", "--a", str(b), "--b", str(f),
                                "--n-boot", "1000", "--out", str(f.parent / f"{label}.json")], check=True)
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
!cd {WORK} && zip -qr phase2_results.zip runs_lint/results.* runs_lint/tables.md runs_lint/pc_selection.json runs_lint/*/vs_*.json runs_lint/*/lint_eval_test.json 2>/dev/null; ls -la {WORK}/phase2_results.zip
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = Path(__file__).with_name("LiNT_YOLO_phase2.ipynb")
out.write_text(json.dumps(nb, indent=1))
print("wrote", out)

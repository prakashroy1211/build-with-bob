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
# LiNT-YOLO, Phase 2: raising precision and accuracy (labels v2)

**Labels v2 — every earlier result must be re-run.** Class 3 ("D40_pothole") of the Hugging Face dataset holds no
potholes: it is the official D44 white-line blur, D01/D11 construction joints, D43 crosswalk blur and D50 manholes
(1,372 boxes), and all 3,187 official potholes are missing. This notebook replaces every label with the official RDD
annotations (standard 4-class mapping, `data_tools/fixed_labels/india_labels_v2_official.zip`) and applies the
reviewed decisions (`data_tools/audit_results/label_decisions_v2.csv`, train/val only; the test labels stay
official). Phase A0 results (`docs/RESULTS_PHASE_A0.md`, folder `runs_lint`) were on the old labels and are not
merged. Details: `docs/LABEL_FIX_V2.md`.

Run order (GPU T4 x2, Internet on). Each phase skips runs that already finished (`results.jsonl`).

| PHASE | Runs | Why | ~GPU-h |
|---|---|---|---|
| `P1` main | YOLO11n+TAL and LiNT+TAL, seeds 0, 1, 2 (needs two sessions) | the paper's main claim, 3 seeds | 15 |
| `P5a` teacher | YOLO11m+TAL (seed 0) | teacher for distillation | 5 |
| `P5b` distill | LiNT+TAL distilled from YOLO11m, seeds 0-2; YOLO11n+TAL distilled (seed 0) | precision at zero inference cost | 10 |
| `P3` assigners | NT-TAL on YOLO11n and LiNT; LiNT + NC-TAL, ntta_nc, NC-TAL (power 0.5) | assigner table | 13 |
| `P4` resolution | LiNT+TAL and YOLO11n+TAL trained at 800 px | small damage; only training-time resolution can help | 8 |
| `P6` pretrain | RDD2022 without India (40 ep) -> fine-tune on India, seeds 0-2, for each arch in `P6_ARCHS` (default YOLO11n) | more D10 and small damage examples | 12 per arch |
| `P2` arch ablation | dlrb_plain / dlrb_acnet / dlrb / sdi / lint_plus (all +TAL) | which block matters (paper table) | 12 |
| `P7` class weights | LiNT+TAL with cls_pw 0.5 | rare D10 | 2.5 |
| `PL` label review | YOLO11n+TAL and LiNT+TAL (seed 0) on the official labels **without** the review | does the review help? | 5 |
| `P8` RF-DETR | RF-DETR-S at 704 px | transformer baseline / possible teacher | 5 |
| `PC` combine | final model = LiNT + every change that helped **on validation**, seeds 0-2, plus YOLO11n trained with the same recipe, seeds 0-2 | the paper's final model and its fair baseline | 15-20 |

All evaluation uses **NMS IoU 0.5** for every model. Headline numbers use the official test labels; `PC` also
reports a supplementary "relabelled test" (the same review applied to test).

**Resuming across Kaggle versions.** Kaggle stops a session after 12 h, so run one phase per version. Attach the
previous versions' outputs and list them in `PREV_OUT`: their `runs_v2` run folders and `results.jsonl` rows are
merged and finished runs are skipped. With `HF_TOKEN` set, checkpoints are also uploaded to `HF_CKPT_REPO` under
`runs_v2/<run>/` every 20 minutes and at the end of each run (`LINT_HF_EVERY_MIN`).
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
HF_CKPT_REPO = "aiswarya9302/lint-yolo-checkpoints"   # checkpoints are backed up here every 20 min + at the end (needs HF_TOKEN)
RDD2022_ROOT = "/kaggle/input/rdd2022/RDD2022"        # P6: attached RDD2022 copy with Japan/, Czech/ ...; if missing,
                                                     #     the official RDD2020 archive (Japan + Czech) is downloaded
P6_ARCHS   = ["yolo11"]      # P6: architectures to pretrain + fine-tune, e.g. ["yolo11", "lint"]
P6_COUNTRIES = ["Japan", "Czech", "United_States", "China_MotorBike"]   # P6: add "Norway" if disk and time allow
LOCAL_REPO = None            # path of an attached Kaggle dataset holding this repository (instead of git clone)
TEACHER    = None            # set to a trained teacher best.pt for P5b, or leave None to use P5a's output
DECISIONS  = "data_tools/audit_results/label_decisions_v2.csv"   # reviewed label decisions (train/val); None = official labels only
PREV_OUT   = []              # earlier v2 outputs to merge, e.g. ["/kaggle/input/lint-yolo-p1", "/kaggle/input/lint-yolo-p1b"]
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
    os.environ["LINT_HF_REPO_ID"] = HF_CKPT_REPO   # LiNTTrainer backs up last/best every 20 min + at the end
""")

code(r"""
REPO = Path(WORK) / "build-with-bob"
if not REPO.exists() and LOCAL_REPO:
    shutil.copytree(LOCAL_REPO, REPO)
if not REPO.exists():
    url = REPO_URL.replace("https://", f"https://{os.environ['GITHUB_TOKEN']}@") if os.environ.get("GITHUB_TOKEN") else REPO_URL
    subprocess.run(["git", "clone", "-b", REPO_BRANCH, "--depth", "1", url, str(REPO)], check=True)
sys.path.insert(0, str(REPO))
os.environ["PYTHONPATH"] = str(REPO) + os.pathsep + os.environ.get("PYTHONPATH", "")
!cd {REPO} && python -m pytest -q tests -p no:cacheprovider
""")

code(r"""
DATA = Path(WORK) / "data"; AUG = DATA / "augmented"
if not (AUG / "train").exists():   # images (and the split) come from the dataset; its labels are replaced below
    from huggingface_hub import snapshot_download
    snapshot_download(HF_DATASET, repo_type="dataset", local_dir=str(AUG), token=os.environ.get("HF_TOKEN"), max_workers=8)
LABELS_ZIP = REPO / "data_tools/fixed_labels/india_labels_v2_official.zip"
DEC = None if not DECISIONS else (Path(DECISIONS) if Path(DECISIONS).is_absolute() else REPO / DECISIONS)

def build_data(tag, decisions, splits="train,val"):
    # official labels (+ reviewed decisions on `splits`), then the automatic fixes (doubled annotations merged)
    raw, clean = DATA / f"rdd_{tag}", DATA / f"clean_{tag}"
    if not (clean / "data.yaml").exists():
        cmd = [sys.executable, f"{REPO}/data_tools/rebuild_from_official.py", "apply", "--root", str(AUG),
               "--labels-zip", str(LABELS_ZIP), "--out", str(raw), "--decision-splits", splits]
        cmd += ["--decisions", str(decisions)] if decisions else []
        subprocess.run(cmd, check=True)
        subprocess.run([sys.executable, f"{REPO}/data_tools/rdd_audit.py", "clean", "--root", str(raw), "--out", str(clean)],
                       check=True)
        shutil.copy(raw / "changes_vs_official.csv", clean / "changes_vs_official.csv")   # log of the reviewed changes
        shutil.rmtree(raw)   # the clean copy holds its own images and labels
    return str(clean / "data.yaml")

DATA_CLEAN = build_data("v2" if DEC else "v2_official", DEC)   # every phase trains and tests on this
PROJECT = Path(WORK) / ("runs_v2" if DEC else "runs_v2_official"); PROJECT.mkdir(exist_ok=True)
print("labels:", DATA_CLEAN, "| runs:", PROJECT)

def read_rows():
    p = PROJECT / "results.jsonl"
    return [json.loads(l) for l in open(p) if l.strip()] if p.exists() else []
def done_runs():
    return {r["run"] for r in read_rows()}

# merge earlier v2 versions: copy their run folders and keep their rows (runs on the old labels are never merged)
prev = [PREV_OUT] if isinstance(PREV_OUT, (str, Path)) else list(PREV_OUT or [])
seen = done_runs()
for d in prev:
    src = Path(d) / PROJECT.name
    if not src.exists():
        print(f"[skip] {d}: no {PROJECT.name}/ folder (runs on the old labels are not comparable)"); continue
    for rd in sorted(x for x in src.iterdir() if x.is_dir()):
        if not (PROJECT / rd.name).exists():
            shutil.copytree(rd, PROJECT / rd.name)
    j = src / "results.jsonl"
    for l in (open(j) if j.exists() else []):
        if not l.strip(): continue
        r = json.loads(l)
        if r["run"] in seen: continue
        if not (str(r.get("data", "")).startswith("clean_v2") or r["run"].startswith("pretrain_")): continue
        seen.add(r["run"])
        with open(PROJECT / "results.jsonl", "a") as fh: fh.write(json.dumps(r) + "\n")

def fetch_weights(name):
    # best.pt of a finished run: local (or merged from PREV_OUT) first, then the Hugging Face checkpoint repo
    p = PROJECT / name / "weights" / "best.pt"
    if p.exists(): return str(p)
    if HF_CKPT_REPO and os.environ.get("HF_TOKEN"):
        from huggingface_hub import hf_hub_download
        try:
            return hf_hub_download(HF_CKPT_REPO, f"{PROJECT.name}/{name}/weights/best.pt", repo_type="model",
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
if PHASE == "P1":   # main comparison, 3 seeds (seed by seed, so a stopped session leaves complete pairs)
    for s in (0, 1, 2):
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

if PHASE == "P3":   # assigners: NT-TAL (the paper's first version) and its noise-calibrated variants
    run(f"yolo11__ntta__s0__{IMGSZ}", arch="yolo11", assign="ntta")
    run(f"lint__ntta__s0__{IMGSZ}", assign="ntta")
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

if PHASE == "PL":   # effect of the label review: same models on the official labels without the decisions
    assert DEC, "PL compares against the reviewed labels: keep DECISIONS set"
    off = build_data("v2_official", None)   # same images and official test labels; train/val without the review
    run(f"yolo11__tal_officiallabels__s0__{IMGSZ}", arch="yolo11", data=off)
    run(f"lint__tal_officiallabels__s0__{IMGSZ}", arch="lint", data=off)
""")

md("""### P6: multi-country pretraining, then fine-tuning on India
Pretraining data, in order of preference:
1. an attached RDD2022 copy at `RDD2022_ROOT` (official Pascal VOC folders), countries `P6_COUNTRIES`;
2. otherwise the official **RDD2020** archive (Arya et al., *Data in Brief* 36, 107133, 2021), Japan + Czech
   (13,335 labelled images, same four classes), downloaded from its Hugging Face copy `ShixuanAn/RDD2020`
   (the official S3 links in github.com/sekilab/RoadDamageDetector return "Access Denied").

India is excluded from pretraining, so no India validation/test image is seen before fine-tuning.""")
code(r"""
def fetch_rdd2020():
    # official RDD2020 train.zip -> train/Japan.zip, train/Czech.zip -> <Country>/{images,annotations/xmls}
    import zipfile
    dst = Path(WORK) / "rdd2020_src"
    if not all(any(dst.glob(f"**/{c}/annotations/xmls")) for c in ("Japan", "Czech")):
        from huggingface_hub import hf_hub_download
        z = hf_hub_download("ShixuanAn/RDD2020", "train.zip", repo_type="dataset", token=os.environ.get("HF_TOKEN"))
        dst.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(z) as outer:
            for c in ("Japan", "Czech"):
                inner = dst / f"{c}.zip"
                with outer.open(f"train/{c}.zip") as src, open(inner, "wb") as out:
                    shutil.copyfileobj(src, out, 1 << 24)
                with zipfile.ZipFile(inner) as iz:
                    iz.extractall(dst, members=[n for n in iz.namelist() if not n.startswith("__MACOSX")])
                inner.unlink()
    return dst

def pretrain_source():
    if Path(RDD2022_ROOT).exists():
        return Path(RDD2022_ROOT), list(P6_COUNTRIES), "rdd2022_noindia"
    print(f"{RDD2022_ROOT} not found: using the official RDD2020 archive (Japan + Czech) for pretraining")
    return fetch_rdd2020(), ["Japan", "Czech"], "rdd2020_jpcz"

def pretrain(arch):
    # 40 epochs on the other countries (never India); returns the checkpoint to fine-tune from
    root, countries, tag = pretrain_source()
    name = f"pretrain_{arch}__tal__{tag}"
    if name not in done_runs():   # a half-finished pretraining (e.g. its periodic backup) is never fine-tuned from
        PRE = Path(WORK) / tag
        if not (PRE / "data.yaml").exists():
            subprocess.run([sys.executable, f"{REPO}/data_tools/rdd2022_to_yolo.py", "--root", str(root), "--out", str(PRE),
                            "--countries", *countries, "--val-frac", "0.05"], check=True)
        run(name, arch=arch, data=str(PRE / "data.yaml"), epochs=40, test_split="val")
    return fetch_weights(name)

if PHASE == "P6":
    for arch in P6_ARCHS:
        pre_best = pretrain(arch)
        for s in (0, 1, 2):
            run(f"{arch}__tal_pre__s{s}__{IMGSZ}", arch=arch, weights=pre_best, seed=s)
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
   used, so the final test numbers stay unbiased. The decision is saved to `runs_v2/pc_selection.json`.
2. **Final model**: LiNT with the selected changes, seeds 0-2 (same labels as every other phase).
3. **Fair baseline**: YOLO11n + TAL with the *same recipe* (same labels, resolution, teacher, class weights and
   pretraining), seeds 0-2, so the gain attributed to LiNT is not a gain from the recipe.
4. Paired bootstrap of each final seed against the same-recipe baseline and against LiNT + TAL (same seed).
5. Supplementary: final models and baselines are also evaluated on a test split with the same review applied
   (`lint_eval_test_relabelled.json`).

Selected changes are trained together for the first time here; if they interact badly, the final model can score
below its parts. Check the seed-0 result first, and use `PC_OVERRIDE` to drop a component if needed.""")
code(r"""
if PHASE == "PC":
    if PC_OVERRIDE is not None:
        chosen, tag = dict(PC_OVERRIDE), PC_TAG
        print("components chosen by hand:", chosen)
    else:
        teacher = TEACHER or fetch_weights(f"teacher_yolo11m__tal__s0__{IMGSZ}")
        pre_lint = fetch_weights("pretrain_lint__tal__rdd2022_noindia") or fetch_weights("pretrain_lint__tal__rdd2020_jpcz")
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
    labels = DATA_CLEAN
    sz = int(chosen.get("imgsz", IMGSZ))
    final = lambda s: f"final__{tag}__s{s}__{sz}"
    print("\nfinal model:", chosen, "| labels:", labels)

    # same recipe for YOLO11n: everything except LiNT's own parts (architecture and assigner)
    recipe = {k: v for k, v in chosen.items() if k in ("imgsz", "batch", "distill_model", "dis", "cls_pw")}
    btags = [t for t in tag.split("_") if t not in ("ntta", "nctal", "nttanc", "nctal05")] if PC_OVERRIDE is None else [tag]
    if "weights" in chosen:          # pretraining was selected: the baseline is pretrained the same way
        recipe["weights"] = pretrain("yolo11")
    plain = all(k in ("imgsz",) and v == IMGSZ for k, v in recipe.items())
    base = lambda s: f"yolo11__tal__s{s}__{IMGSZ}" if plain else f"base_yolo11__{'_'.join(btags) or 'tal'}__s{s}__{sz}"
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

    if DEC:   # supplementary: the same review applied to the test split
        testrev = build_data("v2_testrev", DEC, "train,val,test")
        for r in [final(s) for s in PC_SEEDS] + [base(s) for s in PC_SEEDS] + [f"lint__tal__s{s}__{IMGSZ}" for s in PC_SEEDS]:
            w, out = PROJECT / r / "weights" / "best.pt", PROJECT / r / "lint_eval_test_relabelled.json"
            if w.exists() and not out.exists():
                rs = int(r.split("__")[-1])
                subprocess.run([sys.executable, "-m", "lint_yolo.evaluate", "run", "--weights", str(w), "--data", testrev,
                                "--split", "test", "--imgsz", str(rs), "--device", DEVICE.split(",")[0],
                                "--nms-iou", str(NMS_IOU), "--out", str(out)], check=True)
            if out.exists():
                m = json.loads(out.read_text())
                print(f"{r:<40} relabelled test: {json.dumps(m.get('ap_relative', {}).get('all', {}))}")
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
!cd {WORK} && zip -qr phase2_results.zip {PROJECT.name}/results.* {PROJECT.name}/tables.md {PROJECT.name}/pc_selection.json {PROJECT.name}/*/vs_*.json {PROJECT.name}/*/lint_eval_test*.json 2>/dev/null; ls -la {WORK}/phase2_results.zip
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = Path(__file__).with_name("LiNT_YOLO_phase2.ipynb")
out.write_text(json.dumps(nb, indent=1))
print("wrote", out)

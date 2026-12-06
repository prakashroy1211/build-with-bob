#!/usr/bin/env python3
"""Generate kaggle/LiNT_YOLO_phase2.ipynb (run: python kaggle/make_notebook_phase2.py)."""
import json
from pathlib import Path

cells = []
NB_VERSION = int(Path(__file__).with_name("notebook_version.txt").read_text())   # bump when the notebook needs newer repo code


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    s = s.replace("__NB_VERSION__", str(NB_VERSION))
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

**Status.** `P1`: LiNT (DLRB + SDI) did not beat YOLO11n (test mAP50 0.327 vs 0.347, same NMS), so every new
experiment is built on YOLO11 and LiNT stays only as an ablation (`P2`). `P6`: pretraining on the other RDD2022
countries, then the default fine-tune, gave test mAP50 0.333 ± 0.003 over three seeds, no gain. The fine-tune's
learning rate (MuSGD 0.01 with warm-up) overwrote most of the pretraining: India val mAP50 fell to 0.16 after the first
epoch and passed 0.30 only at epoch 31. `P6b` repeats it with a gentle fine-tune.

**How to run.** Set `PHASE` to a list (GPU T4 x2, Internet on, `HF_TOKEN` secret). The listed phases run in the order
of the table below and finished runs are skipped, so after a 12-hour stop you run the same list again. Screening runs use seed 0; `PC` trains the
winners with three seeds.

| PHASE | Runs (seed 0 unless noted) | Why | ~GPU-h, 2 x T4 |
|---|---|---|---|
| `P6b` gentle fine-tune | zero-shot India test of the P6 model; fine-tune it with SGD lr 0.002, no warm-up, cosine, 100 epochs | does pretraining help when it is not overwritten? | 1.5 |
| `B` baseline | YOLO11n + TAL, seeds 0-2, with this notebook's Ultralytics version | the reference for every comparison | 5.5 |
| `P9` model size | YOLO11s (9.4 M parameters, 21.5 GFLOPs) | capacity; still real-time | 3 |
| `P4` resolution | YOLO11n trained and tested at 800 and 960 px | thin and small cracks | 5.5 |
| `P5a` teacher | YOLO11m | teacher for `P5b`; upper bound | 5 |
| `P5b` distillation | YOLO11n distilled from YOLO11m | accuracy at zero inference cost | 2.5 |
| `P3` assigners | YOLO11n with NT-TAL, NC-TAL, NT-TAL + NC | small damage found but with low confidence | 6 |
| `P7` class weights | YOLO11n with cls_pw 0.5 | rare D10 | 2 |
| `PC` combine | the changes that beat `B` on validation, trained together, seeds 0-2 (`PC_SIZE` n or s) | the final model | 6-9 |
| done / optional | `P1` YOLO11n vs LiNT, `P6` pretrain + default fine-tune, `P2` LiNT ablation, `PL` label review, `P8` RF-DETR | | |

All evaluation uses **NMS IoU 0.5** for every model. Headline numbers use the official test labels; `PC` also
reports a supplementary "relabelled test" (the same review applied to test).

**Resuming across Kaggle sessions.** Kaggle stops a session after 12 h. With the `HF_TOKEN` secret set, every
finished run's `results.jsonl` row and evaluation files are saved to `HF_CKPT_REPO` (`runs_v2/`), and checkpoints are
saved there every 20 minutes and at the end of each run. A new session downloads these at the start and skips the
finished runs, so after a stop you simply run the notebook again: finished runs are skipped and the run that was cut
off continues from its last checkpoint (at most about 20 minutes of training are lost). The notebook stops at once if
the `HF_TOKEN` secret is missing or read-only, because without it nothing can be resumed. Outputs of
older versions can be attached and listed in `PREV_OUT`; they are merged and then saved to the Hub too. Do not attach
the P1 output: two of its YOLO11n runs used another Ultralytics version, and phase `B` retrains them.

**Found automatically under `/kaggle/input`:** the attached copy of this repository (`LOCAL_REPO`) and, for `P6`, an
attached RDD2022 copy (`RDD2022_ROOT`). Kaggle unpacks the labels zip of the repository into a folder; that folder is
read directly.
""")

code(r"""
# ---------------- CONFIG ----------------
PHASE      = ["P6b", "B", "P9", "P4", "P5a", "P5b", "P3", "P7"]   # phases to run, in order (table above); then ["PC"]
EPOCHS     = 150
IMGSZ      = 640
BATCH      = 32
DEVICE     = "0,1"           # "0" on a single T4
WORKERS    = 4
NMS_IOU    = 0.5
REPO_URL   = "https://github.com/prakashroy1211/build-with-bob.git"
REPO_BRANCH= "claude/upbeat-hypatia-67vcos"
HF_DATASET = "aiswarya9302/RDD_2022India_balanced_augmented"
HF_CKPT_REPO = "aiswarya9302/lint-yolo-checkpoints"   # checkpoints + finished results are kept here (needs HF_TOKEN)
LOCAL_REPO = None            # attached Kaggle copy of this repository; None = found under /kaggle/input automatically
RDD2022_ROOT = None          # P6 pretraining data; None = found under /kaggle/input automatically, either the official
                             #   Pascal VOC folders (<Country>/train/annotations/xmls) or a YOLO re-split (RDD_SPLIT/train/...).
                             #   Nothing attached -> the official RDD2020 archive (Japan + Czech) is downloaded.
P6_ARCHS   = ["yolo11"]      # P6: architectures to pretrain + fine-tune, e.g. ["yolo11", "lint"]
P6_COUNTRIES = ["Japan", "Czech", "Norway", "United_States", "China_MotorBike"]   # never India; China_Drone is top-down
FT_EXTRA   = {"optimizer": "SGD", "lr0": 0.002, "lrf": 0.1, "warmup_epochs": 0, "cos_lr": True}   # P6b gentle fine-tune
TEACHER    = None            # set to a trained teacher best.pt for P5b, or leave None to use P5a's output
DECISIONS  = "data_tools/audit_results/label_decisions_v2.csv"   # reviewed label decisions (train/val); None = official labels only
RESUME     = True            # continue a run that a stopped session cut off, from its last checkpoint on the Hub
PREV_OUT   = []              # optional: attached outputs of older versions, e.g. ["/kaggle/input/lint-yolo-p1"]
PC_MARGIN  = 0.005           # PC: a change must add at least this much validation mAP50 (raised to the seed std)
PC_SIZE    = "n"             # PC: final model size, "n" (YOLO11n) or "s" (YOLO11s); the changes are chosen from YOLO11n runs
PC_OVERRIDE= None            # PC: set a dict to choose by hand, e.g. {"arch": "yolo11", "assign": "nctal", "imgsz": 960, "batch": 16}
PC_TAG     = "custom"        # PC: run-name tag used with PC_OVERRIDE
PC_SEEDS   = (0, 1, 2)
WORK       = "/kaggle/working"
""")

code(r"""
!pip -q install ultralytics==8.4.223 pycocotools onnxruntime huggingface_hub
import os, sys, json, subprocess, shutil, time
from pathlib import Path
try:
    from kaggle_secrets import UserSecretsClient
    _s = UserSecretsClient()
    for k in ("HF_TOKEN", "GITHUB_TOKEN"):
        try: os.environ[k] = _s.get_secret(k)
        except Exception: pass
except Exception:
    pass
if HF_CKPT_REPO:   # results and checkpoints must reach the Hub, or a stopped session cannot be resumed
    if not os.environ.get("HF_TOKEN"):
        raise RuntimeError("No HF_TOKEN secret. In the editor: Add-ons -> Secrets -> add HF_TOKEN (a Hugging Face token "
                           "with WRITE access) and tick it for THIS notebook, then run again. Without it nothing is saved "
                           "and a stopped session cannot be resumed. (Set HF_CKPT_REPO = None to train without saving.)")
    from huggingface_hub import HfApi
    try:
        _who = HfApi(token=os.environ["HF_TOKEN"]).whoami()
    except Exception as e:
        raise RuntimeError(f"HF_TOKEN does not work ({type(e).__name__}): check the token and that Internet is on") from e
    if ((_who.get("auth") or {}).get("accessToken") or {}).get("role") == "read":
        raise RuntimeError("HF_TOKEN is a read-only token: create one with WRITE access on huggingface.co (Settings -> "
                           "Access Tokens) and update the Kaggle secret")
    os.environ["LINT_HF_REPO_ID"] = HF_CKPT_REPO   # LiNTTrainer backs up last/best every 20 min + at the end
    print(f"Hugging Face: signed in as {_who.get('name')}; results and checkpoints are saved to {HF_CKPT_REPO}")
else:
    print("WARNING: HF_CKPT_REPO is None: checkpoints and results stay in this session only")

import torch
_n_gpu = torch.cuda.device_count()
if _n_gpu == 0:
    raise RuntimeError("No GPU. In the editor: Settings -> Accelerator -> GPU T4 x2, then run again.")
if _n_gpu == 1 and "," in str(DEVICE):
    print(f"one GPU found: DEVICE {DEVICE} -> 0"); DEVICE = "0"
print(f"GPUs: {_n_gpu} x {torch.cuda.get_device_name(0)} | DEVICE = {DEVICE}")

PHASES = [PHASE] if isinstance(PHASE, str) else list(PHASE)
def want(p):
    return p in PHASES

def subdirs(d):
    try: return sorted(Path(e.path) for e in os.scandir(d) if e.is_dir())
    except OSError: return []

def find_dirs(test, root="/kaggle/input", max_depth=5, first=False):
    # folders under `root` (breadth-first, at most max_depth levels down) for which test(folder) is true
    level, hits = ([Path(root)] if Path(root).is_dir() else []), []
    for depth in range(max_depth + 1):
        for d in level:
            if test(d):
                hits.append(d)
                if first: return hits
        if depth < max_depth: level = [c for d in level for c in subdirs(d) if c not in hits]
    return hits

def find_dir(test, root="/kaggle/input", max_depth=5):
    hits = find_dirs(test, root, max_depth, first=True)
    return hits[0] if hits else None

def repo_version(d):
    v = Path(d) / "kaggle" / "notebook_version.txt"
    return int(v.read_text()) if v.exists() else 0
""")

code(r"""
NEEDS = __NB_VERSION__   # repository version this notebook needs (kaggle/notebook_version.txt)
REPO = Path(WORK) / "build-with-bob"
if not REPO.exists():
    copies = [Path(LOCAL_REPO)] if LOCAL_REPO else find_dirs(lambda d: (d / "lint_yolo" / "model.py").exists())
    src = max(copies, key=repo_version, default=None)   # the newest copy if several versions are attached
    if src and src.exists():
        print(f"repository: copied from {src} (version {repo_version(src)})")
        shutil.copytree(src, REPO)
if not REPO.exists():
    url = REPO_URL.replace("https://", f"https://{os.environ['GITHUB_TOKEN']}@") if os.environ.get("GITHUB_TOKEN") else REPO_URL
    print("no copy of the repository under /kaggle/input: cloning it from GitHub")
    if subprocess.run(["git", "clone", "-b", REPO_BRANCH, "--depth", "1", url, str(REPO)]).returncode != 0:
        raise RuntimeError("Could not get the repository. Attach your Kaggle dataset that holds it (Add Input -> Your "
                           "Datasets), or add a GITHUB_TOKEN secret, then run again.")
assert repo_version(REPO) >= NEEDS, (
    f"the repository copy is version {repo_version(REPO)}, this notebook needs {NEEDS}: upload the latest branch "
    "as a new version of your Kaggle dataset (or delete /kaggle/working/build-with-bob if an old copy is left there)")
sys.path.insert(0, str(REPO))
os.environ["PYTHONPATH"] = str(REPO) + os.pathsep + os.environ.get("PYTHONPATH", "")
!cd {REPO} && python -m pytest -q tests -p no:cacheprovider
""")

code(r"""
DATA = Path(WORK) / "data"; AUG = DATA / "augmented"
if not (AUG / "train").exists():   # images (and the split) come from the dataset; its labels are replaced below
    from huggingface_hub import snapshot_download
    snapshot_download(HF_DATASET, repo_type="dataset", local_dir=str(AUG), token=os.environ.get("HF_TOKEN"), max_workers=8)
LABELS_ZIP = REPO / "data_tools/fixed_labels/india_labels_v2_official.zip"   # or the folder Kaggle unpacks it into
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

def merge_rows(path):
    # add the finished-run rows of another results.jsonl (v2-label and pretraining runs only; old labels never)
    if not Path(path).exists(): return
    seen = done_runs()
    with open(PROJECT / "results.jsonl", "a") as fh:
        for l in open(path):
            if not l.strip(): continue
            r = json.loads(l)
            if r["run"] in seen: continue
            if not (str(r.get("data", "")).startswith("clean_v2") or r["run"].startswith("pretrain_")): continue
            seen.add(r["run"]); fh.write(json.dumps(r) + "\n")

def hub_on():
    return bool(HF_CKPT_REPO and os.environ.get("HF_TOKEN"))

def hub_pull(evals=True):
    # rows and evaluation files of runs finished in earlier sessions, from HF_CKPT_REPO
    if not hub_on(): return
    from huggingface_hub import snapshot_download
    pats = [f"{PROJECT.name}/results.jsonl"] + ([f"{PROJECT.name}/*/lint_eval_*.json"] if evals else [])
    try:
        d = Path(snapshot_download(HF_CKPT_REPO, repo_type="model", token=os.environ["HF_TOKEN"], allow_patterns=pats,
                                   local_dir=str(Path(WORK) / "hub_sync"))) / PROJECT.name
    except Exception as e:
        print(f"no results on {HF_CKPT_REPO} yet ({type(e).__name__})"); return
    merge_rows(d / "results.jsonl")
    for f in d.glob("*/lint_eval_*.json"):
        t = PROJECT / f.parent.name / f.name
        if not t.exists():
            t.parent.mkdir(exist_ok=True); shutil.copy(f, t)

def hub_push(name):
    # after a finished run: results.jsonl and evaluation files not yet on the Hub, in one commit
    if not hub_on(): return
    from huggingface_hub import CommitOperationAdd, HfApi
    hub_pull(evals=False)   # keep rows that another session added meanwhile
    api = HfApi(token=os.environ["HF_TOKEN"])
    try:
        api.create_repo(HF_CKPT_REPO, repo_type="model", private=True, exist_ok=True)
        have = set(api.list_repo_files(HF_CKPT_REPO, repo_type="model"))
    except Exception:
        have = set()
    ops = [CommitOperationAdd(path_in_repo=f"{PROJECT.name}/results.jsonl", path_or_fileobj=str(PROJECT / "results.jsonl"))]
    for f in sorted(PROJECT.glob("*/lint_eval_*.json")):
        rp = f"{PROJECT.name}/{f.parent.name}/{f.name}"
        if f.parent.name == name or rp not in have:
            ops.append(CommitOperationAdd(path_in_repo=rp, path_or_fileobj=str(f)))
    for attempt in range(3):
        try:
            api.create_commit(repo_id=HF_CKPT_REPO, repo_type="model", operations=ops, commit_message=f"{name}: results")
            print(f"results of {name} saved to {HF_CKPT_REPO}"); return
        except Exception as e:
            print(f"results upload failed ({type(e).__name__}: {e})"); time.sleep(30 * (attempt + 1))
    print("results of", name, "are only in this session's output")

# older versions attached in PREV_OUT: copy their run folders and rows; then the results kept on the Hub
for d in ([PREV_OUT] if isinstance(PREV_OUT, (str, Path)) else list(PREV_OUT or [])):
    src = Path(d) / PROJECT.name
    if not src.exists():
        print(f"[skip] {d}: no {PROJECT.name}/ folder (runs on the old labels are not comparable)"); continue
    for rd in subdirs(src):
        if not (PROJECT / rd.name).exists():
            shutil.copytree(rd, PROJECT / rd.name)
    merge_rows(src / "results.jsonl")
hub_pull()
print("finished runs:", sorted(done_runs()) or "none")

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

def fetch_partial(name):
    # last.pt + best.pt of a run that a stopped session cut off: this session's folder first, then the Hub
    w = PROJECT / name / "weights"
    if (w / "last.pt").exists() and (w / "best.pt").exists(): return str(w / "last.pt")
    if not hub_on(): return None
    from huggingface_hub import hf_hub_download
    try:
        for f in ("last.pt", "best.pt"):   # PROJECT is WORK/<PROJECT.name>, so they land in the run's own folder
            hf_hub_download(HF_CKPT_REPO, f"{PROJECT.name}/{name}/weights/{f}", repo_type="model",
                            token=os.environ["HF_TOKEN"], local_dir=WORK)
    except Exception:
        return None   # never started (or nothing was saved): train from the start
    return str(w / "last.pt")

def run(name, **kw):
    if name in done_runs():
        print("skip (done):", name); return
    args = dict(data=DATA_CLEAN, arch="yolo11", assign="tal", seed=0, epochs=EPOCHS, imgsz=IMGSZ, batch=BATCH,
                device=DEVICE, workers=WORKERS, project=str(PROJECT), nms_iou=NMS_IOU, name=name, weights="yolo11n.pt")
    args.update(kw)
    if RESUME and not kw.get("skip_train"):
        last = fetch_partial(name)
        if last:
            print(f"{name}: a stopped session left this run unfinished; continuing from {last}")
            args["resume_from"] = last
    cmd = [sys.executable, f"{REPO}/scripts/run_experiment.py"]
    for k, v in args.items():
        if v is None or v is False: continue
        if v is True: cmd.append(f"--{k.replace('_', '-')}"); continue                 # flags such as skip_train
        cmd += [f"--{k.replace('_', '-')}", json.dumps(v) if isinstance(v, dict) else str(v)]
    print(" ".join(cmd)); subprocess.run(cmd, check=True)
    hub_push(name)
""")

md("## Phases")
md("""### P6 / P6b: multi-country pretraining, then fine-tuning on India
`P6` (done): pretraining, then the default fine-tune (150 epochs, MuSGD 0.01 with warm-up), seeds 0-2. `P6b`: the same
pretrained model (1) tested on India without any India training (zero-shot; shows the cross-country gap) and (2)
fine-tuned gently (`FT_EXTRA`: SGD, lr 0.002 decaying to 0.0002 on a cosine, no warm-up, 100 epochs), so the
pretraining is not overwritten in the first epochs.

Pretraining data (never India), found automatically, in this order:
1. an attached RDD2022 copy in the official Pascal VOC folders (`<Country>/train/annotations/xmls`);
2. an attached YOLO-format re-split of RDD2022 (a folder such as `RDD_SPLIT/{train,val,test}/{images,labels}`, file
   names `<Country>_<id>`), converted by `data_tools/rddsplit_to_pretrain.py`: all three splits of `P6_COUNTRIES`, ids
   0/1/2/4 -> D00/D10/D20/D40, id 3 (other marks) dropped; the script stops if the ids do not follow that mapping;
3. nothing attached: the official **RDD2020** archive (Arya et al., *Data in Brief* 36, 107133, 2021), Japan + Czech,
   downloaded from its Hugging Face copy `ShixuanAn/RDD2020` (the S3 links of github.com/sekilab/RoadDamageDetector
   return "Access Denied").

Cite RDD2022 (Arya et al., *Geoscience Data Journal* 11(4), 2024) for 1-2 and RDD2020 for 3. Only a pretraining run
that finished is fine-tuned from; the pretraining images are deleted afterwards to free disk.""")
code(r"""
PRE_TAGS = {"voc": "rdd2022_noindia", "split": "rdd2022split_noindia", "rdd2020": "rdd2020_jpcz"}

def is_voc(d):
    return any((d / c / "train/annotations/xmls").is_dir() or any((s / c / "train/annotations/xmls").is_dir() for s in subdirs(d))
               for c in P6_COUNTRIES)

def is_split(d):
    lab = d / "train" / "labels"
    return lab.is_dir() and any(next(lab.glob(f"{c}_*.txt"), None) for c in P6_COUNTRIES)

def find_pretrain_data():
    # (kind, folder): kind is "voc", "split" or "rdd2020" (downloaded, folder None)
    if RDD2022_ROOT:
        r = Path(RDD2022_ROOT)
        assert r.exists(), f"RDD2022_ROOT {r} does not exist"
        if is_voc(r): return "voc", r
        d = find_dir(is_split, root=r, max_depth=3)
        assert d, f"{r}: neither <Country>/train/annotations/xmls nor <split>/labels/<Country>_*.txt found"
        return "split", d
    d = find_dir(is_voc)
    if d: return "voc", d
    d = find_dir(is_split)
    if d: return "split", d
    return "rdd2020", None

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

def finished_pretrain(prefix):
    # best.pt of a pretraining run that finished (any data source); a half-finished one is never used
    for tag in PRE_TAGS.values():
        n = f"pretrain_{prefix}__tal__{tag}"
        if n in done_runs():
            w = fetch_weights(n)
            assert w, f"{n} finished, but its best.pt is neither in this session nor on {HF_CKPT_REPO}"
            print("pretrained weights:", n, "->", w); return w
    return None

def pretrain(prefix):
    # 40 epochs on the other countries (never India); returns the checkpoint to fine-tune from.
    # prefix: "yolo11" (YOLO11n), "yolo11s", ... or "lint"
    w = finished_pretrain(prefix)
    if w: return w
    arch = "lint" if prefix == "lint" else "yolo11"
    weights = "yolo11n.pt" if prefix in ("yolo11", "lint") else f"{prefix}.pt"
    kind, root = find_pretrain_data()
    tag = PRE_TAGS[kind]; name = f"pretrain_{prefix}__tal__{tag}"; PRE = Path(WORK) / tag
    print(f"pretraining data: {kind}, {root or 'official RDD2020 archive (download)'} -> {PRE}")
    if not (PRE / "data.yaml").exists():
        if kind == "split":
            cmd = [sys.executable, f"{REPO}/data_tools/rddsplit_to_pretrain.py", "--root", str(root), "--countries", *P6_COUNTRIES]
        elif kind == "voc":
            cmd = [sys.executable, f"{REPO}/data_tools/rdd2022_to_yolo.py", "--root", str(root), "--countries", *P6_COUNTRIES]
        else:
            cmd = [sys.executable, f"{REPO}/data_tools/rdd2022_to_yolo.py", "--root", str(fetch_rdd2020()), "--countries", "Japan", "Czech"]
        subprocess.run(cmd + ["--out", str(PRE), "--val-frac", "0.05"], check=True)
    run(name, arch=arch, weights=weights, data=str(PRE / "data.yaml"), epochs=40, test_split="val")
    for d in (PRE, Path(WORK) / "rdd2020_src"):   # free disk: the pretraining images are not needed any more
        shutil.rmtree(d, ignore_errors=True)
    return finished_pretrain(prefix)

if want("P6"):   # done: pretraining + default fine-tune, 3 seeds
    for prefix in P6_ARCHS:
        pre_best = pretrain(prefix)
        for s in (0, 1, 2):
            run(f"{prefix}__tal_pre__s{s}__{IMGSZ}", arch="lint" if prefix == "lint" else "yolo11", weights=pre_best, seed=s)

if want("P6b"):  # zero-shot India test of the pretrained model, then a gentle fine-tune
    pre_best = pretrain("yolo11")
    zs = f"yolo11__zeroshot_pre__s0__{IMGSZ}"
    if zs not in done_runs():
        (PROJECT / zs / "weights").mkdir(parents=True, exist_ok=True)
        shutil.copy(pre_best, PROJECT / zs / "weights" / "best.pt")
    run(zs, skip_train=True)
    run(f"yolo11__tal_preft__s0__{IMGSZ}", weights=pre_best, epochs=100, extra=FT_EXTRA)
""")

md("### B, P9, P4, P5a, P5b, P3, P7 (and the finished or optional P1, P2, PL)")
code(r"""
if want("B"):    # YOLO11n + TAL, three seeds: the reference for every comparison
    for s in (0, 1, 2):
        run(f"yolo11__tal__s{s}__{IMGSZ}", seed=s)

if want("P9"):   # model size: YOLO11s, still real-time
    run(f"yolo11s__tal__s0__{IMGSZ}", weights="yolo11s.pt")

if want("P4"):   # training and test resolution (the images are 720 x 720)
    run("yolo11__tal__s0__800", imgsz=800, batch=16)
    run("yolo11__tal__s0__960", imgsz=960, batch=16)

if want("P5a"):  # teacher (bigger model, same data, same protocol)
    run(f"teacher_yolo11m__tal__s0__{IMGSZ}", weights="yolo11m.pt", batch=16)

if want("P5b"):  # distillation into YOLO11n (the teacher is not deployed)
    t = TEACHER or fetch_weights(f"teacher_yolo11m__tal__s0__{IMGSZ}")
    assert t, "no teacher: run P5a first, or set TEACHER"
    run(f"yolo11__tal_kd__s0__{IMGSZ}", distill_model=t, dis=6.0)

if want("P3"):   # assigners: NT-TAL and its noise-calibrated variants, on YOLO11n
    run(f"yolo11__ntta__s0__{IMGSZ}", assign="ntta")
    run(f"yolo11__nctal__s0__{IMGSZ}", assign="nctal")
    run(f"yolo11__ntta_nc__s0__{IMGSZ}", assign="ntta_nc")

if want("P7"):   # class weights for the rare D10
    run(f"yolo11__tal_pw0.5__s0__{IMGSZ}", cls_pw=0.5)

if want("P1"):   # done: YOLO11n vs LiNT, 3 seeds
    for s in (0, 1, 2):
        run(f"yolo11__tal__s{s}__{IMGSZ}", seed=s)
        run(f"lint__tal__s{s}__{IMGSZ}", arch="lint", seed=s)

if want("P2"):   # optional: LiNT components, all with TAL
    for arch in ("dlrb_plain", "dlrb_acnet", "dlrb", "sdi", "lint_plus"):
        run(f"{arch}__tal__s0__{IMGSZ}", arch=arch)

if want("PL"):   # effect of the label review: YOLO11n on the official labels without the decisions
    assert DEC, "PL compares against the reviewed labels: keep DECISIONS set"
    off = build_data("v2_official", None)   # same images and official test labels; train/val without the review
    run(f"yolo11__tal_officiallabels__s0__{IMGSZ}", data=off)
""")

md("""### P8: RF-DETR baseline (transformer, ~32 M parameters)
Uses the same cleaned split and the same evaluator. The first run is a 1-epoch smoke test.""")
code(r"""
if want("P8"):
    subprocess.run([sys.executable, "-m", "pip", "-q", "install", "rfdetr[train,loggers]"], check=True)
    out = Path(WORK) / "runs_rfdetr"
    rf = [sys.executable, f"{REPO}/scripts/rfdetr_baseline.py"]
    common = ["--data", DATA_CLEAN, "--variant", "small", "--resolution", "704", "--batch", "8", "--grad-accum", "2"]
    subprocess.run(rf + ["train", *common, "--epochs", "1", "--out", str(out / "smoke")], check=True)   # smoke test
    subprocess.run(rf + ["train", *common, "--epochs", "60", "--out", str(out / "small_704")], check=True)
    subprocess.run(rf + ["eval", "--checkpoint", str(out / "small_704" / "checkpoint_best_total.pth"), "--data", DATA_CLEAN,
                         "--resolution", "704", "--out", str(out / "small_704" / "eval_test.json")], check=True)
""")

md("""### PC: combine the changes that helped, then train the final model
1. **Select on validation only** (`scripts/select_components.py`). Each candidate from P3/P4/P5b/P6/P6b/P7 is
   "YOLO11n + TAL + one change". A change is kept if its mean best validation mAP50 beats the baseline `B` (mean of
   seeds 0-2) by more than `PC_MARGIN` or the baseline's seed-to-seed std, whichever is larger; per group (assigner,
   resolution, pretraining) only the best is kept. Test scores are never used, so the final test numbers stay
   unbiased. The decision is saved to `runs_v2/pc_selection.json`.
2. **Final model**: YOLO11 of size `PC_SIZE` with the selected changes, seeds 0-2.
3. **Baseline**: the same size with plain TAL, seeds 0-2 (`B` for YOLO11n; trained here for YOLO11s).
4. Paired bootstrap of each final seed against the baseline of the same seed, and a supplementary "relabelled test"
   (the label review applied to test as well, `lint_eval_test_relabelled.json`).

Selected changes are trained together for the first time here; if they interact badly, the final model can score
below its parts. Check the seed-0 result first, and use `PC_OVERRIDE` to drop a component if needed.""")
code(r"""
if want("PC"):
    bname = "yolo11" if PC_SIZE == "n" else f"yolo11{PC_SIZE}"
    bweights = f"yolo11{PC_SIZE}.pt"
    if PC_OVERRIDE is not None:
        chosen, tag = dict(PC_OVERRIDE), PC_TAG
        print("components chosen by hand:", chosen)
    else:
        teacher = TEACHER or fetch_weights(f"teacher_yolo11m__tal__s0__{IMGSZ}")
        pre = finished_pretrain("yolo11")
        cmd = [sys.executable, f"{REPO}/scripts/select_components.py", "--results", str(PROJECT / "results.jsonl"),
               "--project", str(PROJECT), "--imgsz", str(IMGSZ), "--margin", str(PC_MARGIN), "--base", "yolo11",
               "--ft-extra", json.dumps(FT_EXTRA)]
        cmd += ["--teacher", teacher] if teacher else []
        cmd += ["--pretrain", pre] if pre else []
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode:
            raise SystemExit(p.stderr)
        sel = json.loads(p.stdout)
        (PROJECT / "pc_selection.json").write_text(json.dumps(sel, indent=1))
        ref = sel["reference"]
        print(f"reference {ref['run']}: val mAP50 {ref['val_mAP50']:.4f} (seeds {ref['seed_values']}); "
              f"margin used {sel['margin_used']:.4f}\n")
        for t in sel["table"]:
            v = "not run" if t["val_mAP50"] is None else f"{t['val_mAP50']:.4f} ({t['seeds']} seed)"
            g = "" if t["gain_vs_ref"] is None else f"{t['gain_vs_ref']:+.4f}"
            print(f"{t['group']:<14}{t['run']:<34}{v:<18}{g:<9}{'KEEP' if t['passes'] else ''}")
        chosen, tag = sel["chosen"], sel["tag"]
    if "weights" in chosen and PC_SIZE != "n":   # pretraining selected: pretrain the chosen size the same way
        chosen["weights"] = pretrain(bname)
    chosen.setdefault("weights", bweights)
    sz = int(chosen.get("imgsz", IMGSZ))
    base = lambda s: f"{bname}__tal__s{s}__{IMGSZ}"
    final = lambda s: f"final_{bname}__{tag}__s{s}__{sz}"
    print("\nfinal model:", chosen, "| baseline:", base(0))
    if tag == "tal":
        print("no change beat the baseline on validation: the final model is the baseline")

    for s in PC_SEEDS:               # seed by seed, so a stopped session still leaves complete pairs
        run(base(s), weights=bweights, seed=s)
        if tag != "tal":
            run(final(s), **{**chosen, "seed": s})

    for s in PC_SEEDS:
        f, b = PROJECT / final(s) / "lint_eval_test.json", PROJECT / base(s) / "lint_eval_test.json"
        if f.exists() and b.exists():
            print(f"\n### {final(s)} vs {base(s)}")
            subprocess.run([sys.executable, "-m", "lint_yolo.evaluate", "compare", "--a", str(b), "--b", str(f),
                            "--n-boot", "1000", "--out", str(f.parent / "vs_baseline.json")], check=True)

    if DEC:   # supplementary: the same review applied to the test split
        testrev = build_data("v2_testrev", DEC, "train,val,test")
        for r in [final(s) for s in PC_SEEDS] + [base(s) for s in PC_SEEDS]:
            w, out = PROJECT / r / "weights" / "best.pt", PROJECT / r / "lint_eval_test_relabelled.json"
            if not w.exists() and r in done_runs():
                w = Path(fetch_weights(r) or w)
            if w.exists() and not out.exists():
                rs = int(r.split("__")[-1])
                subprocess.run([sys.executable, "-m", "lint_yolo.evaluate", "run", "--weights", str(w), "--data", testrev,
                                "--split", "test", "--imgsz", str(rs), "--device", DEVICE.split(",")[0],
                                "--nms-iou", str(NMS_IOU), "--out", str(out)], check=True)
            if out.exists():
                m = json.loads(out.read_text())
                print(f"{r:<44} relabelled test: {json.dumps(m.get('ap_relative', {}).get('all', {}))}")
""")

md("## Tables and significance")
code(r"""
!python {REPO}/scripts/aggregate.py {PROJECT}/results.jsonl --out {PROJECT}/tables.md
# paired bootstrap (test AP50, 1000 draws) of every run against the plain YOLO11 run of the same size and seed
import glob, re
for f in sorted(glob.glob(str(PROJECT / "*" / "lint_eval_test.json"))):
    name = Path(f).parent.name
    m = re.search(r"__s(\d+)__", name)
    size = "yolo11s" if re.match(r"(final_)?yolo11s__", name) else "yolo11"
    base = PROJECT / f"{size}__tal__s{m.group(1) if m else 0}__{IMGSZ}" / "lint_eval_test.json"
    if base.exists() and name != base.parent.name and not (Path(f).parent / "vs_baseline.json").exists():
        print("\n###", name, "vs", base.parent.name)
        subprocess.run([sys.executable, "-m", "lint_yolo.evaluate", "compare", "--a", str(base), "--b", f,
                        "--n-boot", "1000", "--out", str(Path(f).parent / "vs_baseline.json")], check=True)
""")
code(r"""
!cd {WORK} && zip -qr phase2_results.zip {PROJECT.name}/results.* {PROJECT.name}/tables.md {PROJECT.name}/pc_selection.json {PROJECT.name}/*/vs_*.json {PROJECT.name}/*/lint_eval_test*.json 2>/dev/null; ls -la {WORK}/phase2_results.zip
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = Path(__file__).with_name("LiNT_YOLO_phase2.ipynb")
out.write_text(json.dumps(nb, indent=1))
print("wrote", out)

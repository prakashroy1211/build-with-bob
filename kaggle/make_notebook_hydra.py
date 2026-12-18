#!/usr/bin/env python3
"""Generate kaggle/HYDRA_small_damage.ipynb: HYDRA (a HYbrid Detector committee with Reliability Alignment) for small
road damage in Indian street-view images. It trains a transformer detector (RF-DETR) next to the YOLO committee of
the STRATA and CLEAR notebooks, aligns every member's scores on validation, chooses the committee on validation,
retrains the chosen transformer on train + validation and scores the result once on test, on the original and (when
the CLEAR review is done) the corrected labels. Resumable across Kaggle sessions: checkpoints and every intermediate
result go to Hugging Face, and Run All continues where the last session stopped.

Self-contained: the notebook carries scripts/yolo_compare.py, pf_yolo.py, pgz_yolo.py, prism_yolo.py, sparc_yolo.py,
strata_yolo.py, clear_yolo.py and hydra_detr.py. Re-run this script after changing them.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
from nb_shared import HF_DOWNLOAD  # noqa: E402

TOOLS = {name: (REPO / "scripts" / name).read_text()
         for name in ("yolo_compare.py", "pf_yolo.py", "pgz_yolo.py", "prism_yolo.py", "sparc_yolo.py",
                      "strata_yolo.py", "clear_yolo.py", "hydra_detr.py", "hydra_rf_worker.py")}
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})


md(r"""
# HYDRA: a CNN + transformer committee for small road damage

**Project:** small road and infrastructure damage detection in Indian street-view images (RDD2022 India, 2 classes:
crack, pothole). **HYDRA** = HYbrid Detector committee with Reliability Alignment.

## 1. Where we are (CLEAR notebook, seed 0, Kaggle T4, test split, original labels)

| setting | AP50 | AP50 small (< 1 % of the image) | F1 |
|---|---|---|---|
| baseline: YOLO26n, one pass | 0.456 | 0.346 | 0.487 |
| STRATA committee (7 YOLO detectors, train only) | 0.527 | 0.400 | 0.543 |
| **CLEAR final: STRATA committee, 4 members retrained on train + validation** | **0.549** | **0.445** | **0.561** |

The CLEAR gain over STRATA is real (paired bootstrap: +2.2 AP50 [+0.8, +3.5], +4.6 small AP50 [+1.4, +8.2]).

## 2. Why the numbers stay far from 0.9 (and why that is not a model failure)

* In 20 pairs of **nearly identical frames** of the same spot, the labels of the two frames agree with each other
  at box **F1 0.54** (IoU 0.5). The final committee's F1 against the test labels is **0.56**. A detector is scored
  against labels that are about as consistent with themselves as the detector is with them.
* The detectors **find** the damage: 92 % of the labelled boxes have a detection with IoU ≥ 0.5 among the top 100.
  Half of the confident "false positives" are the same damage boxed at another granularity.
* A perfect ranking (an oracle that knows the test labels) would give 0.92 AP50. That is a ceiling, not a target.

So **0.9 on every metric is not reachable on these labels by any detector**; claiming it would not survive review.
What can still move the numbers: (a) better detectors that make *different* mistakes (this notebook), and (b) the
corrected labels from the CLEAR review (Table 2 here, when `review/decisions_<split>.csv` is in the CLEAR repo).

## 3. The method

1. **A transformer detector** (RF-DETR: DINOv2 backbone, deformable DETR decoder). It has no NMS: during training each
   labelled box is matched to exactly one prediction (Hungarian matching), so it learns the labellers' one-box-per-
   object convention directly, unlike a YOLO, which predicts many overlapping boxes and lets NMS choose. Every gain so
   far came from adding *different* detectors; all seven members until now are YOLOs.
2. **Reliability alignment.** A YOLO score of 0.3 and a DETR score of 0.3 do not mean the same thing, and the
   committee averages scores. Each member's scores are mapped, per class, to "probability that this box is a correct
   detection" with Platt scaling fitted on validation (`p = sigmoid(a · logit(score) + b)`). The mapping is
   monotone: each member's own ranking (and AP) is unchanged; only how members weigh against each other changes.
3. **The committee is chosen on validation only:** the STRATA committee; + RF-DETR; raw or aligned scores; uniform
   or learned member weights; then members are dropped one at a time while validation improves.
4. **Final training** as in CLEAR: RF-DETR is retrained on train + validation for the number of epochs validation chose;
   the YOLO members are the ones CLEAR retrained. The test split is used once.

The ideas kept from earlier notebooks: mirror-image test-time view (PGZ), coverage-aware fusion and learned member
weights (PRISM, SPARC), scale-adaptive consensus for small boxes and the student detectors (STRATA), train +
validation retraining, the granularity-tolerant F1 and the corrected labels (CLEAR). The search score is the mean of
validation AP50 and validation small AP50, so small damage counts as much as all damage.

## 4. How to run it

* Kaggle: **Settings > Accelerator > GPU T4 x2** (both GPUs train RF-DETR together; T4 x1 or P100 also work, slower),
  **Internet on**, and your **HF_TOKEN** secret (write access) switched
  on (Add-ons > Secrets). The STRATA and CLEAR notebooks must have run to the end (this notebook reads their results
  from `rdd-india-strata-yolo` and `rdd-india-clear-yolo`; it never changes them).
* **Save & Run All.** Each step saves its result to your private repo `rdd-india-hydra-yolo`. RF-DETR's checkpoint goes
  there every `SYNC_MINUTES` minutes and just before the session limit; the notebook stops itself cleanly before
  Kaggle's 12 hours. **When a session ends (or the connection drops, or you press Stop), run all again**, in the same or
  a new session: finished steps are read back, and a half-trained RF-DETR continues from its last finished epoch.
* **Two GPUs.** With "GPU T4 x2", RF-DETR trains on both GPUs at once (data-parallel: each GPU takes half of every
  batch, and the gradients are averaged). Each step still sees 16 images (4 per GPU × 2 GPUs × 2 accumulation steps,
  instead of 4 × 4 on one GPU), so the recipe, the learning rate and the number of steps per epoch do not change;
  each epoch takes roughly 55–60 % of the one-GPU time. A run may move between one and two GPUs from session to
  session; it continues from its last finished epoch either way.
* Time (estimates; the notebook prints the measured minutes per epoch): RF-DETR Small at 640 px, up to 50 epochs with
  early stopping: about 6–10 h on one T4, **about 3.5–6 h on two**; the train + validation run about the same;
  predictions about 10 min per split (one GPU). Plan on **1–2 sessions with T4 x2** (2–3 with one GPU). The rest runs
  on the CPU in minutes.
* Each push of RF-DETR's checkpoint adds about 0.6 GB to the repo's history on Hugging Face. When everything is done
  you may free that space: on huggingface.co open the repo, Settings, "Squash history" (optional; it keeps the files).
""")

code(r"""
# ---------------------------------------------------------------- CONFIG ----------------------------------------------
HF_DATASET  = "aiswarya9302/RDD2022_India_2class_balance"   # the same 2-class data as before
DATA_ZIP    = "RDD2022_India_2class.zip"
STRATA_REPO = "auto"    # the STRATA notebook's repo, read only;  "auto" = <HF user>/rdd-india-strata-yolo
CLEAR_REPO  = "auto"    # the CLEAR notebook's repo, read only;   "auto" = <HF user>/rdd-india-clear-yolo
CKPT_REPO   = "auto"    # this notebook's private repo;           "auto" = <HF user>/rdd-india-hydra-yolo
SEED = 0

# the transformer member. variant: nano / small / medium / base / large (small is the best size for a T4);
# resolution: a multiple of 32; patience: stop when validation mAP50-95 has not improved for this many epochs
RF = {"variant": "small", "resolution": 640, "epochs": 50, "patience": 10, "batch": 4, "grad_accum": 4, "lr": 1e-4,
      "workers": 4}
RF_ZOOM = "auto"        # also predict RF-DETR on the zoom windows: "auto" = only if the STRATA committee uses them
RF_TV = "auto"          # retrain RF-DETR on train + validation: "auto" = only if validation puts it in the committee
TV_LABELS = "original"  # "corrected": RF-DETR's train + validation run uses CLEAR's corrected validation labels, and
                        # the YOLO members CLEAR retrained on them ("tvc"); run CLEAR with TV_LABELS="corrected" first
CALIB = {"iou": 0.5, "min_true": 20}  # reliability alignment: what a correct box is; fewer true boxes = no mapping
SEARCH_TOL = 0.0005     # dropping a member must raise the validation score by more than this

GPUS = "auto"           # GPUs that train RF-DETR together: "auto" = every GPU of the session (T4 x2 = 2); 1 = one GPU
SESSION_HOURS = 11.5
SYNC_MINUTES  = 30      # RF-DETR's checkpoint (about 0.6 GB) goes to Hugging Face at most this often (and always
                        # just before the session limit); each push adds to the repo's history, so not more often
BOOTSTRAP = 1000

# advanced
DEVICE = 0
DATA_DIR = "/tmp/rdd_data"
TV_DIR = "/tmp/hydra_tv"
RF_WEIGHTS = "default"         # "default" = RF-DETR's COCO-pretrained weights
STOP_MARGIN_MIN = 25           # do not start training with less than this many minutes left
EVAL_MARGIN_MIN = 15           # do not start a long step with less than this many minutes left
RFDETR_VERSION = "1.12.1"
""")

code(r"""
import os, sys, json, time, shutil, zipfile, subprocess, gc, hashlib, io
from pathlib import Path

def pip(*pkgs):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)

from importlib import metadata
try:
    if metadata.version("rfdetr") != RFDETR_VERSION:
        raise ImportError
    import rfdetr, pytorch_lightning
except (ImportError, metadata.PackageNotFoundError):
    print(f"installing rfdetr {RFDETR_VERSION} (about 2 minutes)")
    pip(f"rfdetr[train]=={RFDETR_VERSION}")
for mod, pkg in (("pycocotools", "pycocotools"), ("cv2", "opencv-python-headless"), ("yaml", "pyyaml")):
    try:
        __import__(mod)
    except ImportError:
        pip(pkg)

W = Path("/kaggle/working"); W.mkdir(parents=True, exist_ok=True)
TOOLS = W / "tools"; TOOLS.mkdir(exist_ok=True)
""" + "".join(f'(TOOLS / "{name}").write_text({text!r})\n' for name, text in TOOLS.items()) + r"""
sys.path.insert(0, str(TOOLS))
import yolo_compare as yc
import pf_yolo as pf
import pgz_yolo as pgz
import prism_yolo as pr
import sparc_yolo as sp
import strata_yolo as st
import clear_yolo as cl
import hydra_detr as hd
import torch, rfdetr
GPU = torch.cuda.is_available() and DEVICE != "cpu"
N_GPU = (torch.cuda.device_count() if GPUS == "auto" else max(1, min(int(GPUS), torch.cuda.device_count()))) if GPU else 0
print("rfdetr", metadata.version("rfdetr"), "| torch", torch.__version__,
      "| GPU:", f"{N_GPU} x {torch.cuda.get_device_name(0)}" if GPU and torch.cuda.is_available() else "none",
      "| RF-DETR trains on", "both GPUs at once" if N_GPU == 2 else f"{N_GPU} GPUs at once" if N_GPU > 2 else "one GPU")
if not GPU:
    print("NOTE: no GPU. The CPU steps run; RF-DETR's training needs Settings > Accelerator > GPU T4 and is skipped.")

# ---- Hugging Face: a write token is needed to save the checkpoints ----
try:
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
except Exception:
    pass
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")
if not os.environ.get("HF_TOKEN"):
    raise RuntimeError("Add your Hugging Face token as a Kaggle secret named HF_TOKEN (Add-ons > Secrets), with WRITE "
                       "access, switch it on for this notebook and run again. It is needed to save the checkpoints.")
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"])
me = api.whoami()
if ((me.get("auth") or {}).get("accessToken") or {}).get("role") == "read":
    raise RuntimeError("Your HF_TOKEN can only read. Make a token with write access (huggingface.co > Settings > "
                       "Access Tokens), save it as the HF_TOKEN secret and run again.")
auto = lambda v, name: f"{me['name']}/{name}" if v == "auto" else v
STRATA_REPO = auto(STRATA_REPO, "rdd-india-strata-yolo")
CLEAR_REPO = auto(CLEAR_REPO, "rdd-india-clear-yolo")
CKPT_REPO = auto(CKPT_REPO, "rdd-india-hydra-yolo")
api.create_repo(CKPT_REPO, repo_type="model", private=True, exist_ok=True)
print("reads", STRATA_REPO, "and", CLEAR_REPO, "| saves to the private repo", CKPT_REPO)

def session_start():
    try:
        import psutil
        t = psutil.Process(1).create_time()
        if time.time() - 12 * 3600 < t <= time.time():
            return t
    except Exception:
        pass
    return time.time()

START = session_start()
DEADLINE = START + SESSION_HOURS * 3600
print(f"session started {(time.time() - START) / 60:.0f} min ago; work stops by "
      f"{time.strftime('%H:%M', time.localtime(DEADLINE))} (in {(DEADLINE - time.time()) / 3600:.1f} h)")

def time_left_min():
    return (DEADLINE - time.time()) / 60

def need_time(what, minutes=None):
    # stop cleanly (everything is on Hugging Face) when the session is about to end
    m = EVAL_MARGIN_MIN if minutes is None else minutes
    if time_left_min() < m:
        raise yc.SessionLimit(f"less than {m} minutes left in this session; {what} will be done next time")

FINISHED = True
def stopped(ex, what="Everything so far"):
    global FINISHED
    FINISHED = False
    print(f"\nSTOPPED: {ex}\n{what} is saved on Hugging Face ({CKPT_REPO}). "
          "Run the notebook again (Save & Run All) to continue from here.")
""")

md("## 5. Data")
code(HF_DOWNLOAD + r"""

def find_data():
    inp = Path("/kaggle/input")
    if inp.exists():
        for y in sorted(inp.glob("**/data.yaml")):
            if "pothole" in y.read_text() and (y.parent / "val" / "images").is_dir():
                print("using the data attached in", y.parent)
                return y
    dd = Path(DATA_DIR)
    if (dd / "data.yaml").exists():
        return dd / "data.yaml"
    zips = sorted(inp.glob("**/" + DATA_ZIP)) if inp.exists() else []
    z = zips[0] if zips else hf_download(HF_DATASET, DATA_ZIP)
    print("unpacking", z)
    with zipfile.ZipFile(z) as zf:
        zf.extractall(dd)
    if str(z).startswith(str(W)):
        os.remove(z)
    return dd / "data.yaml"

DATA = find_data()
ITEMS = {s: yc.split_items(DATA, s) for s in ("train", "val", "test")}
for s, it in ITEMS.items():
    print(f"{s:5s} {len(it):5d} images, {sum(len(i['boxes']) for i in it):5d} boxes")
""")

md("""## 6. The earlier results: the STRATA committee, CLEAR's retrained members, the corrected labels (CPU)

Read only. From the STRATA repo: the committee validation chose (`selection.json`) and every member's cached boxes on
validation and test. From the CLEAR repo: the test boxes of the members it retrained on train + validation, its final
committee's boxes, and the corrected labels when the review decisions were applied there.""")
code(r"""
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
INK, INK2, BLUE, ORANGE, GREEN, GRID = "#191919", "#666666", "#257de0", "#f47230", "#2f9e6e", "#e6e6e6"
plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
FIG = W / "figures"; FIG.mkdir(exist_ok=True)
SMALL_PX2 = 0.01 * float(np.median([it["W"] * it["H"] for it in ITEMS["test"]]))

RUNS = W / "runs"
HRUN = f"hydra_s{SEED}"              # this notebook's results: runs/hydra_s0/ (and the same folder on the hub)
OUT = RUNS / HRUN
SRUN, CRUN = f"strata_s{SEED}", f"clear_s{SEED}"
RFM = "rfdetr"                        # the transformer's name in the committee
TV_TAG = "tvc" if TV_LABELS == "corrected" else "tv"
TV_WHAT = "corrected validation" if TV_LABELS == "corrected" else "validation"
sync = yc.HubSync(api, CKPT_REPO, W, every_min=SYNC_MINUTES)
SRC = yc.HubSync(api, STRATA_REPO, W / "_strata", every_min=1e9)
CSRC = yc.HubSync(api, CLEAR_REPO, W / "_clear", every_min=1e9)

def src_get(rel, hub=None):
    # a file of the STRATA repo (or of the CLEAR repo: hub=CSRC), downloaded once
    hub = hub or SRC
    p = W / ("_strata" if hub is SRC else "_clear") / rel
    return p if (p.exists() or hub.download(rel, p)) else None

def hub_json(rel, local):
    # a JSON file of this notebook: local copy, else the hub's, else None
    local = Path(local)
    if local.exists() or sync.download(rel, local):
        return json.loads(local.read_text())
    return None

def save_json(obj, rel, message):
    p = OUT / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1, default=float))
    sync.push(OUT, HRUN, [rel], message, block=True)
    return p

def digest(obj):
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:12]

def label_key(items):
    return digest([[it["stem"], [[round(float(v), 1) for v in b] for b in it["boxes"]]] for it in items])

sel = src_get(f"{SRUN}/selection.json")
if sel is None:
    raise RuntimeError(f"The STRATA notebook's results ({SRUN}/selection.json) are not in {STRATA_REPO}. Run the "
                       "STRATA notebook to the end first, or set STRATA_REPO.")
SELECTION = json.loads(sel.read_text())
NAMES = {int(k): v for k, v in SELECTION["names"].items()}
PROPOSED = sp.sparc_cfg(SELECTION["proposed"])
MEMBERS = list(PROPOSED["members"])
ZOOM = PROPOSED["views"] in ("pgz", "all") if RF_ZOOM == "auto" else bool(RF_ZOOM)
print("the STRATA committee (chosen on validation):", sp.describe(PROPOSED))

RAW = {}     # (member, split, which) -> cached boxes; which = "train" (trained on train only) or "tv"
def raw_of(m, split, which="train"):
    k = (m, split, which)
    if k not in RAW:
        if m == RFM:
            p = RUNS / (rf_run(which)) / "eval" / f"raw_{split}.npz"
            if not p.exists():
                raise RuntimeError(f"RF-DETR's {split} boxes ({which}) are not cached yet")
        elif which == "tv":
            p = src_get(f"{m}_{TV_TAG}_s{SEED}/eval/raw_{split}.npz", CSRC)
        else:
            p = src_get(f"{m}_s{SEED}/eval/raw_{split}.npz")
        if p is None:
            raise RuntimeError(f"{m}: its cached {split} boxes ({which}) are not in the STRATA / CLEAR repo")
        r = pgz.load_raw(p)
        if r["stems"] != [it["stem"] for it in ITEMS[split]]:
            raise RuntimeError(f"{m}: the cached {split} boxes list other images than the data")
        RAW[k] = r
    return RAW[k]

def rf_run(which="train"):
    return f"{RFM}_s{SEED}" if which == "train" else f"{RFM}_{TV_TAG}_s{SEED}"

for m in MEMBERS:
    raw_of(m, "val"); raw_of(m, "test")
print("the members' cached boxes on validation and test: ready")

# CLEAR: which members it retrained, and its final committee
cmeta_p = src_get(f"{CRUN}/final/committee_{TV_TAG}/meta.json", CSRC)
CMETA = json.loads(cmeta_p.read_text()) if cmeta_p else None
if CMETA is None:
    raise RuntimeError(f"The CLEAR notebook's final committee ({CRUN}/final/committee_{TV_TAG}) is not in {CLEAR_REPO}. "
                       "Run the CLEAR notebook to the end first" + (" with TV_LABELS = 'corrected'" if TV_TAG == "tvc" else ""))
CLEAR_RETRAINED = [m for m in CMETA["retrained"] if m in MEMBERS]
for m in CLEAR_RETRAINED:
    raw_of(m, "test", "tv")
print(f"CLEAR retrained on train + {TV_WHAT}:", ", ".join(CLEAR_RETRAINED))

# the corrected labels (made by the CLEAR notebook from the review decisions), when they exist
def corrected_items(split):
    z = src_get(f"{CRUN}/labels_corrected/{split}/labels_{split}_corrected.zip", CSRC)
    if z is None:
        return None
    out = []
    with zipfile.ZipFile(z) as zf:
        names = set(zf.namelist())
        for it in ITEMS[split]:
            n = f"{it['stem']}.txt"
            boxes = []
            if n in names:
                for line in zf.read(n).decode().splitlines():
                    v = line.split()
                    if len(v) >= 5:
                        c, x, y, w, h = int(v[0]), *map(float, v[1:5])
                        boxes.append((c, (x - w / 2) * it["W"], (y - h / 2) * it["H"], (x + w / 2) * it["W"],
                                      (y + h / 2) * it["H"]))
            out.append({**it, "boxes": boxes})
    return out

CORR = {}
for split in ("val", "test"):
    c = corrected_items(split)
    if c is not None:
        CORR[split] = c
        print(f"{split}: corrected labels found in {CLEAR_REPO}: {sum(len(i['boxes']) for i in c)} boxes "
              f"(original {sum(len(i['boxes']) for i in ITEMS[split])})")
if not CORR:
    print("no corrected labels yet (the CLEAR review decisions are not applied): results on the original labels only")
if TV_LABELS == "corrected" and "val" not in CORR:
    raise RuntimeError("TV_LABELS = 'corrected' needs the corrected validation labels in the CLEAR repo")

WINDOWS = pgz.grid_windows(0.5)
TRAIN_ROWS = pf.read_yolo_labels(pf.label_dir(DATA, "train"))
PRIOR = pgz.window_prior(TRAIN_ROWS, WINDOWS)
PERSP = pr.PerspectivePrior(TRAIN_ROWS)
""")

md("""## 7. RF-DETR on the training images (GPU)

RF-DETR is fine-tuned from its COCO weights on the training images; validation scores every epoch and the best epoch
(EMA weights, mAP50-95, as RF-DETR keeps) is used. Early stopping after `patience` epochs without a gain. The
checkpoint (`last.ckpt`, with the optimizer) goes to Hugging Face every `SYNC_MINUTES` minutes and just before the
session limit; run the notebook again and it continues from the last finished epoch. Then its boxes on validation
and test are cached (whole image and mirror image, as for the YOLO members).

**With two GPUs** (Kaggle "GPU T4 x2", `GPUS = "auto"`), training runs on both at once. PyTorch Lightning cannot do
that inside a notebook's own process, so the notebook starts the training as a script (`hydra_rf_worker.py`, written
next to the other tools) and shows its output here; the first GPU's process saves and uploads, exactly as with one GPU.
**Stop works as usual:** the notebook ends both training processes and uploads the last finished epoch. If the two-GPU
training ever fails, the notebook says so and saves what it has; run all again, or set `GPUS = 1`.""")
code(r"""
RF_READY = {}

def rf_cfg(epochs, dataset, keep, patience, eval_interval):
    return {"runs": str(RUNS), "dataset": str(dataset), "variant": RF["variant"], "resolution": RF["resolution"],
            "epochs": int(epochs), "batch": RF["batch"], "grad_accum": RF["grad_accum"], "lr": RF["lr"],
            "workers": RF["workers"], "seed": SEED, "patience": patience, "eval_interval": eval_interval,
            "keep": keep, "weights": RF_WEIGHTS, "device": None if GPU else "cpu", "min_minutes": STOP_MARGIN_MIN,
            "gpus": max(1, N_GPU)}

def ensure_info(run, info):
    f = RUNS / run / "run_info.json"
    if f.exists() or sync.download(f"{run}/run_info.json", f):
        old = json.loads(f.read_text())
        diff = [k for k in ("variant", "resolution", "epochs", "labels", "val_labels", "batch", "lr") if old.get(k) != info.get(k)]
        if diff:
            print(f"WARNING {run}: it was started with other settings ({', '.join(diff)}); the run continues with "
                  f"the old ones. To train it again with the current ones, delete the folder {run} in {CKPT_REPO}.")
        return old
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(info, indent=1))
    sync.push(RUNS / run, run, ["run_info.json"], f"{run}: settings", block=True)
    return info

def rf_train(which, epochs, dataset, info):
    run = rf_run(which)
    ensure_info(run, info)
    status = hd.rf_status(run, RUNS / run, sync.files())
    hd.rf_fetch(sync, run, RUNS / run, status)
    if status != "trained" or not (RUNS / run / "weights.pth").exists():
        if not GPU:
            raise yc.SessionLimit(f"{run} needs a GPU (Settings > Accelerator > GPU T4)")
        need_time(f"training {run}", STOP_MARGIN_MIN)
        tv = which != "train"
        cfg = rf_cfg(epochs, dataset, "last" if tv else "best", None if tv else RF["patience"], 10 ** 6 if tv else 1)
        if N_GPU > 1:   # all GPUs at once: Lightning needs a script for that; its output appears here
            hd.rf_train_ddp(run, cfg, sync, deadline=DEADLINE, worker=TOOLS / "hydra_rf_worker.py")
        else:
            hd.rf_train_run(run, cfg, sync, deadline=DEADLINE)
    return json.loads((RUNS / run / "train_done.json").read_text())

def rf_cache(which, splits):
    run = rf_run(which)
    model = None
    for split in splits:
        rel = f"eval/raw_{split}.npz"
        p = RUNS / run / rel
        if not p.exists():
            sync.download(f"{run}/{rel}", p)
        if p.exists():
            try:
                r = pgz.load_raw(p)
                if r["stems"] == [it["stem"] for it in ITEMS[split]] and r["meta"].get("zoom") == ZOOM:
                    continue
            except Exception as ex:
                print(f"{run}: cannot read the cached {split} boxes ({type(ex).__name__}); making them again")
            p.unlink()
        need_time(f"RF-DETR's boxes on {split}")
        if model is None:
            model = hd.rf_model(RF["variant"], RF["resolution"], RUNS / run / "weights.pth",
                                device=None if GPU else "cpu")
        print(f"{run}: predicting the {split} images" + (" (+ zoom windows)" if ZOOM else ""))
        raw = hd.rf_predict_raw(model, ITEMS[split], RF["resolution"], WINDOWS, zoom=ZOOM, batch=8)
        pgz.save_raw(raw, p)
        sync.push(RUNS / run, run, [rel], f"{run}: {split} boxes cached", block=True)
        print(f"  {raw['meta']['seconds'] / len(ITEMS[split]):.3f} s per image (whole + mirror"
              + (" + windows" if ZOOM else "") + ")")
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def curve(run):
    rows = hd.read_metrics(RUNS / run / "metrics.csv")
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.grid(axis="y", color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    e = [r["epoch"] for r in rows]
    ax.plot(e, [r["AP50"] for r in rows], color=BLUE, linewidth=2, label="AP50")
    ax.plot(e, [r["AP50_95"] for r in rows], color=ORANGE, linewidth=2, label="AP50-95")
    b = hd.best_epoch(rows)
    if b:
        ax.axvline(b["epoch"], color=INK2, linewidth=1, linestyle=":")
        ax.annotate(f"best epoch {b['epoch']}", (b["epoch"], b["AP50"]), xytext=(4, 4), textcoords="offset points",
                    color=INK, fontsize=8)
    from matplotlib.ticker import MaxNLocator
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("epoch"); ax.set_ylabel("validation (EMA weights)")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title(f"RF-DETR {RF['variant']} on the training images: validation per epoch", loc="left", color=INK)
    fig.tight_layout(); fig.savefig(FIG / "rfdetr_validation_curve.png", dpi=150, bbox_inches="tight"); plt.show()

try:
    info = {"variant": RF["variant"], "resolution": RF["resolution"], "epochs": RF["epochs"], "batch": RF["batch"],
            "lr": RF["lr"], "labels": "train", "val_labels": "original", "seed": SEED}
    done = rf_train("train", RF["epochs"], DATA.parent, info)
    print(f"RF-DETR (train only): {done['epochs_run']} epochs, best epoch {done['best_epoch']}, validation AP50 "
          f"{done['best_val_AP50'] or 0:.3f} (RF-DETR's own evaluation, EMA weights), {done['train_hours']:.2f} h")
    curve(rf_run("train"))
    rf_cache("train", ("val", "test"))
    RF_READY["train"] = done
except yc.SessionLimit as ex:
    stopped(ex)
sync.wait()
""")

md("""## 8. Reliability alignment: what each member's score means (CPU)

For every member and class, on **validation**: each box is true when it matches a label of its class at IoU ≥ 0.5
(strongest box first, as in COCO), and `p = sigmoid(a · logit(score) + b)` is fitted to that. **Table A** gives the
fit and the calibration error (ECE: the mean gap between score and share of true boxes) before and after; **Chart A**
shows, for RF-DETR and one YOLO member, the share of true boxes against the score, before and after.""")
code(r"""
CAL = {}

def calibration():
    key = digest([CALIB, {m: raw_of(m, "val")["meta"] for m in MEMBERS + [RFM]}, label_key(ITEMS["val"]), "v1"])
    d = hub_json(f"{HRUN}/calibration.json", OUT / "calibration.json")
    if d and d.get("key") == key:
        return d
    need_time("the reliability alignment")
    cal, rows = {}, []
    for m in MEMBERS + [RFM]:
        r = raw_of(m, "val")
        c = hd.fit_calibration(r, ITEMS["val"], iou=CALIB["iou"], min_true=CALIB["min_true"])
        cal[m] = c
        cc, s, t = hd.tp_flags(r, ITEMS["val"], iou=CALIB["iou"])
        s2 = hd.apply_calibration(s, cc, c)
        for k, n in NAMES.items():
            mk = cc == k
            a, b = c["params"].get(str(k), [None, None])
            rows.append({"member": m, "class": n, "boxes": int(mk.sum()), "true": int(t[mk].sum()),
                         "a": a, "b": b, "ECE before": hd.ece(cc[mk], s[mk], t[mk]),
                         "ECE after": hd.ece(cc[mk], s2[mk], t[mk]),
                         "mean score of true boxes": float(s[mk & t].mean()) if (mk & t).any() else None})
    d = {"key": key, "cal": cal, "rows": rows}
    save_json(d, "calibration.json", "HYDRA: reliability alignment fitted on validation")
    return d

def chart_reliability(members):
    fig, ax = plt.subplots(1, len(members), figsize=(5.2 * len(members), 4), sharey=True)
    ax = np.atleast_1d(ax)
    for a, m in zip(ax, members):
        r = raw_of(m, "val")
        cc, s, t = hd.tp_flags(r, ITEMS["val"], iou=CALIB["iou"])
        a.plot([0, 1], [0, 1], color=GRID, linewidth=1.5)
        for sc, col, lab in ((s, ORANGE, "raw score"), (hd.apply_calibration(s, cc, CAL[m]), BLUE, "aligned")):
            rel = [x for x in hd.reliability(np.zeros(len(sc), int), sc, t, bins=10) if x["boxes"] >= 20]
            a.plot([x["mean score"] for x in rel], [x["share true"] for x in rel], color=col, linewidth=2,
                   marker="o", markersize=4, label=lab)
        a.set_title(("RF-DETR" if m == RFM else m), loc="left", color=INK)
        a.set_xlabel("score of the box"); a.grid(color=GRID, linewidth=0.8); a.set_axisbelow(True)
    ax[0].set_ylabel("share of boxes that are true (validation)")
    ax[0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle("Chart A: what a score means, before and after alignment (both classes; bins with 20+ boxes)",
                 x=0.01, ha="left", color=INK)
    fig.tight_layout(); fig.savefig(FIG / "reliability.png", dpi=150, bbox_inches="tight"); plt.show()

if "train" in RF_READY:
    try:
        d = calibration()
        CAL = d["cal"]
        print("Table A: reliability alignment, fitted on validation")
        display(pd.DataFrame(d["rows"]).round(3))
        chart_reliability([RFM, MEMBERS[0]])
    except yc.SessionLimit as ex:
        stopped(ex)
else:
    print("RF-DETR is not trained yet (Section 7); run the notebook again")
""")

md("""## 9. HYDRA: choose the committee on VALIDATION (CPU)

1. the reference: the STRATA committee as chosen before; RF-DETR alone; the STRATA committee with aligned scores;
2. STRATA committee + RF-DETR × (raw / aligned scores) × (uniform / learned member weights);
3. from the best of step 2, drop one YOLO member at a time while the validation score rises by more than `SEARCH_TOL`.

Score = mean of validation AP50 and validation small AP50. Learned member weights are scored out-of-fold. The view
(whole + mirror image) and the small-box fusion IoU stay as STRATA chose them. The test split is not used here.
The search saves itself as it goes.""")
code(r"""
SEL = OUT / "selection.json"
PART = OUT / "selection_partial.json"
DCACHE, CRAW, ROWS = {}, {}, {}
CHOSEN = None

def craw(m, split, which, calibrate):
    # a member's cached boxes, with its scores aligned (always with the mapping fitted on validation, train only)
    if not calibrate:
        return raw_of(m, split, which)
    k = (m, split, which)
    if k not in CRAW:
        CRAW[k] = hd.calibrate_raw(raw_of(m, split, which), CAL[m])
    return CRAW[k]

def which_for(m, final):
    if not final:
        return "train"
    if m == RFM:
        return "tv" if "tv" in RF_READY else "train"
    return "tv" if m in CLEAR_RETRAINED else "train"

def data_for(s, split, final=False):
    mem = s["cfg"]["members"]
    k = (sp.cluster_key(s["cfg"]), s["calibrate"], split, tuple(which_for(m, final) for m in mem))
    if k not in DCACHE:
        while len(DCACHE) >= 12:
            DCACHE.pop(next(iter(DCACHE)))
        DCACHE[k] = sp.build_split([craw(m, split, which_for(m, final), s["calibrate"]) for m in mem], WINDOWS, PRIOR,
                                   PERSP, s["cfg"], ITEMS[split] if split == "val" else None, NAMES, log=None)
    return DCACHE[k]

def search_key():
    return digest([sp.cfg_key(PROPOSED), CALIB, SEARCH_TOL, {m: raw_of(m, "val")["meta"] for m in MEMBERS + [RFM]},
                   label_key(ITEMS["val"]), "v1"])

def score(s):
    k = hd.setting_key(s)
    if k not in ROWS:
        need_time("the HYDRA search on validation")
        out = sp.run_setting(s["cfg"], data_for(s, "val"))
        q = pgz.quick_scores(ITEMS["val"], out["preds_val"], NAMES, SMALL_PX2)
        ROWS[k] = {"setting": hd.describe_setting(s), "members": "+".join(s["cfg"]["members"]),
                   "transformer": RFM in s["cfg"]["members"], "aligned": s["calibrate"],
                   "member weights": "learned" if s["cfg"]["fusion"] == "global" else "uniform",
                   "val AP50": q["AP50"], "val AP50 small": q["AP50_small"], "score": pgz.selection_score(q), "s": s}
        PART.parent.mkdir(parents=True, exist_ok=True)
        PART.write_text(json.dumps({"key": search_key(), "rows": ROWS}, indent=1, default=float))
        sync.maybe_push(OUT, HRUN, ["selection_partial.json"], "HYDRA search: partial")
        print(f"  {ROWS[k]['setting']:110s} val AP50 {q['AP50']:.4f}  small {q['AP50_small']:.4f}")
    return ROWS[k]

def choose():
    key = search_key()
    s = hub_json(f"{HRUN}/selection.json", SEL)
    if s and s.get("key") == key:
        return s
    if PART.exists() or sync.download(f"{HRUN}/selection_partial.json", PART):
        p = json.loads(PART.read_text())
        if p.get("key") == key:
            ROWS.update(p["rows"])
            print(f"continuing the search: {len(ROWS)} settings already scored")
    t0 = time.time()
    best, tried = hd.search(score, PROPOSED, RFM, tol=SEARCH_TOL)
    s = {"key": key, "chosen_on": "validation", "score": "mean of val AP50 and val AP50 small", "chosen": best,
         "describe": hd.describe_setting(best), "names": NAMES, "seconds": round(time.time() - t0),
         "table": [{k: v for k, v in ROWS[hd.setting_key(t)].items() if k != "s"} for t, _ in tried]}
    save_json(s, "selection.json", "HYDRA: committee chosen on validation")
    return s

if FINISHED and CAL:
    try:
        S_ = choose()
        CHOSEN = S_["chosen"]
        CHOSEN["cfg"] = sp.sparc_cfg(CHOSEN["cfg"])
        print("Table S: every setting tried on validation (best first)")
        display(pd.DataFrame(S_["table"]).drop(columns=["setting"]).sort_values("score", ascending=False)
                .round(4).reset_index(drop=True))
        print("\nHYDRA committee (chosen on validation):", S_["describe"])
        if RFM not in CHOSEN["cfg"]["members"]:
            print("NOTE: validation did not put RF-DETR in the committee. That is a result too: report it.")
    except yc.SessionLimit as ex:
        stopped(ex, "The search so far")
    sync.wait()
else:
    print("the earlier steps are not all done yet (see above); run the notebook again")
""")

md("""## 10. RF-DETR on train + validation (GPU)

When validation put RF-DETR in the committee (or `RF_TV = True`), it is trained again from the COCO weights on the
training **and** validation images, for the number of epochs validation chose (Section 7), with nothing chosen on the
seen validation images: the weights after the last epoch are kept. This is how CLEAR retrained the YOLO members.
RF-DETR needs a validation folder, so it gets the first 32 validation images (scored once, at the end; the number means
nothing because those images are training data now). Checkpoints and resume as in Section 7.""")
code(r"""
def want_tv():
    if RF_TV == "auto":
        return CHOSEN is not None and RFM in CHOSEN["cfg"]["members"]
    return bool(RF_TV)

if FINISHED and CHOSEN is not None and want_tv():
    try:
        epochs = int(RF_READY["train"]["best_epoch"] or RF["epochs"])
        tv_dir = hd.rf_trainval_dir(DATA, Path(TV_DIR) / f"rf_{TV_TAG}",
                                    val_items=CORR["val"] if TV_LABELS == "corrected" else None, n_val=32,
                                    key=TV_TAG)
        info = {"variant": RF["variant"], "resolution": RF["resolution"], "epochs": epochs, "batch": RF["batch"],
                "lr": RF["lr"], "labels": "train + validation",
                "val_labels": label_key(CORR["val"]) if TV_LABELS == "corrected" else "original", "seed": SEED}
        print(f"RF-DETR on train + {TV_WHAT}: {epochs} epochs (the best epoch of the train-only run)")
        done = rf_train("tv", epochs, tv_dir, info)
        rf_cache("tv", ("test",))
        RF_READY["tv"] = done
        print(f"RF-DETR on train + {TV_WHAT}: ready ({done['train_hours']:.2f} h)")
    except yc.SessionLimit as ex:
        stopped(ex)
    sync.wait()
elif CHOSEN is not None:
    print("RF-DETR is not in the chosen committee: no train + validation run" if RF_TV == "auto" else
          "RF_TV = False: no train + validation run")
""")

md("""## 11. The committee on the test images (CPU)

* **HYDRA (train only):** the chosen committee with every member as trained on the training images only. Compare it
  with the STRATA committee (also train only): this isolates the method.
* **HYDRA final:** the same committee with the retrained members (RF-DETR on train + validation, the YOLO members CLEAR
  retrained). Compare it with CLEAR's final committee.
* **Check:** the STRATA committee re-made here from CLEAR's retrained members must give CLEAR's final numbers.

The alignment and the learned member weights are fitted on validation (train-only members) and carried over, as the
confidence thresholds are.""")
code(r"""
PREDS = {}    # name -> {"val": preds or None, "test": preds}
REF = None

def committee(s, final):
    tag = "final" if final else "train_only"
    name = f"committee_{tag}" if s is CHOSEN else f"reference_{tag}"
    p = OUT / "final" / name / "preds_test.json.gz"
    key = digest([hd.setting_key(s), final, sorted(RF_READY), TV_TAG,
                  {m: (which_for(m, final), raw_of(m, "test", which_for(m, final))["meta"]) for m in s["cfg"]["members"]},
                  CAL if s["calibrate"] else None, "v1"])
    meta = hub_json(f"{HRUN}/final/{name}/meta.json", p.parent / "meta.json")
    pv = OUT / "final" / name / "preds_val.json.gz"
    if not (meta and meta.get("key") == key and (p.exists() or sync.download(f"{HRUN}/final/{name}/preds_test.json.gz", p))
            and (pv.exists() or sync.download(f"{HRUN}/final/{name}/preds_val.json.gz", pv))):
        need_time(f"the committee on test ({name})")
        out = sp.run_setting(s["cfg"], data_for(s, "val"), data_for(s, "test", final))
        pf.save_preds(out["preds_test"], p)
        pf.save_preds(out["preds_val"], pv)
        meta = {"key": key, "setting": hd.describe_setting(s), "members": {m: which_for(m, final) for m in s["cfg"]["members"]}}
        (p.parent / "meta.json").write_text(json.dumps(meta, indent=1))
        sync.push(OUT, HRUN, [f"final/{name}/{f}" for f in ("preds_test.json.gz", "preds_val.json.gz", "meta.json")],
                  f"HYDRA: {name} on test", block=True)
    return {"val": pf.load_preds(pv), "test": pf.load_preds(p)}

if FINISHED and CHOSEN is not None and (not want_tv() or "tv" in RF_READY):
    try:
        REF = hd.setting(PROPOSED, PROPOSED["members"], False, PROPOSED["fusion"])
        PREDS["hydra_train"] = committee(CHOSEN, False)
        PREDS["hydra_final"] = committee(CHOSEN, True)
        PREDS["check_clear"] = committee(REF, True)
        print("HYDRA's test boxes are ready:", hd.describe_setting(CHOSEN))
    except yc.SessionLimit as ex:
        stopped(ex)
    sync.wait()
else:
    print("the earlier steps are not all done yet (see above); run the notebook again")
""")

md("""## 12. Results on the original labels and on the corrected labels

* **Table 1 (original labels, the main result):** test split. AP50, AP50-95 and AR on all damage and on small damage
  (< 1 % of the image area); P, R, F1 at the F1-best confidence on validation (a retrained setting takes the confidence
  of its train-only counterpart); the granularity-tolerant F1.
* **Table 2 (corrected labels):** the same, when the CLEAR review decisions were applied (confidence chosen on the
  corrected validation labels when they exist).
* **Table 3:** paired bootstrap on the test images (1000 resamples): is a gain real?""")
code(r"""
SHOW = ["setting", "AP50", "AP50 small", "AP50-95", "AP50-95 small", "AR100", "AR100 small", "P", "R", "F1",
        "R small", "tolerant F1", "tolerant R small", "conf"]
ROWDEF = {}   # name -> (label, val preds source name (for the confidence), test preds)

def strata_preds(exp, sname):
    run = f"{exp}_s{SEED}"
    return {s: pf.load_preds(src_get(f"{run}/eval/{sname}/preds_{s}.json.gz")) for s in ("val", "test")}

def build_rows():
    P = {"baseline": strata_preds("base_736", "glance"), "strata": strata_preds("strata", "strata")}
    cp = src_get(f"{CRUN}/final/committee_{TV_TAG}/preds_test.json.gz", CSRC)
    P["clear_final"] = {"val": None, "test": pf.load_preds(cp)}
    one = pgz.infer_cfg({"policy": "none", "flip": False})
    two = pgz.infer_cfg({"policy": "none", "flip": True})
    P["rf_one"] = {s: pgz.infer(raw_of(RFM, s), PRIOR, one)[0] for s in ("val", "test")}
    P["rf_flip"] = {s: pgz.infer(raw_of(RFM, s), PRIOR, two)[0] for s in ("val", "test")}
    if "tv" in RF_READY:
        P["rf_tv_one"] = {"val": None, "test": pgz.infer(raw_of(RFM, "test", "tv"), PRIOR, one)[0]}
    P.update({k: v for k, v in PREDS.items()})
    n = len(CHOSEN["cfg"]["members"])
    L = {"baseline": ("baseline: YOLO26n, one pass", "baseline"),
         "strata": (f"STRATA committee ({len(MEMBERS)} YOLO detectors, train only)", "strata"),
         "clear_final": (f"CLEAR final: STRATA committee, {len(CLEAR_RETRAINED)} retrained on train + {TV_WHAT}", "strata"),
         "check_clear": ("check: CLEAR final re-made here (must match the row above)", "strata"),
         "rf_one": (f"RF-DETR {RF['variant']}, one pass (train only)", "rf_one"),
         "rf_flip": (f"RF-DETR {RF['variant']}, image + mirror (train only)", "rf_flip"),
         "rf_tv_one": (f"RF-DETR {RF['variant']} on train + {TV_WHAT}, one pass", "rf_one"),
         "hydra_train": (f"HYDRA committee ({n} detectors, train only)", "hydra_train"),
         "hydra_final": (f"HYDRA final ({n} detectors, retrained members)", "hydra_train")}
    return P, {k: v for k, v in L.items() if k in P}

def evaluate_all(name, val_items, test_items, P, L):
    key = digest([name, label_key(val_items), label_key(test_items), sorted(L), sorted(RF_READY), TV_TAG,
                  hd.setting_key(CHOSEN), "v1"])
    d = hub_json(f"{HRUN}/results/{name}.json", OUT / "results" / f"{name}.json")
    if d and d.get("key") == key:
        for r in d["rows"]:
            r["setting"] = L.get(r["name"], (r["setting"],))[0]
        return d
    need_time(f"the results on the {name} labels")
    thr = {k: cl.f1_threshold(val_items, P[k]["val"]) for k in L if P[k]["val"] is not None}
    rows = [{"name": k, "setting": lab, **cl.evaluate_on(test_items, P[k]["test"], NAMES, SMALL_PX2, thr[src], name)}
            for k, (lab, src) in L.items()]
    d = {"key": key, "rows": rows}
    save_json(d, f"results/{name}.json", f"HYDRA: results on the {name} labels")
    return d

PAIRS = [("clear_final", "hydra_final", "HYDRA final vs CLEAR final"),
         ("strata", "hydra_train", "HYDRA vs STRATA committee (both train only)"),
         ("baseline", "rf_one", "RF-DETR vs YOLO26n (one pass each, train only)")]

def bootstrap(name, test_items, results_key, P):
    key = digest([results_key, BOOTSTRAP, SEED, "v1"])
    d = hub_json(f"{HRUN}/results/bootstrap_{name}.json", OUT / "results" / f"bootstrap_{name}.json")
    if d and d.get("key") == key:
        return d["rows"]
    need_time(f"the bootstrap on the {name} labels")
    out = []
    for a, b, what in PAIRS:
        if a in P and b in P:
            r = pf.paired_bootstrap(test_items, P[a]["test"], P[b]["test"], NAMES, SMALL_PX2, n=BOOTSTRAP, seed=SEED)
            for tag, v in r.items():
                out.append({"labels": name, "comparison": what, "metric": "AP50" + (" small" if "small" in tag else ""),
                            "A": round(v["A"], 4), "B": round(v["B"], 4), "gain B-A": round(v["diff"], 4),
                            "95% interval": f"[{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]",
                            "real gain?": "yes" if v["ci95"][0] > 0 else ("worse" if v["ci95"][1] < 0 else "not shown")})
    save_json({"key": key, "rows": out}, f"results/bootstrap_{name}.json", f"HYDRA: bootstrap on the {name} labels")
    return out

def chart_results(tabs, L):
    keys = [k for k in ("baseline", "rf_one", "strata", "hydra_train", "clear_final", "hydra_final") if k in L]
    short = {"baseline": "YOLO26n\none pass", "rf_one": "RF-DETR\none pass", "strata": "STRATA\n(train only)",
             "hydra_train": "HYDRA\n(train only)", "clear_final": "CLEAR\nfinal", "hydra_final": "HYDRA\nfinal"}
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for a, col, title in ((ax[0], "AP50", "AP50, all damage"), (ax[1], "AP50 small", "AP50, small damage")):
        a.grid(axis="y", color=GRID, linewidth=0.8); a.set_axisbelow(True)
        names = list(tabs)
        width = 0.8 / len(names)
        for j, (name, color) in enumerate(zip(names, (BLUE, ORANGE))):
            df = tabs[name].set_index("name")
            v = [df.loc[k, col] if k in df.index else np.nan for k in keys]
            x = np.arange(len(keys)) + (j - (len(names) - 1) / 2) * width
            a.bar(x, v, width * 0.92, color=color, label=f"{name} labels")
            for xi, vi in zip(x, v):
                if np.isfinite(vi):
                    a.annotate(f"{vi:.3f}", (xi, vi), xytext=(0, 3), textcoords="offset points", ha="center",
                               color=INK, fontsize=7)
        a.set_xticks(np.arange(len(keys)))
        a.set_xticklabels([short[k] for k in keys], fontsize=8)
        a.set_title(title, loc="left", color=INK)
    ax[0].set_ylabel("test AP50"); ax[0].legend(frameon=False, loc="upper left", fontsize=9)
    fig.suptitle("Test results: single detectors, committees trained on train only, and the final committees",
                 x=0.01, ha="left", color=INK)
    fig.tight_layout(); fig.savefig(FIG / "results_ap50.png", dpi=150, bbox_inches="tight"); plt.show()

TABLES, BOOT = {}, []
if FINISHED and "hydra_final" in PREDS:
    try:
        P, L = build_rows()
        sets = {"original": (ITEMS["val"], ITEMS["test"])}
        if "test" in CORR:
            sets["corrected"] = (CORR.get("val", ITEMS["val"]), CORR["test"])
        for name, (vi, ti) in sets.items():
            d = evaluate_all(name, vi, ti, P, L)
            df = pd.DataFrame(d["rows"])
            TABLES[name] = df
            print(f"\nTable {1 if name == 'original' else 2}: test split, {name} labels "
                  f"({sum(len(i['boxes']) for i in ti)} boxes; small = under 1 % of the image area)")
            display(df[SHOW].round(3).reset_index(drop=True))
            BOOT += bootstrap(name, ti, d["key"], P)
        if BOOT:
            print("\nTable 3: paired bootstrap on the test images")
            display(pd.DataFrame(BOOT))
        chart_results(TABLES, L)
        OUTR = OUT / "results"; OUTR.mkdir(parents=True, exist_ok=True)
        for name, df in TABLES.items():
            df.to_csv(OUTR / f"table_{name}_labels.csv", index=False)
        if BOOT:
            pd.DataFrame(BOOT).to_csv(OUTR / "table_bootstrap.csv", index=False)
        for f in FIG.glob("*"):
            shutil.copy2(f, OUTR / f.name)
        sync.push(OUT, HRUN, ["results/*"], "HYDRA: results tables and charts", block=True)
        o = TABLES["original"].set_index("name")
        if "check_clear" in o.index and "clear_final" in o.index:
            gap = abs(o.loc["check_clear", "AP50"] - o.loc["clear_final", "AP50"])
            print(f"\ncheck: CLEAR final re-made here differs from CLEAR's own by {gap:.4f} AP50 "
                  + ("(OK)" if gap < 0.002 else "(NOT OK: the inputs differ from the CLEAR run; look before reporting)"))
        for name, df in TABLES.items():
            for _, r in df[df.name.isin(["clear_final", "hydra_final"])].iterrows():
                print(f"{name:9s} labels | {r['setting']:62s} AP50 {r['AP50']:.3f}  small {r['AP50 small']:.3f}  "
                      f"F1 {r['F1']:.3f}  tolerant F1 {r['tolerant F1']:.3f}")
    except yc.SessionLimit as ex:
        stopped(ex)
    sync.wait()
done = FINISHED and bool(TABLES)
print("\nALL DONE" + ("" if CORR else " (the corrected-label results come after the CLEAR review; see Section 13)")
      if done else "\nNOT FINISHED YET: run the notebook again to continue")
""")

md(r"""
## 13. Reading the results and writing them up

* **The main result** is Table 1, row `HYDRA final`, against `CLEAR final` (Table 3 says whether the gain is real).
  `HYDRA (train only)` against `STRATA committee` isolates the method from the extra training data.
* **The transformer alone** (`RF-DETR, one pass`) against `YOLO26n, one pass` is the DETR baseline reviewers ask for.
* **The alignment** (Table A, Chart A, and the `aligned` rows of Table S) shows whether scores of different families
  needed it. Report it either way.
* **If HYDRA does not beat CLEAR**, that is also a finding: the committee is at the label-consistency limit (frame
  agreement F1 0.54 vs the committee's F1 0.56). Report it with the CLEAR diagnosis; do not tune on test.
* **The corrected labels (Table 2)** need the CLEAR review: open `review.html` from `review/review_test.zip` (and
  `review_val.zip`) in the CLEAR repo, answer the cards, press Save, upload the CSV back to the repo's `review` folder as
  `decisions_test.csv` (`decisions_val.csv`), run the CLEAR notebook (it applies them), then run this one again.
* **For the paper:** repeat with `SEED = 1` and `2` (all three notebooks) and report mean (std); report RF-DETR's
  training time and the committee's passes per image; cite RF-DETR (Robinson et al., 2025), DETR (Carion et al., ECCV
  2020), Deformable DETR (Zhu et al., ICLR 2021), DINOv2 (Oquab et al., 2023), Platt scaling (Platt, 1999) and
  calibration of detectors (Küppers et al., CVPR Workshops 2020), and ensembles of heterogeneous detectors (e.g.
  weighted boxes fusion, Solovyev et al., 2021). Search once more for "RF-DETR road damage" and "DETR YOLO ensemble
  road damage" before writing "first".
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}, "accelerator": "GPU"},
      "nbformat": 4, "nbformat_minor": 5}
out = HERE / "HYDRA_small_damage.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("wrote", out)

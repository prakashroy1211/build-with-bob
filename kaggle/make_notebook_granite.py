#!/usr/bin/env python3
"""Generate kaggle/GRANITE_small_damage.ipynb: GRANITE (a GRANularity-aware, resolution-graded Transformer + CNN
Ensemble) for small road damage in Indian street-view images. It refines HYDRA's transformer at a higher resolution
with an annealed schedule (both Kaggle GPUs), chooses the committee on validation with size-routed member weights,
learns a nesting-aware suppression of boxes drawn at another granularity, retrains the new member on train +
validation and scores everything once on test, on the original and (after the CLEAR review) the corrected labels.
Resumable across Kaggle sessions: checkpoints and every intermediate result go to Hugging Face, and Run All continues
where the last session stopped.

Self-contained: the notebook carries scripts/yolo_compare.py, pf_yolo.py, pgz_yolo.py, prism_yolo.py, sparc_yolo.py,
strata_yolo.py, clear_yolo.py, hydra_detr.py, hydra_rf_worker.py and granite.py. Re-run this script after changing
them.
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
                      "strata_yolo.py", "clear_yolo.py", "hydra_detr.py", "hydra_rf_worker.py", "granite.py")}
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})


md(r"""
# GRANITE: a granularity-aware, resolution-graded transformer + CNN committee for small road damage

**Project:** small road and infrastructure damage detection in Indian street-view images (RDD2022 India, 2 classes:
crack, pothole). **GRANITE** = GRANularity-aware, resolutIon-graded Transformer + CNN Ensemble.

## 1. Where we are (HYDRA notebook, seed 0, Kaggle T4 x2, test split, original labels)

| setting | AP50 | AP50 small (< 1 % of the image) | AP50-95 | F1 | tolerant F1 |
|---|---|---|---|---|---|
| baseline: YOLO26n, one pass | 0.456 | 0.346 | 0.171 | 0.487 | 0.534 |
| CLEAR final (7 YOLO detectors, 4 retrained on train + validation) | 0.549 | 0.445 | 0.219 | 0.561 | 0.602 |
| RF-DETR Small 640 px, one pass (train only) | 0.502 | 0.361 | 0.208 | 0.529 | 0.572 |
| **HYDRA final (7 YOLO + RF-DETR, retrained members)** | **0.573** | **0.468** | **0.237** | **0.574** | **0.613** |

HYDRA vs CLEAR (paired bootstrap): **+2.4 AP50 [+1.1, +3.7], a real gain**; small AP50 +2.3 [−0.1, +4.3], not
shown. RF-DETR alone vs YOLO26n: +4.6 AP50 (real), but only +1.6 small AP50 (not shown).

## 2. Why the metrics rise slowly, measured on the HYDRA output

1. **The labels cap every metric.** Two nearly identical photos of the same spot, labelled independently, agree at
   box F1 0.54. HYDRA's F1 against the test labels is 0.57: the committee already agrees with the labels about as
   well as the labels agree with themselves. No detector can learn which of two equally good boxes a labeller drew.
2. **The transformer sees small damage coarsely.** RF-DETR has one feature map at stride 16. At 640 px a median small
   box (53 × 38 px in a 720 px photo) covers about **7 tokens**; that is why RF-DETR gained +4.6 AP50 overall but only
   +1.6 on small damage. At 896 px it covers about 14.
3. **The transformer's training stopped improving early.** RF-DETR's default step schedule lowers the learning rate
   only at epoch 100, so in a 50-epoch run it never decays. Validation peaked at epoch 8 (AP50 0.483); by epoch 18
   precision had fallen from 0.61 to 0.57 and early stopping ended the run. It was never fine-tuned at a low rate.
4. **Boxes drawn at another granularity are the biggest error left.** CLEAR's oracle: removing boxes that hold a
   labelled box or lie inside one is worth **+8.5 AP50 and +8.1 small AP50** (an upper bound), more than any other
   error type. NMS and box fusion cannot remove them: a small box inside a large one has a low IoU with it.
5. **Small damage is measured on few boxes.** The test split has about 315 small boxes, so a small-AP50 difference
   needs to be about 3–4 points before the bootstrap can call it real (RF-DETR vs YOLO26n: interval ±6 points).

**0.9 on every metric is not reachable on these labels by any detector**, and a paper that claimed it would not
survive review. What moves the numbers: (a) fixing what is fixable on the detector side (2–4 above: this notebook),
and (b) the corrected labels from the CLEAR review (Table 2, after you answer the review cards; Section 13).

## 3. The method

1. **A resolution-graded transformer pair.** HYDRA's RF-DETR (640 px) stays; a second RF-DETR is **refined from it at
   896 px** (about 2× the tokens on a small crack) with a **cosine-annealed learning rate** (half the default rate, a
   short warm-up, decaying to 5 %). Starting from the 640 px model and finishing at a higher resolution is
   progressive-resolution fine-tuning (FixRes; progressive resizing): it needs about 12 epochs instead of 50. It trains
   on **both T4 GPUs at once**. Zoom-crop training was measured before (PGZ/PRISM) and hurt; this is the whole image,
   at a higher resolution, with nothing cropped.
2. **Size-routed member weights.** The committee learns on validation one weight per member and box-size bin (small /
   medium / large, from the training boxes), so the 896 px transformer can lead on small boxes and the 640 px one on
   large ones (SPARC's routed fusion, now across detector families and resolutions). Uniform and global weights are
   tried too; validation chooses.
3. **Nesting-aware suppression (new).** After fusion, a box that lies inside a stronger, larger box of its class has
   its score multiplied by `beta_in`, and a box that holds a stronger, smaller one by `beta_hold`; both factors (and
   the overlap rule) are learned on validation, so the direction follows the labellers' majority convention. A pilot
   on three single YOLO detectors from earlier runs (fitted on validation, scored on test) gave +0.2 to +0.8 AP50 and
   +0.1 to +0.8 small AP50, and validation always chose to demote a large box that holds a stronger small one.
4. **The protocol as before:** everything chosen on validation (out-of-fold where weights are fitted); the new member
   retrained on train + validation for the epoch count validation chose; the test split used once; paired bootstrap
   for every claim; results on the original and the corrected labels.

Kept from earlier notebooks: mirror-image test-time view (PGZ), coverage-aware fusion and learned member weights
(PRISM, SPARC), scale-adaptive consensus for small boxes and the student detectors (STRATA), train + validation
retraining, the tolerant F1 and the corrected labels (CLEAR), the transformer member (HYDRA).

**Honest expectation:** a few tenths to about 2 points of AP50 and of small AP50 over HYDRA on the original labels.
Each part is reported separately (Table 1 and the bootstrap in Table 3), so the paper can say which part helped.

## 4. How to run it

* Kaggle: **Settings > Accelerator > GPU T4 x2**, **Internet on**, and your **HF_TOKEN** secret (write access)
  switched on (Add-ons > Secrets). The STRATA, CLEAR and HYDRA notebooks must have run to the end (this notebook reads
  `rdd-india-strata-yolo`, `rdd-india-clear-yolo` and `rdd-india-hydra-yolo` and never changes them).
* **Save & Run All.** Each step saves its result to your private repo `rdd-india-granite`. The transformer's
  checkpoint goes there every `SYNC_MINUTES` minutes and just before the session limit; the notebook stops itself
  cleanly before Kaggle's 12 hours. **When a session ends (or the connection drops, or you press Stop), run all
  again**, in the same or a new session: finished steps are read back, and a half-trained run continues from its last
  finished epoch.
* **Two GPUs.** With "GPU T4 x2" the transformer trains on both GPUs at once (each GPU takes part of every batch; the
  gradients are averaged). Each optimizer step still sees 16 images, so the recipe does not depend on the number of
  GPUs, and a run may move between one and two GPUs from session to session.
* **GPU memory.** If 896 px does not fit (an "out of memory" error), the notebook retries by itself with fewer images
  per GPU and more accumulation steps (the same 16 images per step), then with gradient checkpointing, and remembers
  what worked.
* Time (estimates; the notebook prints the measured minutes per epoch): the 896 px run, 12 epochs: about **2–3 h on
  two T4s** (4–6 h on one); the train + validation run about the same; predictions about 15 min. Plan on **one
  session with T4 x2** (two with one GPU). The rest runs on the CPU in under an hour.
* Each push of the checkpoint adds about 0.6 GB to the repo's history on Hugging Face. When everything is done you may
  free that space (optional; the files stay, the old versions go; only when nothing is training):
  `HfApi().super_squash_history(repo_id="<your HF user>/rdd-india-granite")`.
""")

code(r"""
# ---------------------------------------------------------------- CONFIG ----------------------------------------------
HF_DATASET  = "aiswarya9302/RDD2022_India_2class_balance"   # the same 2-class data as before
DATA_ZIP    = "RDD2022_India_2class.zip"
STRATA_REPO = "auto"    # read only;  "auto" = <HF user>/rdd-india-strata-yolo
CLEAR_REPO  = "auto"    # read only;  "auto" = <HF user>/rdd-india-clear-yolo
HYDRA_REPO  = "auto"    # read only;  "auto" = <HF user>/rdd-india-hydra-yolo
CKPT_REPO   = "auto"    # this notebook's private repo; "auto" = <HF user>/rdd-india-granite
SEED = 0

# the high-resolution transformer: refined from HYDRA's RF-DETR (same variant) at a higher resolution.
# resolution: a multiple of 32 (896 = 1.4 x 640; 768 is lighter, 1024 heavier); epochs: the length of the cosine
# schedule; batch x grad_accum = images per optimizer step on one GPU (kept the same on two GPUs)
RFHR = {"resolution": 896, "epochs": 12, "batch": 2, "grad_accum": 8, "lr": 5e-5, "lr_encoder": 7.5e-5,
        "warmup_epochs": 0.5, "min_factor": 0.05, "workers": 4}
RFHR_INIT = "hydra"     # "hydra" = start from HYDRA's RF-DETR (progressive resolution); "coco" = from RF-DETR's COCO
                        # weights (then set RFHR["epochs"] to about 30 and RFHR["lr"] to 1e-4)
RFHR_TV = "auto"        # retrain it on train + validation: "auto" = only if validation puts it in the committee
TV_LABELS = "original"  # must match the HYDRA run: "corrected" if HYDRA and CLEAR used TV_LABELS = "corrected"
FUSIONS = ["uniform", "global", "size"]   # member weights tried: none, one per member, one per member and size bin
NEST_FOLDS = 5          # folds of the out-of-fold check of the nesting-aware suppression
SEARCH_TOL = 0.0005     # dropping a member must raise the validation score by more than this

GPUS = "auto"           # GPUs that train the transformer together: "auto" = every GPU of the session; 1 = one GPU
SESSION_HOURS = 11.5
SYNC_MINUTES  = 30      # the checkpoint (about 0.6 GB) goes to Hugging Face at most this often (and always just
                        # before the session limit); each push adds to the repo's history, so not more often
BOOTSTRAP = 1000

# advanced
DEVICE = 0
DATA_DIR = "/tmp/rdd_data"
TV_DIR = "/tmp/granite_tv"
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
import granite as gr
import torch, rfdetr
GPU = torch.cuda.is_available() and DEVICE != "cpu"
N_GPU = (torch.cuda.device_count() if GPUS == "auto" else max(1, min(int(GPUS), torch.cuda.device_count()))) if GPU else 0
print("rfdetr", metadata.version("rfdetr"), "| torch", torch.__version__,
      "| GPU:", f"{N_GPU} x {torch.cuda.get_device_name(0)}" if GPU and torch.cuda.is_available() else "none",
      "| the transformer trains on", "both GPUs at once" if N_GPU == 2 else f"{N_GPU} GPUs at once" if N_GPU > 2 else "one GPU")
if not GPU:
    print("NOTE: no GPU. The CPU steps run; the transformer's training needs Settings > Accelerator > GPU T4.")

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
HYDRA_REPO = auto(HYDRA_REPO, "rdd-india-hydra-yolo")
CKPT_REPO = auto(CKPT_REPO, "rdd-india-granite")
api.create_repo(CKPT_REPO, repo_type="model", private=True, exist_ok=True)
print("reads", STRATA_REPO, ",", CLEAR_REPO, "and", HYDRA_REPO, "| saves to the private repo", CKPT_REPO)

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

md("""## 6. The earlier results: STRATA's members, CLEAR's retrained members, HYDRA's committee and transformer (CPU)

Read only. STRATA: every YOLO member's cached boxes on validation and test. CLEAR: the members it retrained on
train + validation, and the corrected labels when the review decisions were applied there. HYDRA: the committee its
validation chose (`selection.json`), its RF-DETR (weights, run settings, cached boxes) and its final boxes.""")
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
GRUN = f"granite_s{SEED}"            # this notebook's results: runs/granite_s0/ (and the same folder on the hub)
OUT = RUNS / GRUN
SRUN, CRUN, HRUN = f"strata_s{SEED}", f"clear_s{SEED}", f"hydra_s{SEED}"
RFM = "rfdetr"                        # HYDRA's transformer (640 px)
HRM = "rfhr"                          # the new one (high resolution)
TV_TAG = "tvc" if TV_LABELS == "corrected" else "tv"
TV_WHAT = "corrected validation" if TV_LABELS == "corrected" else "validation"
sync = yc.HubSync(api, CKPT_REPO, W, every_min=SYNC_MINUTES)
SRC = yc.HubSync(api, STRATA_REPO, W / "_strata", every_min=1e9)
CSRC = yc.HubSync(api, CLEAR_REPO, W / "_clear", every_min=1e9)
HSRC = yc.HubSync(api, HYDRA_REPO, W / "_hydra", every_min=1e9)
LOCAL = {id(SRC): "_strata", id(CSRC): "_clear", id(HSRC): "_hydra"}

def src_get(rel, hub=None):
    # a file of the STRATA repo (CLEAR: hub=CSRC, HYDRA: hub=HSRC), downloaded once
    hub = hub or SRC
    p = W / LOCAL[id(hub)] / rel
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
    sync.push(OUT, GRUN, [rel], message, block=True)
    return p

def digest(obj):
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:12]

def label_key(items):
    return digest([[it["stem"], [[round(float(v), 1) for v in b] for b in it["boxes"]]] for it in items])

# ---- HYDRA: its committee, its transformer
def need(p, what):
    if p is None:
        raise RuntimeError(f"{what} is not in {HYDRA_REPO}. Run the HYDRA notebook to the end first (with the same "
                           f"SEED and TV_LABELS), or set HYDRA_REPO.")
    return p

HSEL = json.loads(need(src_get(f"{HRUN}/selection.json", HSRC), "HYDRA's committee (selection.json)").read_text())
NAMES = {int(k): v for k, v in HSEL["names"].items()}
H_CHOSEN = HSEL["chosen"]
H_CHOSEN["cfg"] = sp.sparc_cfg(H_CHOSEN["cfg"])
MEMBERS = [m for m in H_CHOSEN["cfg"]["members"]]
H_RUN_TRAIN, H_RUN_TV = f"{RFM}_s{SEED}", f"{RFM}_{TV_TAG}_s{SEED}"
H_INFO = json.loads(need(src_get(f"{H_RUN_TRAIN}/run_info.json", HSRC), "HYDRA's RF-DETR settings").read_text())
H_DONE = json.loads(need(src_get(f"{H_RUN_TRAIN}/train_done.json", HSRC), "HYDRA's RF-DETR (train only)").read_text())
H_HAS_TV = src_get(f"{H_RUN_TV}/eval/raw_test.npz", HSRC) is not None
print("HYDRA's committee (chosen on validation):", HSEL["describe"])
print(f"HYDRA's RF-DETR: {H_INFO['variant']}, {H_INFO['resolution']} px, best epoch {H_DONE['best_epoch']}; "
      f"retrained on train + {TV_WHAT}: {'yes' if H_HAS_TV else 'no'}")

# ---- STRATA's and CLEAR's YOLO members
sel = src_get(f"{SRUN}/selection.json")
if sel is None:
    raise RuntimeError(f"The STRATA notebook's results ({SRUN}/selection.json) are not in {STRATA_REPO}.")
STRATA_SEL = json.loads(sel.read_text())
PROPOSED = sp.sparc_cfg(STRATA_SEL["proposed"])
cmeta_p = src_get(f"{CRUN}/final/committee_{TV_TAG}/meta.json", CSRC)
if cmeta_p is None:
    raise RuntimeError(f"The CLEAR notebook's final committee ({CRUN}/final/committee_{TV_TAG}) is not in {CLEAR_REPO}.")
CMETA = json.loads(cmeta_p.read_text())
YOLO_ALL = sorted(set(PROPOSED["members"]) | {m for m in MEMBERS if m not in (RFM, HRM)})
CLEAR_RETRAINED = [m for m in CMETA["retrained"] if m in YOLO_ALL]

RAW = {}     # (member, split, which) -> cached boxes; which = "train" (trained on train only) or "tv"
def hr_run(which="train"):
    return f"{HRM}_s{SEED}" if which == "train" else f"{HRM}_{TV_TAG}_s{SEED}"

def raw_of(m, split, which="train"):
    k = (m, split, which)
    if k not in RAW:
        if m == HRM:
            p = RUNS / hr_run(which) / "eval" / f"raw_{split}.npz"
            if not p.exists():
                raise RuntimeError(f"the high-resolution transformer's {split} boxes ({which}) are not cached yet")
        elif m == RFM:
            p = src_get(f"{H_RUN_TRAIN if which == 'train' else H_RUN_TV}/eval/raw_{split}.npz", HSRC)
        elif which == "tv":
            p = src_get(f"{m}_{TV_TAG}_s{SEED}/eval/raw_{split}.npz", CSRC)
        else:
            p = src_get(f"{m}_s{SEED}/eval/raw_{split}.npz")
        if p is None:
            raise RuntimeError(f"{m}: its cached {split} boxes ({which}) are not in the STRATA / CLEAR / HYDRA repo")
        r = pgz.load_raw(p)
        if r["stems"] != [it["stem"] for it in ITEMS[split]]:
            raise RuntimeError(f"{m}: the cached {split} boxes list other images than the data")
        RAW[k] = r
    return RAW[k]

for m in MEMBERS:
    raw_of(m, "val"); raw_of(m, "test")
for m in CLEAR_RETRAINED:
    if m in MEMBERS:
        raw_of(m, "test", "tv")
print("the members' cached boxes on validation and test: ready;", f"CLEAR retrained on train + {TV_WHAT}:",
      ", ".join(m for m in CLEAR_RETRAINED if m in MEMBERS))

# ---- the corrected labels (made by the CLEAR notebook from the review decisions), when they exist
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
EDGES = sp.gate_edges(TRAIN_ROWS, PERSP)          # the size bins of the routed fusion (from the training boxes)
print("size bins (log of the box area / image area):", [round(v, 2) for v in EDGES["size"]],
      "= boxes under", [f"{100 * np.exp(v):.2f} %" for v in EDGES["size"]], "of the image")
""")

md("""## 7. The high-resolution transformer on the training images (GPU, both GPUs)

HYDRA's RF-DETR (trained on the training images at 640 px) is the starting point; it is trained on, still on the
training images only, at `RFHR["resolution"]` px for `RFHR["epochs"]` epochs with a cosine-annealed learning rate.
Validation scores every epoch; the best epoch (EMA weights, mAP50-95, as RF-DETR keeps) is used. Checkpoints go to
Hugging Face every `SYNC_MINUTES` minutes and before the session limit; run all again and it continues from the last
finished epoch. Then its boxes on validation and test are cached (whole image and mirror image).

**Chart T** compares the validation curve with HYDRA's 640 px run: the annealed schedule should keep improving where
the constant-rate run flattened.""")
code(r"""
HR_READY = {}
PLAN_FILE = "memory_plan.json"

def hydra_weights(which):
    # HYDRA's RF-DETR weights: the start of the high-resolution run (train only <- train only; tv <- tv when it exists)
    run = H_RUN_TV if (which != "train" and H_HAS_TV and src_get(f"{H_RUN_TV}/weights.pth", HSRC)) else H_RUN_TRAIN
    return need(src_get(f"{run}/weights.pth", HSRC), f"HYDRA's RF-DETR weights ({run}/weights.pth)"), run

def ensure_info(run, info):
    f = RUNS / run / "run_info.json"
    if f.exists() or sync.download(f"{run}/run_info.json", f):
        old = json.loads(f.read_text())
        diff = [k for k in ("variant", "resolution", "epochs", "labels", "val_labels", "lr", "init", "recipe")
                if old.get(k) != info.get(k)]
        if diff:
            print(f"WARNING {run}: it was started with other settings ({', '.join(diff)}); the run continues with "
                  f"the old ones. To train it again with the current ones, delete the folder {run} in {CKPT_REPO}.")
        return old
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(info, indent=1))
    sync.push(RUNS / run, run, ["run_info.json"], f"{run}: settings", block=True)
    return info

def plan_index(run):
    f = RUNS / run / PLAN_FILE
    if f.exists() or sync.download(f"{run}/{PLAN_FILE}", f):
        return int(json.loads(f.read_text()).get("index", 0))
    return 0

def save_plan(run, k, plan, why):
    f = RUNS / run / PLAN_FILE
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"index": k, "plan": plan, "why": why}, indent=1))
    sync.push(RUNS / run, run, [PLAN_FILE], f"{run}: memory plan {k}", block=True)

def hr_cfg(info, epochs, dataset, keep, eval_interval, weights, plan):
    return {"runs": str(RUNS), "dataset": str(dataset), "variant": info["variant"], "resolution": info["resolution"],
            "epochs": int(epochs), "batch": plan["batch"], "grad_accum": plan["grad_accum"], "lr": info["lr"],
            "workers": RFHR["workers"], "seed": SEED, "patience": None, "eval_interval": eval_interval, "keep": keep,
            "weights": str(weights), "device": None if GPU else "cpu", "min_minutes": STOP_MARGIN_MIN,
            "gpus": max(1, N_GPU), "extra": info["recipe"],
            "model_extra": {"gradient_checkpointing": True} if plan["checkpointing"] else {}}

def hr_train(which, epochs, dataset, info):
    run = hr_run(which)
    info = ensure_info(run, info)
    status = hd.rf_status(run, RUNS / run, sync.files())
    hd.rf_fetch(sync, run, RUNS / run, status)
    if status == "trained" and (RUNS / run / "weights.pth").exists():
        return json.loads((RUNS / run / "train_done.json").read_text())
    if not GPU:
        raise yc.SessionLimit(f"{run} needs a GPU (Settings > Accelerator > GPU T4)")
    need_time(f"training {run}", STOP_MARGIN_MIN)
    weights, src = hydra_weights(which) if info["init"] == "hydra" else ("default", "COCO")
    tv = which != "train"
    plans = gr.memory_plans(RFHR["batch"], RFHR["grad_accum"])
    k = plan_index(run)
    if tv:   # same image size as the train-only run: start from the memory plan that run needed
        k = max(k, plan_index(hr_run("train")))
    k = min(k, len(plans) - 1)
    while True:
        plan = plans[k]
        cfg = hr_cfg(info, epochs, dataset, "last" if tv else "best", 10 ** 6 if tv else 1, weights, plan)
        log = gr.TailLog()
        print(f"{run}: starts from {src}; {plan['batch']} images per GPU x {plan['grad_accum']} accumulation"
              + (", gradient checkpointing" if plan["checkpointing"] else ""))
        try:
            if N_GPU > 1:   # all GPUs at once: Lightning needs a script for that; its output appears here
                hd.rf_train_ddp(run, cfg, sync, deadline=DEADLINE, worker=TOOLS / "hydra_rf_worker.py", log=log)
            else:
                hd.rf_train_run(run, cfg, sync, deadline=DEADLINE, log=log)
            break
        except (yc.SessionLimit, KeyboardInterrupt):
            raise
        except Exception as ex:
            if not (gr.is_oom(f"{type(ex).__name__}: {ex}") or gr.is_oom(log.text())) or k + 1 >= len(plans):
                raise
            k += 1
            print(f"\n{run}: out of GPU memory; trying again with {plans[k]['batch']} images per GPU x "
                  f"{plans[k]['grad_accum']} accumulation" + (" and gradient checkpointing" if plans[k]["checkpointing"] else "")
                  + " (the same images per step)\n")
            save_plan(run, k, plans[k], "out of memory with the plan before")
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return json.loads((RUNS / run / "train_done.json").read_text())

def hr_cache(which, splits):
    run = hr_run(which)
    model = None
    for split in splits:
        rel = f"eval/raw_{split}.npz"
        p = RUNS / run / rel
        if not p.exists():
            sync.download(f"{run}/{rel}", p)
        if p.exists():
            try:
                r = pgz.load_raw(p)
                if r["stems"] == [it["stem"] for it in ITEMS[split]]:
                    continue
            except Exception as ex:
                print(f"{run}: cannot read the cached {split} boxes ({type(ex).__name__}); making them again")
            p.unlink()
        need_time(f"the high-resolution transformer's boxes on {split}")
        if model is None:
            model = hd.rf_model(HR_INFO["variant"], HR_INFO["resolution"], RUNS / run / "weights.pth",
                                device=None if GPU else "cpu")
        print(f"{run}: predicting the {split} images")
        raw = hd.rf_predict_raw(model, ITEMS[split], HR_INFO["resolution"], WINDOWS, zoom=False, batch=4)
        pgz.save_raw(raw, p)
        sync.push(RUNS / run, run, [rel], f"{run}: {split} boxes cached", block=True)
        print(f"  {raw['meta']['seconds'] / len(ITEMS[split]):.3f} s per image (whole + mirror)")
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def curves():
    rows_hr = hd.read_metrics(RUNS / hr_run("train") / "metrics.csv")
    hm = src_get(f"{H_RUN_TRAIN}/metrics.csv", HSRC)
    rows_h = hd.read_metrics(hm) if hm else []
    if not rows_hr:
        return
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    ax.grid(axis="y", color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    for rows, col, lab in ((rows_h, INK2, f"HYDRA: {H_INFO['resolution']} px, constant rate, from COCO"),
                           (rows_hr, BLUE, f"GRANITE: {HR_INFO['resolution']} px, cosine, from HYDRA's model")):
        if rows:
            e = [r["epoch"] for r in rows]
            if col == BLUE and H_DONE.get("epochs_run") and HR_INFO["init"] == "hydra":
                e = [x + int(H_DONE["best_epoch"] or 0) for x in e]     # it starts where HYDRA's best epoch was
            ax.plot(e, [r["AP50"] for r in rows], color=col, linewidth=2, label=lab)
    from matplotlib.ticker import MaxNLocator
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("epoch (GRANITE's run drawn after the HYDRA epoch it starts from)")
    ax.set_ylabel("validation AP50 (EMA weights)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title("Chart T: the transformer on validation, per epoch", loc="left", color=INK)
    fig.tight_layout(); fig.savefig(FIG / "transformer_validation_curves.png", dpi=150, bbox_inches="tight"); plt.show()

HR_INFO = {"variant": H_INFO["variant"], "resolution": int(RFHR["resolution"]), "epochs": int(RFHR["epochs"]),
           "lr": float(RFHR["lr"]), "init": RFHR_INIT, "labels": "train", "val_labels": "original", "seed": SEED,
           "recipe": gr.hr_extra(RFHR["lr_encoder"], RFHR["warmup_epochs"], RFHR["min_factor"])}
HR_INFO = ensure_info(hr_run("train"), HR_INFO)   # a run started before keeps its own settings
try:
    done = hr_train("train", HR_INFO["epochs"], DATA.parent, HR_INFO)
    print(f"high-resolution transformer (train only): {done['epochs_run']} epochs, best epoch {done['best_epoch']}, "
          f"validation AP50 {done['best_val_AP50'] or 0:.3f} (HYDRA's 640 px run: {H_DONE['best_val_AP50'] or 0:.3f}; "
          f"RF-DETR's own evaluation, EMA weights), {done['train_hours']:.2f} h")
    curves()
    hr_cache("train", ("val", "test"))
    HR_READY["train"] = done
except yc.SessionLimit as ex:
    stopped(ex)
sync.wait()
""")

md("""## 8. GRANITE: choose the committee on VALIDATION (CPU)

1. the reference: HYDRA's committee as its validation chose it; the new transformer alone;
2. HYDRA's members + the new transformer × member weights (`FUSIONS`: uniform; one per member; one per member and
   size bin);
3. from the best of step 2, drop one old member at a time while the validation score rises by more than `SEARCH_TOL`.

Score = mean of validation AP50 and validation small AP50; learned weights are scored out-of-fold. The views, the
small-box fusion IoU and the score alignment stay as HYDRA chose them. The test split is not used here; the search
saves itself as it goes.""")
code(r"""
SEL = OUT / "selection.json"
PART = OUT / "selection_partial.json"
DCACHE, CRAW, ROWS = {}, {}, {}
CHOSEN = None
CAL = {}

def calibration():
    # HYDRA's alignment for its members (fitted on validation), plus the new transformer's, when HYDRA aligned scores
    if not H_CHOSEN["calibrate"]:
        return {}
    hc = json.loads(need(src_get(f"{HRUN}/calibration.json", HSRC), "HYDRA's calibration.json").read_text())
    cal = dict(hc["cal"])
    ci = hc.get("cal", {}).get(RFM, {})
    cal[HRM] = hd.fit_calibration(raw_of(HRM, "val"), ITEMS["val"], iou=ci.get("iou", 0.5), min_true=20)
    return cal

def craw(m, split, which, calibrate):
    if not calibrate:
        return raw_of(m, split, which)
    k = (m, split, which)
    if k not in CRAW:
        CRAW[k] = hd.calibrate_raw(raw_of(m, split, which), CAL[m])
    return CRAW[k]

def which_for(m, final):
    if not final:
        return "train"
    if m == HRM:
        return "tv" if "tv" in HR_READY else "train"
    if m == RFM:
        return "tv" if H_HAS_TV else "train"
    return "tv" if m in CLEAR_RETRAINED else "train"

def data_for(s, split, final=False):
    mem = s["cfg"]["members"]
    k = (sp.cluster_key(s["cfg"]), s["calibrate"], split, tuple(which_for(m, final) for m in mem))
    if k not in DCACHE:
        while len(DCACHE) >= 10:
            DCACHE.pop(next(iter(DCACHE)))
        DCACHE[k] = sp.build_split([craw(m, split, which_for(m, final), s["calibrate"]) for m in mem], WINDOWS, PRIOR,
                                   PERSP, s["cfg"], ITEMS[split] if split == "val" else None, NAMES, log=None)
    return DCACHE[k]

BASE = {"cfg": sp.sparc_cfg({**H_CHOSEN["cfg"], "gate_edges": EDGES}), "calibrate": bool(H_CHOSEN["calibrate"])}

def search_key():
    return digest([hd.setting_key(BASE), FUSIONS, SEARCH_TOL, {m: raw_of(m, "val")["meta"] for m in MEMBERS + [HRM]},
                   label_key(ITEMS["val"]), "v1"])

def score(s):
    k = hd.setting_key(s)
    if k not in ROWS:
        need_time("the GRANITE search on validation")
        out = sp.run_setting(s["cfg"], data_for(s, "val"))
        q = pgz.quick_scores(ITEMS["val"], out["preds_val"], NAMES, SMALL_PX2)
        ROWS[k] = {"setting": hd.describe_setting(s), "members": "+".join(s["cfg"]["members"]),
                   "high-res transformer": HRM in s["cfg"]["members"],
                   "member weights": {"uniform": "none", "global": "per member", "size": "per member and size"}.get(
                       s["cfg"]["fusion"], s["cfg"]["fusion"]),
                   "val AP50": q["AP50"], "val AP50 small": q["AP50_small"], "score": pgz.selection_score(q), "s": s}
        PART.parent.mkdir(parents=True, exist_ok=True)
        PART.write_text(json.dumps({"key": search_key(), "rows": ROWS}, indent=1, default=float))
        sync.maybe_push(OUT, GRUN, ["selection_partial.json"], "GRANITE search: partial")
        print(f"  {ROWS[k]['setting']:110s} val AP50 {q['AP50']:.4f}  small {q['AP50_small']:.4f}")
    return ROWS[k]

def choose():
    key = search_key()
    s = hub_json(f"{GRUN}/selection.json", SEL)
    if s and s.get("key") == key:
        return s
    if PART.exists() or sync.download(f"{GRUN}/selection_partial.json", PART):
        p = json.loads(PART.read_text())
        if p.get("key") == key:
            ROWS.update(p["rows"])
            print(f"continuing the search: {len(ROWS)} settings already scored")
    t0 = time.time()
    best, tried = gr.routed_search(score, BASE, HRM, fusions=FUSIONS, tol=SEARCH_TOL)
    s = {"key": key, "chosen_on": "validation", "score": "mean of val AP50 and val AP50 small", "chosen": best,
         "describe": hd.describe_setting(best), "names": NAMES, "seconds": round(time.time() - t0),
         "table": [{k: v for k, v in ROWS[hd.setting_key(t)].items() if k != "s"} for t, _ in tried]}
    save_json(s, "selection.json", "GRANITE: committee chosen on validation")
    return s

if FINISHED and "train" in HR_READY:
    try:
        CAL = calibration()
        S_ = choose()
        CHOSEN = S_["chosen"]
        CHOSEN["cfg"] = sp.sparc_cfg(CHOSEN["cfg"])
        print("Table S: every setting tried on validation (best first)")
        display(pd.DataFrame(S_["table"]).drop(columns=["setting"]).sort_values("score", ascending=False)
                .round(4).reset_index(drop=True))
        print("\nGRANITE committee (chosen on validation):", S_["describe"])
        if HRM not in CHOSEN["cfg"]["members"]:
            print("NOTE: validation did not put the high-resolution transformer in the committee. That is a result too.")
        if CHOSEN["cfg"]["fusion"] in ("global", "size"):
            router = sp.fit_router(data_for(CHOSEN, "val"), CHOSEN["cfg"])
            tab = pd.DataFrame(sp.router_table(router))
            if CHOSEN["cfg"]["fusion"] == "size":
                tab["bin"] = tab["bin"].replace({"smaller than usual": "small boxes (smallest third)",
                                                 "usual": "medium boxes", "larger than usual": "large boxes (largest third)"})
            print("\nTable R: the member weights learned on validation (a larger weight = more say in the fused score)")
            display(tab.round(3))
    except yc.SessionLimit as ex:
        stopped(ex, "The search so far")
    sync.wait()
else:
    print("the earlier steps are not all done yet (see above); run the notebook again")
""")

md("""## 9. Nesting-aware suppression, learned on VALIDATION (CPU)

On the chosen committee's validation boxes (out-of-fold scores), every box is marked when it lies inside a stronger,
larger box of its class (`inside`) or holds a stronger, smaller one (`holds`); `tau` = how much of the smaller box must
be covered, `ratio` = how much larger the other box must be. The factors `beta_in` and `beta_hold` (1 = no change) are
chosen on validation, from the grid in `granite.NEST_GRID`. The same is done for HYDRA's committee (its own validation
boxes), to show the effect of the suppression alone.

**Table N** lists the best settings; the **out-of-fold check** fits on 4/5 of the validation images and scores the
other 1/5 (exact COCO matching), so its gain is not fitted to the images it is scored on. **The check decides:** the
suppression is used only if its out-of-fold score (mean of AP50 and small AP50) beats the plain committee's; otherwise
it is switched off (column `used`), and GRANITE final is the plain committee.""")
code(r"""
NEST = {}
PREDS = {}    # name -> {"val": preds or None, "test": preds}

def committee(s, final, name):
    p = OUT / "final" / name / "preds_test.json.gz"
    key = digest([hd.setting_key(s), final, sorted(HR_READY), TV_TAG, H_HAS_TV,
                  {m: (which_for(m, final), raw_of(m, "test", which_for(m, final))["meta"]) for m in s["cfg"]["members"]},
                  CAL if s["calibrate"] else None, "v1"])
    meta = hub_json(f"{GRUN}/final/{name}/meta.json", p.parent / "meta.json")
    pv = OUT / "final" / name / "preds_val.json.gz"
    if not (meta and meta.get("key") == key and (p.exists() or sync.download(f"{GRUN}/final/{name}/preds_test.json.gz", p))
            and (pv.exists() or sync.download(f"{GRUN}/final/{name}/preds_val.json.gz", pv))):
        need_time(f"the committee on test ({name})")
        out = sp.run_setting(s["cfg"], data_for(s, "val"), data_for(s, "test", final))
        p.parent.mkdir(parents=True, exist_ok=True)
        pf.save_preds(out["preds_test"], p)
        pf.save_preds(out["preds_val"], pv)
        meta = {"key": key, "setting": hd.describe_setting(s), "members": {m: which_for(m, final) for m in s["cfg"]["members"]}}
        (p.parent / "meta.json").write_text(json.dumps(meta, indent=1))
        sync.push(OUT, GRUN, [f"final/{name}/{f}" for f in ("preds_test.json.gz", "preds_val.json.gz", "meta.json")],
                  f"GRANITE: {name} on test", block=True)
    return {"val": pf.load_preds(pv), "test": pf.load_preds(p)}

def hydra_preds(name):
    # HYDRA's own committee boxes (from its repo): committee_train_only / committee_final
    pv = src_get(f"{HRUN}/final/{name}/preds_val.json.gz", HSRC)
    pt = need(src_get(f"{HRUN}/final/{name}/preds_test.json.gz", HSRC), f"HYDRA's {name} boxes")
    return {"val": pf.load_preds(pv) if pv else None, "test": pf.load_preds(pt)}

def fit_nest(tag, val_preds):
    key = digest([tag, digest([[k, v[:5]] for k, v in sorted(val_preds.items())]), gr.NEST_GRID, NEST_FOLDS,
                  label_key(ITEMS["val"]), "v2"])
    d = hub_json(f"{GRUN}/nest_{tag}.json", OUT / f"nest_{tag}.json")
    if d and d.get("key") == key:
        return d
    need_time(f"the nesting-aware suppression ({tag})")
    T = gr.det_table(ITEMS["val"], val_preds, NAMES, SMALL_PX2)
    f = gr.fit_nest(T)
    cf = gr.cross_fit_nest(ITEMS["val"], val_preds, NAMES, SMALL_PX2, folds=NEST_FOLDS, seed=SEED)
    exact = pgz.quick_scores(ITEMS["val"], gr.nest_suppress(val_preds, f["params"]), NAMES, SMALL_PX2)
    used, on = gr.nest_choice(f["params"], cf)   # validation (out-of-fold) decides whether it is used at all
    d = {"key": key, "params": f["params"], "used": on, "params_used": used,
         "plain_fast": f["plain"], "fitted_fast": f["fitted_score"],
         "val_exact_fitted": exact, "val_plain": cf["plain"], "val_out_of_fold": cf["out_of_fold"],
         "fold_params": cf["folds"], "top": sorted(f["tried"], key=lambda r: -r["score"])[:8]}
    save_json(d, f"nest_{tag}.json", f"GRANITE: nesting-aware suppression ({tag})")
    return d

if FINISHED and CHOSEN is not None:
    try:
        PREDS["granite_train_plain"] = committee(CHOSEN, False, "committee_train_only")
        PREDS["hydra_train"] = hydra_preds("committee_train_only")
        PREDS["hydra_final"] = hydra_preds("committee_final")
        for tag, pk in (("granite", "granite_train_plain"), ("hydra", "hydra_train")):
            if PREDS[pk]["val"] is None:
                print(f"{tag}: no validation boxes; no suppression fitted")
                continue
            NEST[tag] = fit_nest(tag, PREDS[pk]["val"])
        rows = []
        for tag, d in NEST.items():
            p = d["params"]
            rows.append({"committee": tag.upper(), **{k: p[k] for k in ("tau", "ratio", "beta_in", "beta_hold")},
                         "val AP50 plain": d["val_plain"]["AP50"], "val AP50 out-of-fold": d["val_out_of_fold"]["AP50"],
                         "val small plain": d["val_plain"]["AP50_small"],
                         "val small out-of-fold": d["val_out_of_fold"]["AP50_small"],
                         "used": "yes" if d["used"] else "no (it did not help out-of-fold)"})
        if rows:
            print("Table N: the suppression chosen on validation, and its out-of-fold check")
            display(pd.DataFrame(rows).round(4))
            for tag, d in NEST.items():
                print(f"\n{tag.upper()}: the best settings on validation (fast scoring)")
                display(pd.DataFrame(d["top"]).round(4))
    except yc.SessionLimit as ex:
        stopped(ex)
    sync.wait()
elif FINISHED:
    print("the earlier steps are not all done yet (see above); run the notebook again")
""")

md("""## 10. The high-resolution transformer on train + validation (GPU, both GPUs)

When validation put it in the committee (or `RFHR_TV = True`), it is trained again on the training **and** validation
images, starting from HYDRA's transformer that was retrained on train + validation (or HYDRA's train-only one), for the
number of epochs validation chose in Section 7, with the same annealed recipe; the weights after the last epoch are
kept (nothing is chosen on seen images). RF-DETR needs a validation folder, so it gets the first 32 validation images
(their score means nothing: they are training data now). Checkpoints and resume as in Section 7.""")
code(r"""
def want_tv():
    if RFHR_TV == "auto":
        return CHOSEN is not None and HRM in CHOSEN["cfg"]["members"]
    return bool(RFHR_TV)

if FINISHED and CHOSEN is not None and want_tv():
    try:
        epochs = int(HR_READY["train"]["best_epoch"] or RFHR["epochs"])
        tv_dir = hd.rf_trainval_dir(DATA, Path(TV_DIR) / f"rf_{TV_TAG}",
                                    val_items=CORR["val"] if TV_LABELS == "corrected" else None, n_val=32, key=TV_TAG)
        info = {**HR_INFO, "epochs": epochs, "labels": "train + validation",
                "val_labels": label_key(CORR["val"]) if TV_LABELS == "corrected" else "original"}
        print(f"high-resolution transformer on train + {TV_WHAT}: {epochs} epochs (the best epoch of the train-only run)")
        done = hr_train("tv", epochs, tv_dir, info)
        hr_cache("tv", ("test",))
        HR_READY["tv"] = done
        print(f"high-resolution transformer on train + {TV_WHAT}: ready ({done['train_hours']:.2f} h)")
    except yc.SessionLimit as ex:
        stopped(ex)
    sync.wait()
elif CHOSEN is not None:
    print("the high-resolution transformer is not in the chosen committee: no train + validation run"
          if RFHR_TV == "auto" else "RFHR_TV = False: no train + validation run")
""")

md("""## 11. The committees on the test images (CPU)

* **GRANITE (train only):** the chosen committee with every member as trained on the training images only, with the
  suppression. Compare it with HYDRA (train only): this isolates the method from the extra training data.
* **GRANITE final:** the same committee with the retrained members (the new transformer and HYDRA's on train +
  validation, the YOLO members CLEAR retrained), with the suppression. Compare it with HYDRA final.
* **Without suppression** and **HYDRA final + suppression** separate the two new parts.
* **Check:** HYDRA's committee re-made here from the same inputs must give HYDRA's own final numbers.

Weights, alignment, suppression and confidence thresholds are all fitted on validation (train-only members) and
carried over.""")
code(r"""
if FINISHED and CHOSEN is not None and (not want_tv() or "tv" in HR_READY) and NEST.get("granite"):
    try:
        PREDS["granite_final_plain"] = committee(CHOSEN, True, "committee_final")
        PREDS["hydra_check"] = committee(BASE, True, "hydra_final_remade")
        ng, nh = NEST["granite"]["params_used"], NEST.get("hydra", {}).get("params_used")
        sup = lambda P, p: {s: (gr.nest_suppress(v, p) if v is not None else None) for s, v in P.items()}
        PREDS["granite_train"] = sup(PREDS["granite_train_plain"], ng)
        PREDS["granite_final"] = sup(PREDS["granite_final_plain"], ng)
        if nh:
            PREDS["hydra_final_nest"] = {"val": gr.nest_suppress(PREDS["hydra_train"]["val"], nh),
                                         "test": gr.nest_suppress(PREDS["hydra_final"]["test"], nh)}
        print("GRANITE's test boxes are ready:", hd.describe_setting(CHOSEN), "| suppression",
              ng if NEST["granite"]["used"] else "off (validation: it did not help out-of-fold)")
    except yc.SessionLimit as ex:
        stopped(ex)
    sync.wait()
elif FINISHED:
    print("the earlier steps are not all done yet (see above); run the notebook again")
""")

md("""## 12. Results on the original labels and on the corrected labels

* **Table 1 (original labels, the main result):** test split. AP50, AP50-95 and AR on all damage and on small damage
  (< 1 % of the image area); P, R, F1 at the F1-best confidence on validation (a retrained setting takes the confidence
  of its train-only counterpart); the granularity-tolerant F1.
* **Table 2 (corrected labels):** the same, when the CLEAR review decisions were applied.
* **Table 3:** paired bootstrap on the test images (1000 resamples): is a gain real?""")
code(r"""
SHOW = ["setting", "AP50", "AP50 small", "AP50-95", "AP50-95 small", "AR100", "AR100 small", "P", "R", "F1",
        "R small", "tolerant F1", "tolerant R small", "conf"]

def strata_preds(exp, sname):
    run = f"{exp}_s{SEED}"
    return {s: pf.load_preds(src_get(f"{run}/eval/{sname}/preds_{s}.json.gz")) for s in ("val", "test")}

def off(tag):   # a row label note when validation switched the suppression off
    return "" if NEST.get(tag, {}).get("used", True) else " (suppression off: it did not help on validation)"

def build_rows():
    P = {"baseline": strata_preds("base_736", "glance"), "strata": strata_preds("strata", "strata")}
    cp = src_get(f"{CRUN}/final/committee_{TV_TAG}/preds_test.json.gz", CSRC)
    P["clear_final"] = {"val": None, "test": pf.load_preds(cp)}
    one = pgz.infer_cfg({"policy": "none", "flip": False})
    two = pgz.infer_cfg({"policy": "none", "flip": True})
    P["rf640_one"] = {s: pgz.infer(raw_of(RFM, s), PRIOR, one)[0] for s in ("val", "test")}
    P["hr_one"] = {s: pgz.infer(raw_of(HRM, s), PRIOR, one)[0] for s in ("val", "test")}
    P["hr_flip"] = {s: pgz.infer(raw_of(HRM, s), PRIOR, two)[0] for s in ("val", "test")}
    if "tv" in HR_READY:
        P["hr_tv_one"] = {"val": None, "test": pgz.infer(raw_of(HRM, "test", "tv"), PRIOR, one)[0]}
    P.update({k: v for k, v in PREDS.items()})
    n = len(CHOSEN["cfg"]["members"])
    hres, lres = HR_INFO["resolution"], H_INFO["resolution"]
    v = H_INFO["variant"]
    L = {"baseline": ("baseline: YOLO26n, one pass", "baseline"),
         "clear_final": (f"CLEAR final (YOLO committee, retrained on train + {TV_WHAT})", "strata"),
         "rf640_one": (f"RF-DETR {v} {lres} px, one pass (train only)", "rf640_one"),
         "hr_one": (f"RF-DETR {v} {hres} px, annealed, one pass (train only)", "hr_one"),
         "hr_flip": (f"RF-DETR {v} {hres} px, image + mirror (train only)", "hr_flip"),
         "hr_tv_one": (f"RF-DETR {v} {hres} px on train + {TV_WHAT}, one pass", "hr_one"),
         "hydra_train": ("HYDRA committee (train only), from the HYDRA repo", "hydra_train"),
         "hydra_final": ("HYDRA final, from the HYDRA repo", "hydra_train"),
         "hydra_check": ("check: HYDRA final re-made here (must match the row above)", "hydra_train"),
         "hydra_final_nest": ("HYDRA final + nesting-aware suppression" + off("hydra"), "hydra_final_nest"),
         "granite_train": (f"GRANITE committee ({n} detectors, train only)", "granite_train"),
         "granite_final_plain": ("GRANITE final without the suppression", "granite_train_plain"),
         "granite_final": (f"GRANITE final ({n} detectors, retrained members)" + off("granite"), "granite_train")}
    return P, {k: x for k, x in L.items() if k in P}

def evaluate_all(name, val_items, test_items, P, L):
    key = digest([name, label_key(val_items), label_key(test_items), sorted(L), sorted(HR_READY), TV_TAG,
                  hd.setting_key(CHOSEN), NEST.get("granite", {}).get("params_used"),
                  NEST.get("hydra", {}).get("params_used"), "v1"])
    d = hub_json(f"{GRUN}/results/{name}.json", OUT / "results" / f"{name}.json")
    if d and d.get("key") == key:
        for r in d["rows"]:
            r["setting"] = L.get(r["name"], (r["setting"],))[0]
        return d
    need_time(f"the results on the {name} labels")
    srcs = {src for _, src in L.values()}
    thr = {k: cl.f1_threshold(val_items, P[k]["val"]) for k in srcs if k in P and P[k]["val"] is not None}
    rows = []
    for k, (lab, src) in L.items():
        t = thr.get(src)
        if t is None:
            print(f"(no validation boxes to choose a confidence for '{lab}'; row left out)")
            continue
        rows.append({"name": k, "setting": lab, **cl.evaluate_on(test_items, P[k]["test"], NAMES, SMALL_PX2, t, name)})
    d = {"key": key, "rows": rows}
    save_json(d, f"results/{name}.json", f"GRANITE: results on the {name} labels")
    return d

PAIRS = [("hydra_final", "granite_final", "GRANITE final vs HYDRA final"),
         ("clear_final", "granite_final", "GRANITE final vs CLEAR final"),
         ("hydra_train", "granite_train", "GRANITE vs HYDRA (both train only)"),
         ("granite_final_plain", "granite_final", "nesting-aware suppression (GRANITE final)"),
         ("hydra_final", "hydra_final_nest", "nesting-aware suppression (HYDRA final)"),
         ("rf640_one", "hr_one", "high resolution + annealing (RF-DETR one pass, train only)")]

def bootstrap(name, test_items, results_key, P):
    key = digest([results_key, BOOTSTRAP, SEED, "v1"])
    d = hub_json(f"{GRUN}/results/bootstrap_{name}.json", OUT / "results" / f"bootstrap_{name}.json")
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
    save_json({"key": key, "rows": out}, f"results/bootstrap_{name}.json", f"GRANITE: bootstrap on the {name} labels")
    return out

def chart_results(tabs, L):
    keys = [k for k in ("baseline", "rf640_one", "hr_one", "clear_final", "hydra_final", "granite_final") if k in L]
    short = {"baseline": "YOLO26n\none pass", "rf640_one": f"RF-DETR\n{H_INFO['resolution']} px",
             "hr_one": f"RF-DETR\n{HR_INFO['resolution']} px", "clear_final": "CLEAR\nfinal",
             "hydra_final": "HYDRA\nfinal", "granite_final": "GRANITE\nfinal"}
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
    fig.suptitle("Test results: single transformers and the final committees", x=0.01, ha="left", color=INK)
    fig.tight_layout(); fig.savefig(FIG / "results_ap50.png", dpi=150, bbox_inches="tight"); plt.show()

TABLES, BOOT = {}, []
if FINISHED and "granite_final" in PREDS:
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
        sync.push(OUT, GRUN, ["results/*"], "GRANITE: results tables and charts", block=True)
        o = TABLES["original"].set_index("name")
        if "hydra_check" in o.index and "hydra_final" in o.index:
            gap = abs(o.loc["hydra_check", "AP50"] - o.loc["hydra_final", "AP50"])
            print(f"\ncheck: HYDRA final re-made here differs from HYDRA's own by {gap:.4f} AP50 "
                  + ("(OK)" if gap < 0.002 else "(NOT OK: the inputs differ from the HYDRA run; look before reporting)"))
        for name, df in TABLES.items():
            for _, r in df[df.name.isin(["hydra_final", "granite_final"])].iterrows():
                print(f"{name:9s} labels | {r['setting']:58s} AP50 {r['AP50']:.3f}  small {r['AP50 small']:.3f}  "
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

* **The main result** is Table 1, `GRANITE final` against `HYDRA final` (Table 3 says whether the gain is real).
  `GRANITE (train only)` against `HYDRA (train only)` isolates the method from the extra training data.
* **Each part on its own** (Table 3): `high resolution + annealing` (the two transformers alone), `nesting-aware
  suppression` on GRANITE and on HYDRA, and the member weights (Table S: uniform vs per member vs per member and size;
  Table R shows what each member contributes per size bin).
* **If GRANITE does not beat HYDRA**, say so: the committee is at the label-consistency limit (frame-pair agreement F1
  0.54 vs F1 0.57). Do not tune on test.
* **The corrected labels (Table 2)** are where a bigger, fairer number can come from. They need the CLEAR review, done
  by a person, once:
  1. on huggingface.co open your repo `rdd-india-clear-yolo`, folder `review`, and download `review_test.zip` (and
     `review_val.zip`);
  2. unzip it and open `review.html` in a browser (it works offline);
  3. for each card, look at the photo and answer by the written box rules at the top of the page (buttons or keys
     1–4; `j` / `k` move); at the end press **Save decisions_test.csv** (`decisions_val.csv` in the validation pack):
     the browser downloads that file;
  4. upload it, with that name, to the same `review` folder of the repo (Files and versions > review > Add file >
     Upload files);
  5. run the CLEAR notebook again (it builds the corrected labels), then this one: Table 2 appears.
  The decisions CSVs do not exist until you make them; the detectors must never fill them in.
* **For the paper:** repeat with `SEED = 1` and `2` (all notebooks) and report mean (std); report the training time and
  passes per image; cite RF-DETR (Robinson et al., 2025), DINOv2 (Oquab et al., 2023), FixRes (Touvron et al., NeurIPS
  2019) for training at one resolution and testing at another, SGDR (Loshchilov and Hutter, ICLR 2017) for the cosine
  schedule, weighted boxes fusion (Solovyev et al., 2021), TIDE (Bolya et al., ECCV 2020) for error types, and
  Soft-NMS (Bodla et al., ICCV 2017), the closest relative of a score-decaying suppression. Search once more for
  "containment suppression object detection" and "nested box suppression crack detection" before writing "first".
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}, "accelerator": "GPU"},
      "nbformat": 4, "nbformat_minor": 5}
out = HERE / "GRANITE_small_damage.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("wrote", out)

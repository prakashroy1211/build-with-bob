#!/usr/bin/env python3
"""Generate kaggle/KITE_small_damage.ipynb: KITE (committee Knowledge Into a Tiny dEtector) for small road damage in
Indian street-view images. One YOLO26n (2.4 M parameters, one pass per image) is trained to reproduce what a committee
of four detectors sees (dense scores, boxes and features, with extra weight on small damage), on both Kaggle GPUs at
once; it is retrained on train + validation; ablations separate each part; everything is scored once on test, on the
original and (after the CLEAR review) the corrected labels, against the earlier single detectors and committees.
Resumable across Kaggle sessions: checkpoints and every intermediate result go to Hugging Face, and Run All continues
where the last session stopped.

Self-contained: the notebook carries scripts/yolo_compare.py, pf_yolo.py, pgz_yolo.py, prism_yolo.py, sparc_yolo.py,
strata_yolo.py, clear_yolo.py, granite.py, kite_yolo.py and kite_worker.py. Re-run this script after changing them.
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
                      "strata_yolo.py", "clear_yolo.py", "granite.py", "kite_yolo.py", "kite_worker.py")}
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})


md(r"""
# KITE: committee Knowledge Into a Tiny dEtector, for small road damage

**Project:** small road and infrastructure damage detection in Indian street-view images (RDD2022 India, 2 classes:
crack, pothole). **KITE** trains ONE lightweight detector (YOLO26n: 2.4 M parameters, about 7 GFLOPs at 736 px, one
pass per image) to reproduce what a committee of detectors sees.

## 1. Where we are (GRANITE notebook, seed 0, test split, original labels)

| setting | detectors run per image | AP50 | AP50 small (< 1 % of the image) |
|---|---|---|---|
| YOLO26n, one pass (the baseline) | 1 | 0.456 | 0.346 |
| YOLO26n student (+ pseudo-labelled pool), one pass | 1 | 0.467 | 0.327 |
| RF-DETR Small 640 px, one pass | 1 | 0.502 | 0.361 |
| RF-DETR Small 896 px (GRANITE), one pass | 1 | 0.492 | 0.345 |
| CLEAR final (YOLO committee) | 7 | 0.549 | 0.445 |
| HYDRA final (7 YOLO + RF-DETR) | 8 | 0.573 | 0.468 |
| **GRANITE final** (+ RF-DETR 896; st_v11 left out) | 8 | **0.580** | **0.459** |

GRANITE vs HYDRA (paired bootstrap): +0.7 AP50 [−0.4, +1.7] and −0.9 small AP50: **no real gain**.

## 2. Why the numbers stopped rising (measured, not guessed)

1. **The committee is saturated.** Each new member adds less: the first transformer added +2.4 AP50, the second
   (896 px) +0.7, inside the noise. The members make the same mistakes on the same images.
2. **Resolution is not the bottleneck.** RF-DETR at 896 px scored *lower* than at 640 px (0.492 vs 0.502; small
   0.345 vs 0.361); YOLO26n at 1024 px scored lower than at 736 px on small damage (0.294 vs 0.345).
3. **Model size is not the bottleneck.** YOLO26s (4 × the parameters) scored like YOLO26n (0.450 vs 0.455).
4. **The noise is as large as the gains.** The 896 px transformer trained on train + validation (more data) scored
   lower than the one trained on train only (0.470 vs 0.492). A difference of 1 point is not a result here.
5. **The labels cap every metric.** Two near-identical photos of the same spot, labelled independently, agree at box
   F1 0.54; GRANITE's F1 is 0.577 (0.618 when a box at another granularity counts). The committee already agrees with
   the labels about as well as the labels agree with themselves.
6. **Few small boxes.** About 315 small test boxes: a small-AP50 difference needs 3–4 points to be shown real.
7. **What has worked in this project:** committees (+11 AP50 over one detector), the mirror-image view (+1 to +4),
   pseudo-labels on unlabelled photos (+1), retraining on train + validation. **What has not:** new layers (LiNT,
   P2 head, GAM, CrossConv), zoom crops, higher resolution, bigger backbones, more members.

**0.9 on every metric is not reachable on these labels by any detector**, and a paper that claimed it would not
survive review. A committee of 8 detectors is also not a lightweight model. The useful, publishable question is:
**how much of the committee's accuracy can ONE small detector keep?**

## 3. The method: KITE

The deployed model is a plain YOLO26n (nothing added at inference). During training only, four teachers that share
its anchor grid (the committee's YOLO members base_736, st_n, v11_736, st_v11; strides 8/16/32 at 736 px) run on
every training batch, and the student learns from their **average**:

1. **Committee dense-score distillation:** at every anchor and class, a Bernoulli KL divergence pulls the student's
   score towards the committee's mean probability. Background where all teachers see nothing teaches it to stay
   quiet; damage the teachers disagree on gives soft targets instead of the labeller's 0 / 1 (this is where an
   ensemble's knowledge lives: Hinton et al. 2015; Allen-Zhu and Li 2023).
2. **Committee box distillation:** where the committee is confident, the student's box is pulled (GIoU) towards the
   teachers' confidence-weighted mean box (localization distillation: Zheng et al. 2022).
3. **Committee feature distillation:** per teacher, a 1×1 projector maps the student's neck features onto the
   teacher's; the error is weighted by the committee's confidence (Ultralytics' distillation loss, averaged over the
   four teachers).
4. **Small-damage emphasis:** anchors whose committee box covers under 1 % of the image weigh twice as much in all
   three losses.

It also trains on the 1,959 unlabelled photos with STRATA's pseudo-labels (as the student st_n did), so the teachers
teach on images nobody labelled (noisy-student style). The protocol stays: everything chosen on validation; KITE is
retrained on train + validation for the epoch count validation chose, with the teachers that were retrained the same
way; the test split is used once; paired bootstrap for every claim.

**Runs** (each about 2.5–3.5 h on two T4s; the log prints the measured minutes per epoch):

| run | what it is | why |
|---|---|---|
| `kite` | KITE, 4 teachers, train + pool | the method |
| `kite_tv` | the same on train + validation (+ pool) | the final model |
| `kite_1t` | one teacher (st_n, the best single detector) | committee vs one teacher |
| `kite_nosmall` | no small-damage emphasis | does it help small damage? |
| `kd_ultra` | Ultralytics' own distillation from YOLO26s (features only) | the standard method |

Free baselines from the earlier repos: YOLO26n (no pool), the student st_n (pool, no distillation), their train +
validation versions, the teachers' committee itself, and the CLEAR / HYDRA / GRANITE committees.

**Honest expectation:** +1 to +4 AP50 over YOLO26n at the same cost (perhaps 0.48–0.51), still below the 8-detector
committee (0.58). Whatever comes out, Table 3 says which part was real.

## 4. How to run it

* Kaggle: **Settings > Accelerator > GPU T4 x2**, **Internet on**, and your **HF_TOKEN** secret (write access)
  switched on (Add-ons > Secrets). The STRATA and CLEAR notebooks must have run to the end (this notebook reads
  `rdd-india-strata-yolo` and `rdd-india-clear-yolo`, and HYDRA / GRANITE for the comparison rows, and never changes
  them).
* **Leave `GPUS = "auto"`** (the last GRANITE run had `GPUS = 1`, so it trained on one GPU only). With T4 x2 every run
  trains on both GPUs at once (each takes half of every batch of 32; the gradients are averaged), so the recipe does
  not depend on the number of GPUs and a run may move between one and two GPUs from session to session.
* **Save & Run All.** Each step saves its result to your private repo `rdd-india-kite`. A run's checkpoint goes there
  every `SYNC_MINUTES` minutes and just before the session limit; the notebook stops itself cleanly before Kaggle's
  12 hours. **When a session ends (or the connection drops, or you press Stop), run all again**, in the same or a new
  session: finished steps are read back, and a half-trained run continues from its last finished epoch.
* Time: `kite` + `kite_tv` fit in one session on T4 x2 (about 6 h); the three ablations in a second one. Set
  `ABLATIONS = []` to skip them (Table 3 then has fewer rows).
* Each push of a checkpoint adds about 20 MB to the repo's history (small for a nano model).
""")

code(r"""
# ---------------------------------------------------------------- CONFIG ----------------------------------------------
HF_DATASET   = "aiswarya9302/RDD2022_India_2class_balance"   # the same 2-class data as before
DATA_ZIP     = "RDD2022_India_2class.zip"
POOL_DATASET = "aiswarya9302/RDD_Official_Dataset"           # the unlabelled photos of the STRATA students
POOL_ZIP     = "RDD2022_India_Official.zip"
POOL_PART    = ["test", "images"]
STRATA_REPO  = "auto"   # read only;  "auto" = <HF user>/rdd-india-strata-yolo
CLEAR_REPO   = "auto"   # read only;  "auto" = <HF user>/rdd-india-clear-yolo
HYDRA_REPO   = "auto"   # read only (comparison rows); "auto" = <HF user>/rdd-india-hydra-yolo
GRANITE_REPO = "auto"   # read only (comparison rows); "auto" = <HF user>/rdd-india-granite
CKPT_REPO    = "auto"   # this notebook's private repo; "auto" = <HF user>/rdd-india-kite
SEED = 0

STUDENT  = "yolo26n"    # the deployed detector: "yolo26n" (2.4 M parameters) or "yolo11n" (2.6 M)
TEACHERS = ["base_736", "st_n", "v11_736", "st_v11"]   # the committee's members with the student's anchor grid
KD = {"feat": 6.0,      # feature distillation weight (Ultralytics' default)
      "cls": 1.0,       # dense score distillation weight
      "box": 2.5,       # box distillation weight
      "alpha": 1.0,     # extra weight on small-damage anchors (1.0 = twice the weight)
      "small_frac": 0.01, "small_conf": 0.05, "box_conf": 0.3}
USE_POOL = True         # also train on the pseudo-labelled unlabelled photos (as the STRATA student st_n)
RECIPE = {"imgsz": 736, "batch": 32, "epochs": 100, "patience": 30, "workers": 4}   # base_736's recipe
ABLATIONS = ["kite_1t", "kite_nosmall", "kd_ultra"]    # [] = only KITE and KITE final
ONE_TEACHER = "st_n"    # the teacher of kite_1t (the best single detector of the committee)
ULTRA_TEACHER = "s_736" # the teacher of kd_ultra (YOLO26s, the usual "bigger teacher")
TV_LABELS = "original"  # must match the CLEAR run: "corrected" if CLEAR retrained on the corrected validation labels
TV_EPOCHS = "auto"      # "auto" = the epoch validation chose for kite (train only), at least 30

GPUS = "auto"           # GPUs that train together: "auto" = every GPU of the session; 1 = one GPU
CACHE = "auto"          # image cache: "auto" = "ram" on one GPU, none on two (two copies would not fit in memory)
SESSION_HOURS = 11.5
SYNC_MINUTES  = 15      # the checkpoint goes to Hugging Face at most this often (and always before the session limit)
BOOTSTRAP = 1000
INFER_BORDER = 0.01

# advanced
DEVICE = 0
DATA_DIR = "/tmp/rdd_data"
POOL_DIR = "/tmp/rdd_pool"
KITE_DIR = "/tmp/kite_data"
STOP_MARGIN_MIN = 25           # do not start training with less than this many minutes left
EVAL_MARGIN_MIN = 10           # do not start a long step with less than this many minutes left
ULTRALYTICS_VERSION = "8.4.223"
""")

code(r"""
import os, sys, json, time, shutil, zipfile, subprocess, gc, hashlib
from pathlib import Path

def pip(*pkgs):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)

try:
    import ultralytics
    if ultralytics.__version__ != ULTRALYTICS_VERSION:
        raise ImportError
except ImportError:
    pip(f"ultralytics=={ULTRALYTICS_VERSION}")
for mod, pkg in (("pycocotools", "pycocotools"), ("sklearn", "scikit-learn"), ("cv2", "opencv-python-headless")):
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
import granite as gr
import kite_yolo as ky
import ultralytics, torch
GPU = torch.cuda.is_available() and DEVICE != "cpu"
N_GPU = (torch.cuda.device_count() if GPUS == "auto" else max(1, min(int(GPUS), torch.cuda.device_count()))) if GPU else 0
print("ultralytics", ultralytics.__version__, "| torch", torch.__version__,
      "| GPU:", f"{N_GPU} x {torch.cuda.get_device_name(0)}" if GPU else "none",
      "| training on", "both GPUs at once" if N_GPU == 2 else f"{N_GPU} GPUs at once" if N_GPU > 2 else "one GPU")
if not GPU:
    print("NOTE: no GPU. The CPU steps run; training needs Settings > Accelerator > GPU T4 x2.")
CACHE_MODE = ("ram" if N_GPU <= 1 else False) if CACHE == "auto" else CACHE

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
GRANITE_REPO = auto(GRANITE_REPO, "rdd-india-granite")
CKPT_REPO = auto(CKPT_REPO, "rdd-india-kite")
api.create_repo(CKPT_REPO, repo_type="model", private=True, exist_ok=True)
print("reads", STRATA_REPO, "and", CLEAR_REPO, "(and HYDRA / GRANITE for the comparison) | saves to the private repo",
      CKPT_REPO)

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

md("""## 6. The teachers, the baselines and the earlier results (CPU)

Read only. STRATA: the teachers' weights (trained on train only, or train + pool for the students), their cached boxes
on validation and test, the pseudo-labels of the unlabelled photos. CLEAR: the same detectors retrained on train +
validation (the final teachers), and the corrected labels when the review decisions were applied there. HYDRA and
GRANITE: their final committees' test boxes (comparison rows only).""")
code(r"""
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
INK, INK2, BLUE, ORANGE, GREEN, GRID = "#191919", "#666666", "#257de0", "#f47230", "#2f9e6e", "#e6e6e6"
plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
FIG = W / "figures"; FIG.mkdir(exist_ok=True)
SMALL_PX2 = 0.01 * float(np.median([it["W"] * it["H"] for it in ITEMS["test"]]))
NAMES = {0: "crack", 1: "pothole"}
MODELS = {"yolo26n": "yolo26n.pt", "yolo11n": "yolo11n.pt", "yolo26s": "yolo26s.pt"}
IMGSZ = int(RECIPE["imgsz"])

RUNS = W / "runs"
KRUN = f"kite_s{SEED}"                 # this notebook's results: runs/kite_s0/ (and the same folder on the hub)
OUT = RUNS / KRUN
SRUN, CRUN, HRUN, GRUN = f"strata_s{SEED}", f"clear_s{SEED}", f"hydra_s{SEED}", f"granite_s{SEED}"
TV_TAG = "tvc" if TV_LABELS == "corrected" else "tv"
TV_WHAT = "corrected validation" if TV_LABELS == "corrected" else "validation"
sync = yc.HubSync(api, CKPT_REPO, W, every_min=SYNC_MINUTES)
SRC = yc.HubSync(api, STRATA_REPO, W / "_strata", every_min=1e9)
CSRC = yc.HubSync(api, CLEAR_REPO, W / "_clear", every_min=1e9)
HSRC = yc.HubSync(api, HYDRA_REPO, W / "_hydra", every_min=1e9)
GSRC = yc.HubSync(api, GRANITE_REPO, W / "_granite", every_min=1e9)
LOCAL = {id(SRC): "_strata", id(CSRC): "_clear", id(HSRC): "_hydra", id(GSRC): "_granite"}

def src_get(rel, hub=None):
    # a file of the STRATA repo (CLEAR: hub=CSRC, HYDRA: HSRC, GRANITE: GSRC), downloaded once; None if missing
    hub = hub or SRC
    p = W / LOCAL[id(hub)] / rel
    try:
        return p if (p.exists() or hub.download(rel, p)) else None
    except Exception as ex:
        print(f"(cannot read {rel} from {hub.repo}: {type(ex).__name__})")
        return None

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
    sync.push(OUT, KRUN, [rel], message, block=True)
    return p

def digest(obj):
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:12]

def label_key(items):
    return digest([[it["stem"], [[round(float(v), 1) for v in b] for b in it["boxes"]]] for it in items])

# ---- the teachers' weights: train only (STRATA) and train + validation (CLEAR)
def weights_of(member, which="train"):
    rel = f"{member}_s{SEED}/weights/best.pt" if which == "train" else f"{member}_{TV_TAG}_s{SEED}/weights/best.pt"
    p = src_get(rel, SRC if which == "train" else CSRC)
    if p is None:
        repo = STRATA_REPO if which == "train" else CLEAR_REPO
        raise RuntimeError(f"{member}: its weights ({rel}) are not in {repo}. Run the "
                           f"{'STRATA' if which == 'train' else 'CLEAR'} notebook to the end first (same SEED), or "
                           f"remove {member} from TEACHERS.")
    return p

for m in TEACHERS:
    weights_of(m, "train"); weights_of(m, "tv")
print("teachers:", ", ".join(TEACHERS), "| weights for train only (STRATA) and train +", TV_WHAT, "(CLEAR): ready")
for m in sorted({ONE_TEACHER, ULTRA_TEACHER} if ABLATIONS else set()):
    if (m == ONE_TEACHER and "kite_1t" in ABLATIONS) or (m == ULTRA_TEACHER and "kd_ultra" in ABLATIONS):
        weights_of(m, "train")

# ---- cached boxes of the earlier detectors (single-detector baselines and the teachers' committee)
RAW = {}
def raw_of(m, split, which="train"):
    k = (m, split, which)
    if k not in RAW:
        if which == "train":
            p = src_get(f"{m}_s{SEED}/eval/raw_{split}.npz")
        else:
            p = src_get(f"{m}_{TV_TAG}_s{SEED}/eval/raw_{split}.npz", CSRC)
        if p is None:
            raise RuntimeError(f"{m}: its cached {split} boxes ({which}) are not in the STRATA / CLEAR repo")
        r = pgz.load_raw(p)
        if r["stems"] != [it["stem"] for it in ITEMS[split]]:
            raise RuntimeError(f"{m}: the cached {split} boxes list other images than the data")
        RAW[k] = r
    return RAW[k]

for m in TEACHERS:
    raw_of(m, "val"); raw_of(m, "test"); raw_of(m, "test", "tv")
print("the teachers' cached boxes (validation, test; test of the retrained ones): ready")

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
EDGES = sp.gate_edges(TRAIN_ROWS, PERSP)
sel = src_get(f"{SRUN}/selection.json")
if sel is None:
    raise RuntimeError(f"The STRATA notebook's results ({SRUN}/selection.json) are not in {STRATA_REPO}.")
PROPOSED = sp.sparc_cfg({**json.loads(sel.read_text())["proposed"], "gate_edges": EDGES})

# ---- the training data: train (+ the pseudo-labelled pool), and train + validation (+ pool)
POOL_FILES, PSEUDO = None, None
def pool_images():
    global POOL_FILES
    if POOL_FILES is None:
        d = Path(POOL_DIR) / "images"
        files = sorted(p for p in d.glob("*") if p.suffix.lower() in st.IMG_EXT) if d.exists() else []
        if not files:
            inp = Path("/kaggle/input")
            zips = sorted(inp.glob("**/" + POOL_ZIP)) if inp.exists() else []
            z = zips[0] if zips else hf_download(POOL_DATASET, POOL_ZIP)
            print("unpacking the unlabelled photos from", z)
            files = st.extract_pool(z, d, tuple(p.lower() for p in POOL_PART))
            if str(z).startswith(str(W)):
                os.remove(z)
        POOL_FILES = {f.stem: f for f in files}
    return POOL_FILES

def pseudo():
    global PSEUDO
    if PSEUDO is None:
        p = src_get(f"{SRUN}/pseudo/strata.json")
        if p is None:
            raise RuntimeError(f"the STRATA pseudo-labels ({SRUN}/pseudo/strata.json) are not in {STRATA_REPO}")
        PSEUDO = json.loads(p.read_text())
    return PSEUDO

def tv_val_key():
    return label_key(CORR["val"]) if TV_LABELS == "corrected" else "original"

def data_yaml(which):
    if which == "train":
        yml = DATA
    else:
        val_images = cl.write_split(CORR["val"], Path(KITE_DIR) / "val_corrected") if TV_LABELS == "corrected" else None
        yml = cl.trainval_yaml(DATA, Path(KITE_DIR) / f"data_{TV_TAG}.yaml", val_images)
    if USE_POOL:
        pl = pseudo()
        tag = which if which == "train" else f"{TV_TAG}|{tv_val_key()}"
        yml = st.write_student_data(yml, pool_images(), pl["labels"], Path(KITE_DIR) / f"student_{which}",
                                    f"{pl['key']}|{tag}", pl["cfg"])
    return yml
print("pseudo-labelled pool:", "used" if USE_POOL else "not used",
      f"({len(pseudo()['labels'])} photos with STRATA's pseudo-labels)" if USE_POOL else "")
""")

md("""## 7. Training: KITE, its final version and the ablations (GPU, both GPUs)

Each run trains in a separate process (on both GPUs with T4 x2) whose output appears below; the first process uploads
the checkpoint. Runs that are finished are read back; a half-trained run continues from its last finished epoch. The
validation numbers Ultralytics prints for the train + validation run are on seen images and mean nothing.""")
code(r"""
SUFFIX = "" if STUDENT == "yolo26n" else f"_{STUDENT}"
RUN_DEFS = {
    "kite":         {"which": "train", "teachers": TEACHERS, "kd": {}, "what": "KITE (4 teachers)"},
    "kite_tv":      {"which": "tv", "teachers": TEACHERS, "kd": {}, "what": f"KITE final (train + {TV_WHAT})"},
    "kite_1t":      {"which": "train", "teachers": [ONE_TEACHER], "kd": {}, "what": f"KITE, one teacher ({ONE_TEACHER})"},
    "kite_nosmall": {"which": "train", "teachers": TEACHERS, "kd": {"alpha": 0.0}, "what": "KITE without small emphasis"},
    "kd_ultra":     {"which": "train", "teachers": [ULTRA_TEACHER], "kd": {"mode": "builtin"},
                     "what": f"Ultralytics distillation from {ULTRA_TEACHER}"},
}
ORDER = ["kite", "kite_tv"] + [a for a in ABLATIONS if a in RUN_DEFS]
bad = [a for a in ABLATIONS if a not in RUN_DEFS]
if bad:
    print("unknown ablations left out:", bad)

def run_name(name):
    if name == "kite_tv":
        return f"kite{SUFFIX}_{TV_TAG}_s{SEED}"
    return f"{name}{SUFFIX}_s{SEED}"

def kd_for(name):
    d = RUN_DEFS[name]
    return ky.kd_cfg({**KD, **d["kd"], "teachers": [str(weights_of(m, d["which"])) for m in d["teachers"]]})

def tv_epochs():
    if TV_EPOCHS != "auto":
        return int(TV_EPOCHS)
    p = RUNS / run_name("kite") / "train_done.json"
    return cl.fixed_epochs(json.loads(p.read_text()) if p.exists() else None)

def ensure_info(run, info):
    f = RUNS / run / "run_info.json"
    if f.exists() or sync.download(f"{run}/run_info.json", f):
        old = json.loads(f.read_text())
        diff = [k for k in ("student", "teachers", "kd", "epochs", "pool", "labels", "val_labels") if old.get(k) != info.get(k)]
        if diff:
            print(f"WARNING {run}: it was started with other settings ({', '.join(diff)}). To train it again with the "
                  f"current ones, delete the folder {run} in {CKPT_REPO}.")
        return old
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(info, indent=1))
    sync.push(RUNS / run, run, ["run_info.json"], f"{run}: settings", block=True)
    return info

def cache_raw(run, split):
    # the run's boxes on a split: whole image and mirror image (as the earlier detectors' caches)
    p = RUNS / run / "eval" / f"raw_{split}.npz"
    if not p.exists():
        sync.download(f"{run}/eval/raw_{split}.npz", p)
    if p.exists():
        try:
            r = pgz.load_raw(p)
            if r["stems"] == [it["stem"] for it in ITEMS[split]] and r["meta"].get("imgsz") == IMGSZ:
                return r
        except Exception as ex:
            print(f"{run}: cannot read the cached {split} boxes ({type(ex).__name__}); making them again")
        p.unlink()
    need_time(f"the {split} boxes of {run}")
    from ultralytics import YOLO
    print(f"{run}: predicting the {split} images at {IMGSZ} px (image + mirror image)")
    raw = pgz.predict_raw(YOLO(str(RUNS / run / "weights" / "best.pt")), ITEMS[split], IMGSZ, DEVICE, [], flip=True,
                          border=INFER_BORDER)
    pgz.save_raw(raw, p)
    sync.push(RUNS / run, run, [f"eval/raw_{split}.npz"], f"{run}: {split} boxes cached", block=True)
    return raw

KRAW, DONE = {}, {}
def train_one(name):
    d, run = RUN_DEFS[name], run_name(name)
    which = d["which"]
    epochs = int(RECIPE["epochs"]) if which == "train" else tv_epochs()
    kd = kd_for(name)
    info = {"run": run, "student": STUDENT, "teachers": d["teachers"], "kd": {k: v for k, v in kd.items() if k != "teachers"},
            "epochs": epochs, "pool": bool(USE_POOL), "labels": "train" if which == "train" else "train + validation",
            "val_labels": tv_val_key() if which == "tv" else None, "seed": SEED, **RECIPE}
    ensure_info(run, info)
    status = yc.run_status(run, RUNS / run, sync.files())
    yc.fetch_run(sync, run, RUNS / run, status)
    if status in ("new", "partial"):
        if not GPU:
            raise yc.SessionLimit(f"{run} needs a GPU (Settings > Accelerator > GPU T4 x2)")
        need_time(f"training {run}", STOP_MARGIN_MIN)
        yml = data_yaml(which)
        cfg = {"runs": str(RUNS), "epochs": epochs, "workers": RECIPE["workers"], "device": DEVICE,
               "patience": int(RECIPE["patience"]) if which == "train" else epochs + 1, "cache": CACHE_MODE,
               "seed": SEED, "imgsz": IMGSZ, "batch": int(RECIPE["batch"]), "data": str(yml),
               "min_minutes": STOP_MARGIN_MIN}
        if which == "tv":
            cfg["extra_train_args"] = {"val": False}
        print(f"\n{run}: {d['what']}; {epochs} epochs at most, {IMGSZ} px, batch {RECIPE['batch']} "
              f"({'one GPU' if N_GPU <= 1 else f'{N_GPU} GPUs'}), teachers: {', '.join(d['teachers'])}")
        ky.launch(run, MODELS[STUDENT], cfg, sync, gpus=max(1, N_GPU), deadline=DEADLINE, kd=kd,
                  worker=TOOLS / "kite_worker.py")
    DONE[name] = json.loads((RUNS / run / "train_done.json").read_text())
    for split in (("val", "test") if which == "train" else ("test",)):
        KRAW[(name, split)] = cache_raw(run, split)

if FINISHED:
    for name in ORDER:
        try:
            train_one(name)
            print(f"{run_name(name)}: ready ({DONE[name]['epochs_run']} epochs, best {DONE[name]['best_epoch']}, "
                  f"{DONE[name]['train_hours']:.2f} h)")
        except yc.SessionLimit as ex:
            stopped(ex)
            break
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    sync.wait()
if DONE:
    rows = [{"run": run_name(n), "what": RUN_DEFS[n]["what"], "epochs run": v["epochs_run"], "best epoch": v["best_epoch"],
             "best val AP50": v["best_val_mAP50"], "hours": v["train_hours"], "resumed at": v["resumed_at_epochs"]}
            for n, v in DONE.items()]
    print("\nTable T: the training runs (val AP50 as printed by Ultralytics; not used for the results)")
    display(pd.DataFrame(rows))
""")

md("""## 8. The teachers' committee (CPU)

What KITE learns to imitate: the four teachers fused as in STRATA (the same fusion setting, chosen on validation
there), with the members trained on train only and, for the final row, retrained on train + validation. The gap
between this row and KITE is what one small detector could not keep.""")
code(r"""
TEACH = {}
def teachers_committee(final):
    name = "teachers_final" if final else "teachers_train"
    which = "tv" if final else "train"
    cfg = sp.sparc_cfg({**PROPOSED, "members": list(TEACHERS)})
    key = digest([sp.cfg_key(cfg), which, TV_TAG, {m: raw_of(m, "test", which)["meta"] for m in TEACHERS}, "v1"])
    p, pv = OUT / "teachers" / name / "preds_test.json.gz", OUT / "teachers" / name / "preds_val.json.gz"
    meta = hub_json(f"{KRUN}/teachers/{name}/meta.json", p.parent / "meta.json")
    if not (meta and meta.get("key") == key and (p.exists() or sync.download(f"{KRUN}/teachers/{name}/preds_test.json.gz", p))
            and (pv.exists() or sync.download(f"{KRUN}/teachers/{name}/preds_val.json.gz", pv))):
        need_time(f"the teachers' committee ({name})")
        Dv = sp.build_split([raw_of(m, "val") for m in TEACHERS], WINDOWS, PRIOR, PERSP, cfg, ITEMS["val"], NAMES, log=None)
        Dt = sp.build_split([raw_of(m, "test", which) for m in TEACHERS], WINDOWS, PRIOR, PERSP, cfg, None, NAMES, log=None)
        out = sp.run_setting(cfg, Dv, Dt)
        p.parent.mkdir(parents=True, exist_ok=True)
        pf.save_preds(out["preds_test"], p)
        pf.save_preds(out["preds_val"], pv)
        (p.parent / "meta.json").write_text(json.dumps({"key": key, "members": TEACHERS, "which": which}, indent=1))
        sync.push(OUT, KRUN, [f"teachers/{name}/{f}" for f in ("preds_test.json.gz", "preds_val.json.gz", "meta.json")],
                  f"KITE: the teachers' committee ({name})", block=True)
    return {"val": pf.load_preds(pv), "test": pf.load_preds(p)}

if FINISHED:
    try:
        TEACH["teachers_train"] = teachers_committee(False)
        TEACH["teachers_final"] = teachers_committee(True)
        print("the teachers' committee: ready (train only and retrained)")
    except yc.SessionLimit as ex:
        stopped(ex)
    sync.wait()
""")

md("""## 9. Results on the original labels and on the corrected labels

* **Table 1 (original labels, the main result):** test split. AP50, AP50-95 and AR on all damage and on small damage
  (< 1 % of the image area); P, R, F1 at the F1-best confidence on validation (a train + validation setting takes the
  confidence of its train-only counterpart); the granularity-tolerant F1. A committee also runs extra views
  (mirror image, zoom windows) of each detector.
* **Table 2 (corrected labels):** the same, when the CLEAR review decisions were applied.
* **Table 3:** paired bootstrap on the test images (1000 resamples): is a gain real?
* **Table 4:** size and speed (the KITE model is a plain YOLO26n: the same size and speed as the baseline).""")
code(r"""
SHOW = ["setting", "networks per image", "AP50", "AP50 small", "AP50-95", "AP50-95 small", "AR100", "AR100 small", "P", "R", "F1",
        "R small", "tolerant F1", "tolerant R small", "conf"]
ONE = pgz.infer_cfg({"policy": "none", "flip": False})
TWO = pgz.infer_cfg({"policy": "none", "flip": True})

def single(raw_v, raw_t, cfg):
    return {"val": pgz.infer(raw_v, PRIOR, cfg)[0] if raw_v is not None else None, "test": pgz.infer(raw_t, PRIOR, cfg)[0]}

def committee_pair(test_hub, test_rel, val_hub, val_rel, nest_rel=None):
    # a committee's final test boxes, and the validation boxes of its train-only version (for its confidence)
    pt = src_get(test_rel, test_hub)
    if pt is None:
        return None
    pv = src_get(val_rel, val_hub)
    out = {"val": pf.load_preds(pv) if pv else None, "test": pf.load_preds(pt)}
    if nest_rel:
        n = src_get(nest_rel, test_hub)
        nd = json.loads(n.read_text()) if n else {}
        if nd.get("used"):
            out = {k: gr.nest_suppress(v, nd["params_used"]) if v is not None else None for k, v in out.items()}
    return out

def n_members(hub, rel, path):
    # how many detectors a committee runs per image (read from its own files)
    p = src_get(rel, hub)
    try:
        d = json.loads(p.read_text())
        for k in path:
            d = d[k]
        return f"{len(d)} detectors"
    except Exception:
        return "several detectors"

def build_rows():
    P, L = {}, {}
    def add(key, label, nets, src, preds):
        if preds is not None:
            P[key], L[key] = preds, (label, src, nets)
    add("base_one", "YOLO26n, one pass (train only)", "1", "base_one",
        single(raw_of("base_736", "val"), raw_of("base_736", "test"), ONE))
    add("stn_one", "YOLO26n student st_n (+ pool, no distillation), one pass", "1", "stn_one",
        single(raw_of("st_n", "val"), raw_of("st_n", "test"), ONE))
    for name in ORDER:
        if RUN_DEFS[name]["which"] == "train" and (name, "test") in KRAW:
            add(f"{name}_one", RUN_DEFS[name]["what"] + ", one pass", "1", f"{name}_one",
                single(KRAW[(name, "val")], KRAW[(name, "test")], ONE))
    if ("kite", "test") in KRAW:
        add("kite_two", "KITE, image + mirror image", "1 (2 views)", "kite_two",
            single(KRAW[("kite", "val")], KRAW[("kite", "test")], TWO))
    add("base_tv_one", f"YOLO26n on train + {TV_WHAT}, one pass", "1", "base_one",
        single(None, raw_of("base_736", "test", "tv"), ONE))
    add("stn_tv_one", f"student st_n on train + {TV_WHAT}, one pass", "1", "stn_one",
        single(None, raw_of("st_n", "test", "tv"), ONE))
    if ("kite_tv", "test") in KRAW:
        add("kite_tv_one", f"KITE final (train + {TV_WHAT}), one pass", "1", "kite_one",
            single(None, KRAW[("kite_tv", "test")], ONE))
        add("kite_tv_two", "KITE final, image + mirror image", "1 (2 views)", "kite_two",
            single(None, KRAW[("kite_tv", "test")], TWO))
    nt = f"{len(TEACHERS)} detectors"
    if "teachers_train" in TEACH:
        add("teachers_train", f"the {len(TEACHERS)} teachers' committee (train only)", nt, "teachers_train",
            TEACH["teachers_train"])
    if "teachers_final" in TEACH:
        add("teachers_final", f"the {len(TEACHERS)} teachers' committee (retrained)", nt, "teachers_train",
            TEACH["teachers_final"])
    for key, label, hub, test_rel, val_hub, val_rel, size, nest in (
            ("clear_final", "CLEAR final (YOLO committee)", CSRC, f"{CRUN}/final/committee_{TV_TAG}/preds_test.json.gz",
             SRC, f"strata_s{SEED}/eval/strata/preds_val.json.gz",
             n_members(CSRC, f"{CRUN}/final/committee_{TV_TAG}/meta.json", ["members"]), None),
            ("hydra_final", "HYDRA final (YOLO + RF-DETR committee)", HSRC,
             f"{HRUN}/final/committee_final/preds_test.json.gz", HSRC, f"{HRUN}/final/committee_train_only/preds_val.json.gz",
             n_members(HSRC, f"{HRUN}/selection.json", ["chosen", "cfg", "members"]), None),
            ("granite_final", "GRANITE final (YOLO + 2 RF-DETR committee)", GSRC,
             f"{GRUN}/final/committee_final/preds_test.json.gz", GSRC,
             f"{GRUN}/final/committee_train_only/preds_val.json.gz",
             n_members(GSRC, f"{GRUN}/final/committee_final/meta.json", ["members"]), f"{GRUN}/nest_granite.json")):
        c = committee_pair(hub, test_rel, val_hub, val_rel, nest)
        if c is not None:
            own = c["val"] is not None
            add(key, label + ("" if own else " (confidence of the teachers' committee)"), size,
                key if own else "teachers_train", c)
    return P, L

def evaluate_all(name, val_items, test_items, P, L):
    key = digest([name, label_key(val_items), label_key(test_items), sorted(L), TV_TAG,
                  {k: DONE[k]["best_epoch"] for k in DONE}, sorted(TEACH), "v1"])
    d = hub_json(f"{KRUN}/results/{name}.json", OUT / "results" / f"{name}.json")
    if d and d.get("key") == key:
        return d
    need_time(f"the results on the {name} labels")
    srcs = {src for _, src, _ in L.values()}
    thr = {k: cl.f1_threshold(val_items, P[k]["val"]) for k in srcs if k in P and P[k]["val"] is not None}
    rows = []
    for k, (lab, src, passes) in L.items():
        t = thr.get(src)
        if t is None:
            print(f"(no validation boxes to choose a confidence for '{lab}'; row left out)")
            continue
        rows.append({"name": k, "setting": lab, "networks per image": passes,
                     **cl.evaluate_on(test_items, P[k]["test"], NAMES, SMALL_PX2, t, name)})
    d = {"key": key, "rows": rows}
    save_json(d, f"results/{name}.json", f"KITE: results on the {name} labels")
    return d

PAIRS = [("base_one", "kite_one", "KITE vs YOLO26n (one pass each, train only)"),
         ("stn_one", "kite_one", "distillation: KITE vs the same student without it (st_n)"),
         ("kd_ultra_one", "kite_one", "committee distillation vs Ultralytics' one-teacher distillation"),
         ("kite_1t_one", "kite_one", "four teachers vs one teacher"),
         ("kite_nosmall_one", "kite_one", "small-damage emphasis"),
         ("base_tv_one", "kite_tv_one", "KITE final vs YOLO26n final (both train + validation)"),
         ("stn_tv_one", "kite_tv_one", "KITE final vs student final (both train + validation)"),
         ("teachers_train", "kite_one", "KITE vs its teachers' committee (what one detector did not keep)"),
         ("granite_final", "kite_tv_one", "KITE final vs GRANITE final (its full committee)")]

def bootstrap(name, test_items, results_key, P):
    key = digest([results_key, BOOTSTRAP, SEED, "v1"])
    d = hub_json(f"{KRUN}/results/bootstrap_{name}.json", OUT / "results" / f"bootstrap_{name}.json")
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
    save_json({"key": key, "rows": out}, f"results/bootstrap_{name}.json", f"KITE: bootstrap on the {name} labels")
    return out

def efficiency():
    d = hub_json(f"{KRUN}/results/efficiency.json", OUT / "results" / "efficiency.json")
    run = run_name("kite_tv") if "kite_tv" in DONE else run_name("kite")
    if d and d.get("run") == run:
        return d
    need_time("the size and speed measurement")
    eff = yc.efficiency(RUNS / run / "weights" / "best.pt", IMGSZ, DEVICE if GPU else "cpu",
                        [it["file"] for it in ITEMS["test"][:50]], n_gpu=200 if GPU else 0, n_cpu=30)
    teach = {m: ky.model_cost(weights_of(m, "train"), IMGSZ) for m in TEACHERS}
    d = {"run": run, "kite": eff, "teachers": teach}
    save_json(d, "results/efficiency.json", "KITE: size and speed")
    return d

def chart_results(tabs, L):
    keys = [k for k in ("base_one", "stn_one", "kd_ultra_one", "kite_one", "kite_tv_one", "teachers_final",
                        "granite_final") if k in L]
    short = {"base_one": "YOLO26n", "stn_one": "student\nst_n", "kd_ultra_one": "Ultralytics\nKD", "kite_one": "KITE",
             "kite_tv_one": "KITE\nfinal", "teachers_final": "4 teachers\n(committee)", "granite_final": "GRANITE\n(9 nets)"}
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
    fig.suptitle("One small detector (KITE) against the baselines and the committees", x=0.01, ha="left", color=INK)
    fig.tight_layout(); fig.savefig(FIG / "results_ap50.png", dpi=150, bbox_inches="tight"); plt.show()

def chart_curves():
    curves = {}
    for lab, path in (("YOLO26n (no pool)", src_get(f"base_736_s{SEED}/results.csv")),
                      ("student st_n (pool)", src_get(f"st_n_s{SEED}/results.csv")),
                      ("KITE", RUNS / run_name("kite") / "results.csv")):
        if path is not None and Path(path).exists():
            rows = yc.read_results(path)
            curves[lab] = ([int(float(r["epoch"])) for r in rows], [float(r.get("metrics/mAP50(B)", 0) or 0) for r in rows])
    if len(curves) < 2:
        return
    fig, a = plt.subplots(figsize=(7, 3.6))
    for (lab, (x, y)), color in zip(curves.items(), (INK2, ORANGE, BLUE)):
        a.plot(x, y, color=color, linewidth=2, label=lab)
    a.grid(color=GRID, linewidth=0.8); a.set_xlabel("epoch"); a.set_ylabel("validation AP50")
    a.legend(frameon=False, fontsize=9); a.set_title("Validation AP50 while training", loc="left", color=INK)
    fig.tight_layout(); fig.savefig(FIG / "val_curves.png", dpi=150, bbox_inches="tight"); plt.show()

TABLES, BOOT = {}, []
if FINISHED and "kite" in DONE:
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
        E = efficiency()
        k, t = E["kite"], E["teachers"]
        erows = [{"model": "KITE (a plain " + STUDENT + ")", "networks per image": 1, "params (M)": round(k["params_M"], 2),
                  "GFLOPs": round(k["GFLOPs"], 1), "T4 FP16 ms": round(k.get("gpu_fp16_total_ms", float("nan")), 1),
                  "CPU ms": round(k.get("cpu_fp32_total_ms", float("nan")), 1)},
                 {"model": "the 4 teachers (one pass each)", "networks per image": len(t),
                  "params (M)": round(sum(v["params_M"] for v in t.values()), 2),
                  "GFLOPs": round(sum(v["GFLOPs"] for v in t.values()), 1), "T4 FP16 ms": "", "CPU ms": ""}]
        print(f"\nTable 4: size and speed at {IMGSZ} px (batch 1; GFLOPs of a committee = the sum of its members', "
              "before its extra views and fusion)")
        display(pd.DataFrame(erows))
        chart_results(TABLES, L)
        chart_curves()
        OUTR = OUT / "results"; OUTR.mkdir(parents=True, exist_ok=True)
        for name, df in TABLES.items():
            df.to_csv(OUTR / f"table_{name}_labels.csv", index=False)
        if BOOT:
            pd.DataFrame(BOOT).to_csv(OUTR / "table_bootstrap.csv", index=False)
        pd.DataFrame(erows).to_csv(OUTR / "table_efficiency.csv", index=False)
        for f in FIG.glob("*"):
            shutil.copy2(f, OUTR / f.name)
        sync.push(OUT, KRUN, ["results/*"], "KITE: results tables and charts", block=True)
        o = TABLES["original"].set_index("name")
        for k in ("base_one", "stn_one", "kite_one", "kite_tv_one", "teachers_final", "granite_final"):
            if k in o.index:
                r = o.loc[k]
                print(f"{r['setting'][:62]:62s} AP50 {r['AP50']:.3f}  small {r['AP50 small']:.3f}  F1 {r['F1']:.3f}")
    except yc.SessionLimit as ex:
        stopped(ex)
    sync.wait()
done = FINISHED and bool(TABLES) and all(n in DONE for n in ORDER)
print("\nALL DONE" + ("" if CORR else " (the corrected-label results come after the CLEAR review; see Section 10)")
      if done else "\nNOT FINISHED YET: run the notebook again to continue")
""")

md(r"""
## 10. Reading the results and writing them up

* **The main result** is Table 1: `KITE final` against `YOLO26n final` and `student final` (same size, same speed,
  Table 4), and how far it is from the committees. Table 3 says whether each gain is real.
* **Each part on its own** (Table 3): distillation vs none (`st_n`), committee vs one teacher (`kite_1t`), committee
  distillation vs Ultralytics' standard one-teacher distillation (`kd_ultra`), and the small-damage emphasis
  (`kite_nosmall`, read on the small AP50 row).
* **If KITE does not beat the student st_n**, say so: then the committee's extra knowledge does not pass to a nano
  model on these labels, which is itself a finding (report it with the label-consistency limit, F1 0.54).
* **For the paper (applied / lightweight venue):** the diagnosis (Section 2: what did and did not move the numbers,
  with the bootstrap), the label-consistency ceiling, the corrected benchmark, and KITE with its ablations, repeated
  with `SEED = 1` and `2` (all notebooks) and reported as mean (std). Report size and speed (Table 4) next to accuracy:
  a committee's accuracy at one nano model's cost is the claim, not 0.9.
* **Cite:** knowledge distillation (Hinton, Vinyals and Dean, 2015); ensemble distillation (Allen-Zhu and Li, ICLR
  2023); localization distillation (Zheng et al., CVPR 2022 / TPAMI 2023); quality focal loss / GFL (Li et al.,
  NeurIPS 2020) for soft dense targets; Noisy Student (Xie et al., CVPR 2020) for pseudo-labels; YOLO26 and the
  Ultralytics distillation; RDD2022 (Arya et al., 2022). Search once more for "multi-teacher distillation object
  detection" and "ensemble distillation road damage" before writing "first".
* **The corrected labels (Table 2)** need the CLEAR review, done by a person, once:
  1. on huggingface.co open your repo `rdd-india-clear-yolo`, folder `review`, and download `review_test.zip` (and
     `review_val.zip`);
  2. unzip it and open `review.html` in a browser (it works offline);
  3. answer each card by the written box rules at the top of the page; at the end press **Save decisions_test.csv**
     (`decisions_val.csv` in the validation pack): the browser downloads that file;
  4. upload it, with that name, to the same `review` folder of the repo;
  5. run the CLEAR notebook again (it builds the corrected labels), then this one: Table 2 appears.
  The decisions CSVs do not exist until you make them; the detectors must never fill them in.
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}, "accelerator": "GPU"},
      "nbformat": 4, "nbformat_minor": 5}
out = HERE / "KITE_small_damage.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("wrote", out)

#!/usr/bin/env python3
"""Generate kaggle/SPARC_YOLO_small_damage.ipynb: SPARC-YOLO (a scale-specialist, perspective-aware routed committee
of detectors) for small road damage in Indian street-view images, built on the lessons of the PF, PGZ and PRISM
notebooks. Reuses their trained models and cached predictions, trains two new specialists (YOLO26n at 1024 px and
YOLO11n at 736 px), fits the routed fusion on validation, and reports general and small-object metrics in original
image coordinates with paired bootstrap tests. Resumable across Kaggle sessions, with checkpoints and every
intermediate result on Hugging Face.

Self-contained: the notebook carries scripts/yolo_compare.py, pf_yolo.py, pgz_yolo.py, prism_yolo.py and
sparc_yolo.py. Re-run this script after changing them.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
from nb_shared import HF_DOWNLOAD  # noqa: E402

TOOLS = {name: (REPO / "scripts" / name).read_text()
         for name in ("yolo_compare.py", "pf_yolo.py", "pgz_yolo.py", "prism_yolo.py", "sparc_yolo.py")}
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})


md(r"""
# SPARC-YOLO: a scale-specialist, perspective-routed committee of detectors for small road damage in Indian street-view images

## 1. What the PRISM-YOLO notebook showed (one seed, Kaggle T4)

All numbers are on the **test** split, in original image pixels (pycocotools). "Small" means under 1 % of the image
area (337 test boxes). GFLOPs and GPU ms are per image, for all passes.

| setting | members | passes | GFLOPs | test AP50 | AP50-95 | AP50 crack | AP50 pothole | AP50 small | AP small | F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline: one pass | YOLO26n 736 px | 1 | 7 | 0.455 | 0.171 | 0.489 | 0.421 | 0.345 | 0.112 | 0.488 |
| zoom + flip (PGZ) | YOLO26n | 4 | 29 | 0.480 | 0.185 | 0.516 | 0.445 | 0.366 | 0.119 | 0.494 |
| zoom + flip | YOLO26s | 4 | 110 | 0.475 | 0.179 | 0.495 | 0.455 | 0.347 | 0.112 | 0.495 |
| PRISM, learnt re-scorer | YOLO26s + zoom-trained YOLO26n, flip | 4 | 69 | 0.485 | 0.185 | 0.517 | 0.453 | 0.353 | 0.115 | 0.506 |
| **PRISM, plain fusion** | the same two, flip | 4 | 69 | **0.493** | **0.195** | **0.531** | 0.454 | **0.367** | **0.123** | **0.512** |

Paired bootstrap (gain, 95 % interval), and the validation search:
* **Two members beat one:** +6.4 points AP50 [significant], +7.8 small AP50 [significant] over the best single member
  with the same views. On validation, three members (YOLO26n + YOLO26s + zoom-trained YOLO26n, with zoom) were best
  (0.505 AP50, 0.364 small).
* **The learnt re-scorer did not help:** −0.8 AP50 and −1.4 small AP50 against plain fusion on test, and 2–3 points
  below plain fusion out-of-fold on validation, for every member subset. With about 900 true detections in the
  validation split, a model with ~30 features and hundreds of tree leaves over-fits. No feature group mattered.
* **A larger model did not help:** YOLO26s alone was 0.6 points below YOLO26n (not significant), for 4× the compute.

Lessons from all notebooks so far:
1. Native resolution helps (736 px beat 640 px). Warping the image, a stride-4 head and zoom-crop training hurt.
2. Looking several times helps: flip and guided zoom windows.
3. **Several different detectors help most**, and **difference matters more than size**: the zoom-trained YOLO26n is
   the weakest member alone, yet the best partner.
4. A second stage with many free parameters over-fits. Anything fitted on validation must have **few parameters**.
5. The score is still the bottleneck: many missed small damages are found, with the right box, but a low score.

## 2. SPARC-YOLO, the proposed method

```
                 ┌── YOLO26n 736 px            (base; reused)                        ┐
                 ├── YOLO26s 736 px            (capacity; reused)                    │  every member is trained
 image ─ views ─►├── zoom-trained YOLO26n      (reused)                              ├─ on FULL images only
  · whole image  ├── YOLO26n 1024 px  NEW      far / small damage gets 1.4x more pixels   (lessons 1, 3)
  · mirror       ├── YOLO11n 736 px   NEW      another detector family: different errors │
  · K zoom       └── (YOLO26n 736 run at 1024: test-time up-scaling, no training)      ┘
    windows, chosen once from the fused glance (PGZ)
                                     ▼
 CLUSTER  all boxes of all members and views (same class, IoU > 0.55); per member: score and coverage (as PRISM)
                                     ▼
 ROUTE    the fused score is a weighted mean of the members' scores, where each member's weight depends on the
          box's PERSPECTIVE-NORMALISED SIZE z = (log area − typical log area of that class at that image row) / spread,
          both taken from the TRAINING labels. Three bins: smaller than usual for its row (far, thin, small damage),
          usual, larger than usual. Per bin: one weight per member and one exponent (ranks the bins against each other).
          With all weights 1 this is PRISM's plain fusion, the best so far.
                                     ▼
 boxes with routed scores, in the original image
```

* **Why it should help.** Lesson 3: more and more different members. The high-resolution member is a specialist for
  far, small damage, and the YOLO11n member makes different mistakes. Lesson 5: routing lets each specialist count
  where it is good. A high-resolution model is usually better on small, far damage and worse on large, near damage;
  plain fusion gives it the same weight everywhere.
* **Few parameters (lesson 4).** For 5 members: 5 × 3 weights + 3 exponents = 18 numbers, chosen from coarse grids by
  coordinate ascent. Compare PRISM's tree model with hundreds of leaves.
* **Fitted on validation, tested on test.** The weights are fitted on the validation split with 5-fold cross-fitting
  by image, so every validation number is **out-of-fold**. The test split is scored by the weights fitted on all of
  validation. Nothing is fitted or chosen on test.
* **Cost.** Every member costs 1 + 1 + K passes per image (glance, flip, zoom). The routing costs microseconds. The
  tables report passes, GFLOPs and measured time per image. A **SPARC-lite** setting, the best one under a compute
  budget (`LITE_GFLOPS`), is reported too.

**Closest published work (cite it and say how SPARC differs).**
* Ensembles and test-time augmentation with box fusion: WBF (Solovyev et al., Image Vis. Comput. 2021); ProbEn
  (Chen et al., ECCV 2022).
* Mixtures of experts and scale-aware detectors: Scale-Aware Trident Networks (Li et al., ICCV 2019), SNIP / SNIPER
  (Singh and Davis, CVPR 2018 / NeurIPS 2018: each scale of an image pyramid trained and used only for the object sizes
  it handles well).
* Zoom-in and slicing for small objects: SAHI (ICIP 2022), ClusDet (ICCV 2019).
* Road damage ensembles: the winning entries of the IEEE BigData Global Road Damage Detection Challenges (2020, 2022)
  were YOLO ensembles with test-time augmentation.

SPARC differs:
* its members are **specialists by design** (resolution, family, zoom training), all trained on full images;
* their **fusion weights depend on the perspective-normalised size** of each box, a street-view prior taken from the
  training labels, not on the raw box size alone (`sparc_size` is that ablation);
* it has **few, out-of-fold parameters**, after a learnt re-scorer was shown to over-fit on this data;
* it is tested with **paired bootstraps** and reports compute next to accuracy.

Search the literature once more before you write "first" (see Section 14).

## 3. What is run

| member | what | training |
|---|---|---|
| `base_736` | YOLO26n, 736 px | **reused** from the PRISM notebook (or PGZ / PF), with its cached predictions |
| `s_736` | YOLO26s, 736 px | **reused** from the PRISM notebook; never trained here |
| `pgz_n` | the zoom-trained YOLO26n | **reused** from the PRISM (or PGZ) notebook; never trained here |
| `hr_1024` | **YOLO26n, 1024 px** (high-resolution specialist) | **trained here**, about 4–6 h on a T4 |
| `v11_736` | **YOLO11n, 736 px** (another family) | **trained here**, about 2.5–3.5 h on a T4 |
| `up_1024` | `base_736`'s weights run at 1024 px | no training (tells whether *training* at 1024 px matters) |

1. **Single models**, with the PGZ code: `glance` (one pass) and `pgz` (zoom + flip, PGZ's validation choice).
2. **SPARC search on validation:** every subset of the members × views (`flip`, `pgz`) with uniform fusion; then the
   routed fusion for the best `ROUTE_TOP` of them. The best by mean(AP50, AP50 small), out-of-fold, is **`sparc`**.
   The best setting under `LITE_GFLOPS` GFLOPs per image is **`sparc_lite`**.
3. **Ablations**, every one on the same test images:

| setting | what changes |
|---|---|
| `sparc_uniform` / `sparc_persp` | plain fusion / perspective-routed fusion of the same members and views |
| `sparc_size` | routed by plain box size instead of the perspective-normalised size |
| `sparc_global` | one weight per member (no routing by size) |
| `sparc_no_zoom` | no zoom windows (glance + mirror only) |
| `sparc_no_<member>` | without one of the new specialists |
| `sparc_single` | the best single member with the same views |
| `prism_prev` | PRISM's best on test (YOLO26s + zoom-trained YOLO26n, flip, plain fusion), re-run here |
| `prism_best_val` | PRISM's best on validation (three members, zoom, plain fusion), now also on test |

4. **Paired bootstrap** (1000 resamples of the test images) for every claim; cost; time per image (GPU FP16 and
   CPU); the fitted routing weights; example images.

## 4. What to expect, honestly
**Scores of about 0.9 are not reachable on RDD2022 India with an honest protocol** (test images never seen in
training or fitting, no image in two splits, COCO-style AP in original pixels). Crack boxes are ambiguous: two careful
annotators draw them differently, and that caps every model. The best so far is 0.493 test AP50 and 0.367 AP50 on
small damage. A realistic hope for SPARC is **one to three more points on both**. If the bootstrap confirms it, that is
a solid, publishable result. If SPARC does not win, the tables show it, and the ablations say which part failed.
Papers that report about 0.9 on road damage usually report validation scores, precision at one threshold, or data
with copies across splits.

## 5. How to run
1. Settings: **Accelerator GPU** (T4 or P100), **Internet on**.
2. Add-ons → Secrets: **`HF_TOKEN`** (a Hugging Face token with **write** access), switched on for this notebook.
   It is the same token as for the earlier notebooks: it also reads their repos.
3. **Save Version → Save & Run All** (or **Run All** in an open session).

**Stopping and resuming.** Everything is saved to a private Hugging Face repo, `<your HF user>/rdd-india-sparc-yolo`:
* the training checkpoint (`last.pt`) of the member in training, every `SYNC_MINUTES` and whenever training stops;
* the cached predictions of every member;
* the validation search, even half-done;
* every evaluated setting and its fitted weights.

Training stops by itself before the session limit. If the session is killed, at most `SYNC_MINUTES` of training is
lost. **Run the notebook again, in a new session or the same one, and it continues where it stopped.** Finished steps
are skipped; a half-trained member continues from its last saved epoch.

**Time on a T4:**

| step | time |
|---|---|
| copying the reused members | a few minutes |
| `hr_1024` training | about 4–6 h |
| `v11_736` training | about 2.5–3.5 h |
| cached predictions (3 new members) | about 30 min |
| single-model evaluation and timing | about 30 min |
| SPARC search on validation (CPU) | 20–40 min |
| SPARC evaluation and timing | about 30 min |

In total about 9–11 h: one or two runs of the notebook.
""")

code(r"""
# ---------------- CONFIG ----------------
HF_DATASET = "aiswarya9302/RDD2022_India_2class_balance"   # the same 2-class data as before
DATA_ZIP   = "RDD2022_India_2class.zip"
PRISM_REPO = "auto"   # the PRISM-YOLO notebook's repo (trained members + cached predictions); "auto" = <HF user>/rdd-india-prism-yolo
PGZ_REPO   = "auto"   # the PGZ-YOLO notebook's repo (fallback);                                  "auto" = <HF user>/rdd-india-pgz-yolo
PF_REPO    = "auto"   # the PF-YOLO notebook's repo (fallback for base_736);                       "auto" = <HF user>/rdd-india-pf-yolo
CKPT_REPO  = "auto"   # this notebook's private repo;                                              "auto" = <HF user>/rdd-india-sparc-yolo

MODELS = {"yolo26n": "yolo26n.pt", "yolo26s": "yolo26s.pt", "yolo11n": "yolo11n.pt", "yolov8n": "yolov8n.pt"}

# the committee, prepared one after another in this order.
#   reuse: where a finished copy may be taken from ("prism:<run>", "pgz:<run>", "pf:<run>"), if trained with the
#          same settings; reuse_only: never trained here; weights_of: run another member's weights at this imgsz
#   role:  "earlier" (from an earlier notebook), "specialist" (new here; gets a "without it" ablation)
MEMBERS = {
    "base_736": {"model": "yolo26n", "imgsz": 736, "batch": 32, "role": "earlier",
                 "reuse": ["prism:base_736", "pgz:base_736", "pf:base_736"]},
    "s_736":    {"model": "yolo26s", "imgsz": 736, "batch": 16, "role": "earlier", "reuse": ["prism:s_736"],
                 "reuse_only": True},
    "pgz_n":    {"model": "yolo26n", "imgsz": 736, "batch": 32, "role": "earlier", "reuse": ["prism:pgz_n", "pgz:pgz"],
                 "reuse_only": True},
    "hr_1024":  {"model": "yolo26n", "imgsz": 1024, "batch": 16, "role": "specialist"},   # NEW: trained here
    "v11_736":  {"model": "yolo11n", "imgsz": 736, "batch": 32, "role": "specialist"},    # NEW: trained here
    "up_1024":  {"model": "yolo26n", "imgsz": 1024, "role": "specialist", "weights_of": "base_736"},  # no training
    # another family (about 3 h on a T4); remove the # to add it:
    # "v8_736": {"model": "yolov8n", "imgsz": 736, "batch": 32, "role": "specialist"},
}
SEED = 0

# inference: the zoom windows (as in PGZ-YOLO) and the clusters (as in PRISM)
INFER = {"lam": 0.5, "tau": 0.15, "cand_area": 0.02, "cand_min": 0.02, "cand_cap": 0.5, "zoom_max_area": 0.03,
         "fuse_iou": 0.55, "border": 0.01}
PGZ_SETTING = "auto"   # K, w_zoom and flip chosen on validation by the PGZ notebook; "auto" = read from PGZ_REPO
SPARC = {"max_clusters": 150, "folds": 5, "sweeps": 3, "tol": 1e-4,
         "w_grid": [0.0, 0.25, 0.5, 1.0, 2.0, 4.0], "gamma_grid": [0.5, 0.7, 0.85, 1.0, 1.2, 1.5]}
GATE_BINS = 3          # scale bins of the routed fusion (tertiles of the training boxes)
SEARCH = {"views": ["flip", "pgz"], "fusions": ["persp"], "route_top": 6}
LITE_GFLOPS = 40.0     # SPARC-lite: the best setting with at most this many GFLOPs per image
SPEED_SPARC = ["sparc", "sparc_lite", "sparc_single"]   # settings whose time per image is measured

# training: the same recipe as the earlier notebooks (batch per member above)
EPOCHS, PATIENCE, WORKERS, CACHE = 100, 30, 4, "ram"   # "ram" falls back to no cache when memory is short
EXTRA_TRAIN_ARGS = {}

SESSION_HOURS = 11.5
SYNC_MINUTES  = 10
LATENCY_GPU_IMAGES, LATENCY_CPU_IMAGES = 100, 20
BOOTSTRAP = 1000

# advanced
DEVICE = 0
DATA_DIR = "/tmp/rdd_data"
STOP_MARGIN_MIN = 20           # do not start training with less than this many minutes left
EVAL_MARGIN_MIN = 20           # do not start a long evaluation step with less than this many minutes left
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
for mod, pkg in (("pycocotools", "pycocotools"), ("sklearn", "scikit-learn")):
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
import ultralytics, torch
print("ultralytics", ultralytics.__version__, "| torch", torch.__version__,
      "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
if DEVICE != "cpu" and not torch.cuda.is_available():
    raise RuntimeError("No GPU. In the notebook editor: Settings > Accelerator > GPU T4 (or P100), then run again. "
                       "If GPU is greyed out, verify your phone number in your Kaggle account settings first.")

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
PRISM_REPO, PGZ_REPO = auto(PRISM_REPO, "rdd-india-prism-yolo"), auto(PGZ_REPO, "rdd-india-pgz-yolo")
PF_REPO, CKPT_REPO = auto(PF_REPO, "rdd-india-pf-yolo"), auto(CKPT_REPO, "rdd-india-sparc-yolo")
api.create_repo(CKPT_REPO, repo_type="model", private=True, exist_ok=True)
print("reusing from", PRISM_REPO, PGZ_REPO, "and", PF_REPO, "| this notebook saves to the private repo", CKPT_REPO)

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
""")

md("## 6. Data")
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
print(DATA.read_text())
for sp_ in ("train", "val", "test"):
    print(f"{sp_:5s} {len(list((DATA.parent / sp_ / 'images').glob('*'))):5d} images")
""")

md("""## 7. What the training labels say about the street scene

All priors come from the **training** labels only. The oversampled `_aug` copies are left out, so every real image
counts once.
* **Road prior** (for choosing the zoom windows, as in PGZ): the share of the small training boxes inside each of the
  3 × 3 windows.
* **Perspective prior** (as in PRISM): per class, the typical log box area and its spread along the image row.
* **Scale bins of the routed fusion:** the perspective-normalised size of a box is z = (log area − typical log area at
  its row) / spread. The bin edges are the tertiles of z over the training boxes. For the `sparc_size` ablation, the
  edges are the tertiles of the plain log area.""")
code(r"""
import numpy as np, cv2
import matplotlib.pyplot as plt
INK, INK2, BLUE, ORANGE, GRID = "#191919", "#666666", "#257de0", "#f47230", "#e6e6e6"
plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
FIG = W / "figures"; FIG.mkdir(exist_ok=True)

WINDOWS = pgz.grid_windows(0.5)
TRAIN_ROWS = pf.read_yolo_labels(pf.label_dir(DATA, "train"))
PRIOR = pgz.window_prior(TRAIN_ROWS, WINDOWS)
PERSP = pr.PerspectivePrior(TRAIN_ROWS)
GATE_EDGES = sp.gate_edges(TRAIN_ROWS, PERSP, GATE_BINS)
print("road prior: share of the small training boxes inside each window (top row = top of the image):")
for r in PRIOR.reshape(3, 3):
    print("   " + "  ".join(f"{v:5.2f}" for v in r))
print("scale-bin edges: perspective z", np.round(GATE_EDGES["persp"], 3).tolist(),
      "| plain log area", np.round(GATE_EDGES["size"], 3).tolist())

def show_priors():
    rows = np.asarray(TRAIN_ROWS, float)
    la = np.log(np.clip(rows[:, 3] * rows[:, 4], 1e-8, None))
    z = PERSP.features(rows[:, 0].astype(int), rows[:, 1], rows[:, 2], la)[0]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    a = ax[0]
    a.grid(color=GRID, linewidth=0.8); a.set_axisbelow(True)
    names = {0: "crack", 1: "pothole"}
    for c, col in ((0, BLUE), (1, ORANGE)):
        if c not in PERSP.mu:
            continue
        side = 100 * np.sqrt(np.exp(PERSP.mu[c]))
        lo = 100 * np.sqrt(np.exp(PERSP.mu[c] - PERSP.sd[c]))
        hi = 100 * np.sqrt(np.exp(PERSP.mu[c] + PERSP.sd[c]))
        a.fill_between(PERSP.centers, lo, hi, color=col, alpha=0.15, linewidth=0)
        a.plot(PERSP.centers, side, color=col, linewidth=2, label=f"{names.get(c, c)} ({PERSP.n[c]} boxes)")
    a.set_yscale("log"); a.set_xlabel("box centre: image row (0 = top, 1 = bottom)")
    from matplotlib.ticker import FuncFormatter, NullFormatter
    a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}")); a.yaxis.set_minor_formatter(NullFormatter())
    a.set_ylabel("typical box side, % of the image side"); a.set_xlim(0, 1)
    a.set_title("Box size along the image row (mean ± 1 sd)", loc="left", color=INK)
    a.legend(frameon=False, loc="upper left")
    b = ax[1]
    b.grid(axis="y", color=GRID, linewidth=0.8); b.set_axisbelow(True)
    bins = np.linspace(-3.5, 3.5, 36)
    for c, col in ((0, BLUE), (1, ORANGE)):
        m = rows[:, 0] == c
        b.hist(z[m & np.isfinite(z)], bins=bins, color=col, alpha=0.6, label=names.get(c, c))
    for e in GATE_EDGES["persp"]:
        b.axvline(e, color=INK, linewidth=1.2, linestyle="--")
    b.set_xlabel("perspective-normalised size z (training boxes)"); b.set_ylabel("boxes")
    b.set_title("Scale bins: smaller than usual | usual | larger", loc="left", color=INK)
    b.legend(frameon=False)
    fig.tight_layout(); fig.savefig(FIG / "perspective_prior_and_bins.png", dpi=150, bbox_inches="tight"); plt.show()

show_priors()
(FIG / "priors.json").write_text(json.dumps({"road_prior": PRIOR.round(4).tolist(), "perspective": PERSP.summary(),
                                             "gate_edges": GATE_EDGES}, indent=1))
""")

md("""## 8. Plan

Members: `new` = not started; `partial` = continues from its last epoch; `trained` = done; `reused weights` = runs
another member's weights at its own image size. `cache` lists the cached predictions (`val`, `test`).""")
code(r"""
RUNS = W / "runs"
sync = yc.HubSync(api, CKPT_REPO, W, every_min=SYNC_MINUTES)
SRC = {"prism": yc.HubSync(api, PRISM_REPO, W / "_prism", every_min=1e9),
       "pgz": yc.HubSync(api, PGZ_REPO, W / "_pgz", every_min=1e9),
       "pf": yc.HubSync(api, PF_REPO, W / "_pf", every_min=1e9)}
ITEMS = {s: yc.split_items(DATA, s) for s in ("val", "test")}
SMALL_PX2 = 0.01 * float(np.median([it["W"] * it["H"] for it in ITEMS["test"]]))
SRUN = f"sparc_s{SEED}"          # the SPARC results live in runs/sparc_s0/eval/<setting>/

def run_of(member):
    return f"{member}_s{SEED}"

def weights_path(member):
    # best.pt of the member (or of the member whose weights it runs)
    return RUNS / run_of(MEMBERS[member].get("weights_of", member)) / "weights" / "best.pt"

def hub_has(path):
    return path in sync.files()

def plan_table():
    sync.files(refresh=True)
    for m, e in MEMBERS.items():
        run = run_of(m)
        st = "reused weights" if e.get("weights_of") else yc.run_status(run, RUNS / run, sync.files())
        cache = ",".join(s for s in ("val", "test")
                         if hub_has(f"{run}/eval/raw_{s}.npz") or (RUNS / run / "eval" / f"raw_{s}.npz").exists())
        how = (f"weights of {e['weights_of']}" if e.get("weights_of") else "reused" if e.get("reuse_only")
               else "reused or trained" if e.get("reuse") else "trained here")
        print(f"{m:9s} {e['model']:8s} {e['imgsz']:4d} px  batch {e.get('batch', '-')!s:>3s}  {how:20s} {st:14s} "
              f"cache: {cache or '-'}")
    n_set = sum(1 for f in sync.files() if f.startswith(f"{SRUN}/eval/") and f.endswith("/metrics.json"))
    print(f"SPARC: search {'done' if hub_has(f'{SRUN}/selection.json') else 'not done'}; {n_set} settings evaluated")

plan_table()
""")

md("""## 9. Members: reuse or train, then cache the predictions (GPU)

For each member:
1. Copy it from an earlier notebook's repo, if it was trained there with the same settings. Otherwise train it, or
   continue its training from the last saved epoch.
2. Run it once over validation and test. This one pass covers the whole image, the mirror image and all 9 windows.

Every setting is later replayed from this cache on the CPU. If time runs out, the cell stops with a message.
Everything is on Hugging Face, so run the notebook again.""")
code(r"""
CFG = dict(runs=str(RUNS), epochs=EPOCHS, workers=WORKERS, device=DEVICE, patience=PATIENCE, cache=CACHE,
           extra_train_args=EXTRA_TRAIN_ARGS, min_minutes=STOP_MARGIN_MIN)

def run_cfg(e):
    return {**CFG, "seed": SEED, "imgsz": e["imgsz"], "batch": e["batch"], "data": str(DATA),
            "cache": e.get("cache", CACHE)}

def ensure_info(run, member, e):
    info = RUNS / run / "run_info.json"
    if info.exists() or sync.download(f"{run}/run_info.json", info):
        return
    info.parent.mkdir(parents=True, exist_ok=True)
    info.write_text(json.dumps({"member": member, "seed": SEED, **e, "spec": MODELS[e["model"]]}, indent=1))
    sync.push(RUNS / run, run, ["run_info.json"], f"{run}: settings", block=True)

def raw_file(run, split, e):
    # the cached predictions of a run on a split, if present (local or on the hub) and made with these windows
    p = RUNS / run / "eval" / f"raw_{split}.npz"
    if not p.exists():
        sync.download(f"{run}/eval/raw_{split}.npz", p)
    if p.exists():
        try:
            r = pgz.load_raw(p)
            if (np.allclose(r["windows"], WINDOWS) and r["meta"].get("imgsz") == e["imgsz"] and r["meta"].get("flip")
                    and r["stems"] == [it["stem"] for it in ITEMS[split]]):
                return p
            print(f"{run}: the cached {split} predictions were made differently; making them again")
        except Exception as ex:
            print(f"{run}: cannot read the cached {split} predictions ({type(ex).__name__}); making them again")
        p.unlink()
    return None

def try_reuse(member, e):
    # copy a finished run (weights, and its cached predictions when present) from an earlier notebook's repo
    run = run_of(member)
    want = {"epochs": EPOCHS, "imgsz": e["imgsz"], "batch": e["batch"], "seed": SEED, "patience": PATIENCE}
    for ref in e.get("reuse", []):
        tag, src_exp = ref.split(":", 1)
        src = SRC[tag]
        src_run = f"{src_exp}_s{SEED}"
        if pf.import_compare_run(src, src_run, RUNS / run, want):
            got = [f"eval/raw_{s}.npz" for s in ("val", "test")
                   if src.download(f"{src_run}/eval/raw_{s}.npz", RUNS / run / "eval" / f"raw_{s}.npz")]
            sync.push(RUNS / run, run, list(yc.TRAIN_FILES) + ["train_done.json"] + got,
                      f"{run}: copied from {src.repo}/{src_run}", block=True)
            print(f"{member}: copied from {src.repo}/{src_run}" + (" with its cached predictions" if got else ""))
            return True
    return False

def cache_run(member):
    from ultralytics import YOLO
    run, e = run_of(member), MEMBERS[member]
    best = weights_path(member)
    model = None
    for split in ("val", "test"):
        if raw_file(run, split, e):
            continue
        need_time(f"caching the {split} predictions of {run}")
        model = model or YOLO(str(best))
        print(f"{run}: caching predictions on {split} at {e['imgsz']} px "
              f"(whole image, mirror image and {len(WINDOWS)} windows)")
        raw = pgz.predict_raw(model, ITEMS[split], e["imgsz"], DEVICE, WINDOWS, flip=True, border=INFER["border"])
        pgz.save_raw(raw, RUNS / run / "eval" / f"raw_{split}.npz")
        sync.push(RUNS / run, run, [f"eval/raw_{split}.npz"], f"{run}: {split} predictions cached", block=True)
    cost = RUNS / run / "eval" / "cost.json"
    if not cost.exists() and not sync.download(f"{run}/eval/cost.json", cost):
        cost.parent.mkdir(parents=True, exist_ok=True)
        cost.write_text(json.dumps(pgz.model_cost(best, e["imgsz"]), indent=1))
        sync.push(RUNS / run, run, ["eval/cost.json"], f"{run}: cost", block=True)
    del model

ACTIVE, FINISHED = [], True
for member, e in MEMBERS.items():
    run = run_of(member)
    try:
        if e.get("weights_of"):
            if e["weights_of"] not in ACTIVE:
                print(f"{member}: needs {e['weights_of']}, which is not ready; left out for now")
                continue
            ensure_info(run, member, e)
            cache_run(member)
            ACTIVE.append(member)
            print(f"{member}: ready ({e['weights_of']}'s weights at {e['imgsz']} px)")
            continue
        status = yc.run_status(run, RUNS / run, sync.files())
        if status == "new" and e.get("reuse") and try_reuse(member, e):
            status = "trained"
        if status == "new" and e.get("reuse_only"):
            print(f"{member}: no finished copy with the same settings in {', '.join(e['reuse'])}; left out "
                  "(this member is only reused, never trained here)")
            continue
        ensure_info(run, member, e)
        yc.fetch_run(sync, run, RUNS / run, status)
        if status in ("new", "partial"):
            yc.train_run(run, MODELS[e["model"]], run_cfg(e), sync, deadline=DEADLINE)
        cache_run(member)
        ACTIVE.append(member)
        print(f"{member}: ready")
    except yc.SessionLimit as ex:
        FINISHED = False
        print(f"\nSTOPPED: {ex}\nEverything so far is saved on Hugging Face ({CKPT_REPO}). "
              "Run the notebook again (Save & Run All) to continue from here.")
        break
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
sync.wait()
print("\nALL MEMBERS READY:" if FINISHED else "\nNOT FINISHED YET (run the notebook again); ready so far:", ACTIVE)
""")

md("""## 10. Single models (the PGZ code)

Each member alone, in two ways: `glance` (one pass) and `pgz` (zoom + flip, the setting the PGZ notebook chose on
validation). These answer three questions on their own: does training at 1024 px help (`hr_1024` vs `base_736`), is
it only the larger input (`up_1024`: the same weights as `base_736`, run at 1024 px), and is another family better or
worse (`v11_736`)?

All metrics are pycocotools in **original image pixels**: AP50, AP75, AP50-95 and AR; per class; small / medium /
large, by COCO area and by share of the image. Precision, recall and F1 are at the confidence that maximises F1 **on
validation**. The time per image covers the whole pipeline at batch 1 (GPU FP16, CPU FP32).""")
code(r"""
import pandas as pd
from IPython.display import display

RAWS = {}

def raws_of(member):
    if member not in RAWS:
        RAWS[member] = {s: pgz.load_raw(raw_file(run_of(member), s, MEMBERS[member])) for s in ("val", "test")}
    return RAWS[member]

def names_of(member):
    from ultralytics import YOLO
    return {int(k): v for k, v in YOLO(str(weights_path(member))).names.items()}

def cost_of(member):
    return json.loads((RUNS / run_of(member) / "eval" / "cost.json").read_text())

def pgz_setting():
    if PGZ_SETTING != "auto":
        return pgz.infer_cfg({**INFER, "policy": "pgz", **PGZ_SETTING})
    p = W / "_pgz" / "selection" / "selection.json"
    if p.exists() or SRC["pgz"].download("selection/selection.json", p):
        s = json.loads(p.read_text())
        print("zoom setting chosen on validation by the PGZ notebook:", pgz.describe(s["proposed"]))
        return pgz.infer_cfg({**s["proposed"], **INFER})
    print("the PGZ notebook's choice was not found; using K=2, w_zoom=1, flip (its choice on validation)")
    return pgz.infer_cfg({**INFER, "policy": "pgz", "K": 2, "w_zoom": 1.0, "flip": True})

def eval_single(member, sname, cfg):
    run, e = run_of(member), MEMBERS[member]
    ev = RUNS / run / "eval"
    mp = ev / sname / "metrics.json"
    if not mp.exists():
        sync.download(f"{run}/eval/{sname}/metrics.json", mp)
    if not (mp.exists() and json.loads(mp.read_text()).get("config_key") == pgz.cfg_key(cfg)):
        need_time(f"evaluating {run} with {sname}", 10)
        pgz.evaluate_config(run, sname, cfg, ITEMS, raws_of(member), PRIOR, NAMES, ev / sname)
        sync.push(RUNS / run, run, [f"eval/{sname}/*"], f"{run}: {sname} evaluated", block=True)
    sp_file = ev / sname / "speed.json"
    if not sp_file.exists():
        sync.download(f"{run}/eval/{sname}/speed.json", sp_file)
    if not (sp_file.exists() and json.loads(sp_file.read_text()).get("config_key") == pgz.cfg_key(cfg)):
        need_time(f"timing {run} with {sname}", 10)
        files = [it["file"] for it in ITEMS["test"]]
        best = weights_path(member)
        speed = {"config_key": pgz.cfg_key(cfg)}
        if torch.cuda.is_available() and DEVICE != "cpu" and LATENCY_GPU_IMAGES:
            speed["gpu"] = pgz.pipeline_latency(best, files, e["imgsz"], WINDOWS, PRIOR, cfg, DEVICE, True,
                                                LATENCY_GPU_IMAGES)
        if LATENCY_CPU_IMAGES:
            speed["cpu"] = pgz.pipeline_latency(best, files, e["imgsz"], WINDOWS, PRIOR, cfg, "cpu", False,
                                                LATENCY_CPU_IMAGES, warmup=3)
        sp_file.write_text(json.dumps(speed, indent=1))
        sync.push(RUNS / run, run, [f"eval/{sname}/speed.json"], f"{run}: {sname} timed", block=True)

NAMES, SINGLE = None, None
if ACTIVE:
    NAMES = names_of(ACTIVE[0])
    PGZ_CFG = pgz_setting()
    SINGLE = {"glance": pgz.infer_cfg({**INFER, "policy": "none", "flip": False}), "pgz": PGZ_CFG}
    try:
        for member in ACTIVE:
            for sname, cfg in SINGLE.items():
                eval_single(member, sname, cfg)
            print(f"{member}: single-model settings evaluated")
    except yc.SessionLimit as ex:
        FINISHED = False
        print(f"\nSTOPPED: {ex}\nRun the notebook again to continue.")
    sync.wait()
""")

md("""## 11. SPARC: choose the setting on VALIDATION (CPU)

1. Every subset of the ready members × views, with **uniform** fusion (PRISM's plain fusion), on validation.
2. The routed fusion for the best `ROUTE_TOP` of them. Its validation numbers are **out-of-fold**: each image is
   scored by weights fitted without it.
3. The best setting by mean(AP50, AP50 small) becomes **`sparc`**; the best with at most `LITE_GFLOPS` GFLOPs per
   image becomes **`sparc_lite`**. The ablations change one part of `sparc` at a time.

The test split is not used here. The search saves itself as it goes, so a stopped search continues next time.""")
code(r"""
SEL = RUNS / SRUN / "selection.json"
PART = RUNS / SRUN / "selection_partial.json"
DCACHE = {}
SSETTINGS, ALIAS = None, {}

def data_for(cfg, split):
    # clusters of a split for a setting (shared by the settings that differ only in the fusion)
    k = (sp.cluster_key(cfg), split)
    if k not in DCACHE:
        while len(DCACHE) >= 16:
            DCACHE.pop(next(iter(DCACHE)))
        print(f"building {split} clusters: {' + '.join(cfg['members'])}, views {cfg['views']}")
        DCACHE[k] = sp.build_split([raws_of(m)[split] for m in cfg["members"]], WINDOWS, PRIOR, PERSP, cfg,
                                   ITEMS[split], NAMES, log=print)
    return DCACHE[k]

def gflops():
    return {m: cost_of(m)["GFLOPs_per_pass"] for m in ACTIVE}

def search_key(members):
    return hashlib.sha1(json.dumps([SEARCH, SPARC, INFER, PGZ_CFG, SEED, GATE_EDGES, LITE_GFLOPS,
                                    {m: MEMBERS[m] for m in members}], sort_keys=True, default=str)
                        .encode()).hexdigest()[:10]

def base_cfg():
    return {**INFER, "K": PGZ_CFG["K"], "w_zoom": PGZ_CFG["w_zoom"], **SPARC, "gate_edges": GATE_EDGES, "seed": SEED}

def ablations(P, rows, members):
    # the settings evaluated on test: sparc, sparc_lite and one change of sparc at a time
    c = lambda **kw: sp.sparc_cfg({**P, **kw})
    S = {"sparc": P}
    lite = [r for r in rows.values() if r["GFLOPs/img"] <= LITE_GFLOPS]
    if lite:
        S["sparc_lite"] = sp.sparc_cfg(max(lite, key=lambda r: r["score"])["cfg"])
    for f in ("uniform", "persp", "size", "global"):
        S[f"sparc_{f}"] = c(fusion=f)
    if P["views"] == "pgz":
        S["sparc_no_zoom"] = c(views="flip")
    if len(P["members"]) > 1:
        for m in P["members"]:
            if MEMBERS[m].get("role") == "specialist":
                S[f"sparc_no_{m}"] = c(members=[x for x in P["members"] if x != m])
        singles = [r for r in rows.values() if "+" not in r["members"] and r["views"] == P["views"]
                   and r["fusion"] == "uniform"]
        if singles:
            S["sparc_single"] = c(members=max(singles, key=lambda r: r["score"])["cfg"]["members"])
    if {"s_736", "pgz_n"} <= set(members):
        S["prism_prev"] = sp.sparc_cfg({**base_cfg(), "members": ["s_736", "pgz_n"], "views": "flip",
                                        "fusion": "uniform"})
    if {"base_736", "s_736", "pgz_n"} <= set(members):
        S["prism_best_val"] = sp.sparc_cfg({**base_cfg(), "members": ["base_736", "s_736", "pgz_n"], "views": "pgz",
                                            "fusion": "uniform"})
    keep, alias = {}, {}
    for name, cfg in S.items():     # one entry per distinct setting; the other names point to it
        k = sp.cfg_key(cfg)
        first = next((n for n, x in keep.items() if sp.cfg_key(x) == k), None)
        if first is None:
            keep[name] = cfg
        alias[name] = first or name
    return keep, alias

def choose_sparc(members):
    key = search_key(members)
    if not SEL.exists():
        sync.download(f"{SRUN}/selection.json", SEL)
    if SEL.exists():
        s = json.loads(SEL.read_text())
        if s.get("key") == key:
            return s
        print("the members or the search settings changed; searching again")
    rows = {}
    if not PART.exists():
        sync.download(f"{SRUN}/selection_partial.json", PART)
    if PART.exists():
        p = json.loads(PART.read_text())
        if p.get("key") == key:
            rows = p["rows"]
            print(f"continuing the search: {len(rows)} settings already scored")
    gfl = gflops()
    def score(cfg):
        k = sp.cfg_key(cfg)
        if k not in rows:
            need_time("the SPARC search on validation", 10)
            D = data_for(cfg, "val")
            out = sp.run_setting(cfg, D)
            q = pgz.quick_scores(ITEMS["val"], out["preds_val"], NAMES, SMALL_PX2)
            cost = pr.cost_of(cfg, D["windows_per_image"], gfl)
            rows[k] = {"setting": sp.describe(cfg), "members": "+".join(cfg["members"]), "views": cfg["views"],
                       "fusion": cfg["fusion"], "val AP50": q["AP50"], "val AP50 small": q["AP50_small"],
                       "score": pgz.selection_score(q), "passes/img": cost["passes_per_image"],
                       "GFLOPs/img": cost["GFLOPs_per_image"], "cfg": cfg}
            PART.parent.mkdir(parents=True, exist_ok=True)
            PART.write_text(json.dumps({"key": key, "rows": rows}, indent=1, default=float))
            sync.maybe_push(RUNS / SRUN, SRUN, ["selection_partial.json"], "SPARC search: partial")
            print(f"  {rows[k]['setting']:78s} val AP50 {q['AP50']:.4f}  small {q['AP50_small']:.4f}")
        return rows[k]
    t0 = time.time()
    for cfg in sp.grid(members, SEARCH["views"], ["uniform"], base_cfg()):
        score(cfg)
    uni = sorted((r for r in rows.values() if r["fusion"] == "uniform"), key=lambda r: -r["score"])
    for r in uni[:SEARCH["route_top"]]:
        for f in SEARCH["fusions"]:
            score(sp.sparc_cfg({**r["cfg"], "fusion": f}))
    best = max(rows.values(), key=lambda r: r["score"])
    P = sp.sparc_cfg(best["cfg"])
    settings, alias = ablations(P, rows, members)
    s = {"key": key, "chosen_on": "validation (routing weights out-of-fold)",
         "score": "mean of val AP50 and val AP50 small", "members": members, "proposed": P, "settings": settings,
         "alias": alias, "names": NAMES, "seconds": round(time.time() - t0),
         "table": [{k: v for k, v in r.items() if k != "cfg"} for r in rows.values()]}
    SEL.write_text(json.dumps(s, indent=1, default=float))
    sync.push(RUNS / SRUN, SRUN, ["selection.json", "selection_partial.json"], "SPARC setting chosen on validation",
              block=True)
    return s

if FINISHED and ACTIVE:
    try:
        S_ = choose_sparc(ACTIVE)
        SSETTINGS, ALIAS = S_["settings"], S_["alias"]
        tab = pd.DataFrame(S_["table"]).sort_values("score", ascending=False)
        display(tab.drop(columns=["setting"]).round(4).reset_index(drop=True).head(25))
        print("\nSPARC setting (chosen on validation):", sp.describe(S_["proposed"]))
        print("evaluated on test next:", ", ".join(SSETTINGS))
    except yc.SessionLimit as ex:
        FINISHED = False
        print(f"\nSTOPPED: {ex}\nThe search so far is saved. Run the notebook again to continue.")
    sync.wait()
else:
    print("the members are not all ready yet (see above); run the notebook again")
""")

md("""## 12. SPARC: evaluate on validation (out-of-fold) and test, and time the pipeline

Each setting: the routing weights are fitted on the **whole** validation split and score the **test** split; the
validation numbers are the out-of-fold ones. The fitted weights are saved next to the metrics (`router.json`).
The time per image covers every pass of every member, the window choice, the clustering and the routing.""")
code(r"""
def sparc_models(cfg):
    from ultralytics import YOLO
    return [YOLO(str(weights_path(m))) for m in cfg["members"]]

def evaluate_sparc():
    ev = RUNS / SRUN / "eval"
    gfl = gflops()
    for sname, cfg in SSETTINGS.items():
        mp = ev / sname / "metrics.json"
        if not mp.exists():
            sync.download(f"{SRUN}/eval/{sname}/metrics.json", mp)
        if not (mp.exists() and json.loads(mp.read_text()).get("config_key") == sp.cfg_key(cfg)):
            need_time(f"evaluating SPARC {sname}", 15)
            Dv, Dt = data_for(cfg, "val"), data_for(cfg, "test")
            out = sp.run_setting(cfg, Dv, Dt)
            stats = {**pr.cost_of(cfg, Dt["windows_per_image"], gfl), "windows_per_image": Dt["windows_per_image"],
                     "share_zoomed": Dt["share_zoomed"]}
            sp.evaluate_preds(SRUN, sname, cfg, {"val": out["preds_val"], "test": out["preds_test"]}, ITEMS, NAMES,
                              ev / sname, stats, out["router"])
            sync.push(RUNS / SRUN, SRUN, [f"eval/{sname}/*"], f"SPARC {sname} evaluated", block=True)
        if sname in {ALIAS.get(n, n) for n in SPEED_SPARC}:
            sp_file = ev / sname / "speed.json"
            if not sp_file.exists():
                sync.download(f"{SRUN}/eval/{sname}/speed.json", sp_file)
            if not (sp_file.exists() and json.loads(sp_file.read_text()).get("config_key") == sp.cfg_key(cfg)):
                need_time(f"timing SPARC {sname}", 15)
                router = json.loads((ev / sname / "router.json").read_text())
                files = [it["file"] for it in ITEMS["test"]]
                imgsz = [MEMBERS[m]["imgsz"] for m in cfg["members"]]
                speed, det = {"config_key": sp.cfg_key(cfg)}, None
                if torch.cuda.is_available() and DEVICE != "cpu" and LATENCY_GPU_IMAGES:
                    det = sp.SPARCDetector(sparc_models(cfg), imgsz, WINDOWS, PRIOR, PERSP, cfg, router,
                                           device=DEVICE, half=True)
                    speed["gpu"] = pr.pipeline_latency(det, files, LATENCY_GPU_IMAGES)
                if LATENCY_CPU_IMAGES:
                    det = sp.SPARCDetector(sparc_models(cfg), imgsz, WINDOWS, PRIOR, PERSP, cfg, router,
                                           device="cpu", half=False)
                    speed["cpu"] = pr.pipeline_latency(det, files, LATENCY_CPU_IMAGES, warmup=3)
                sp_file.write_text(json.dumps(speed, indent=1))
                sync.push(RUNS / SRUN, SRUN, [f"eval/{sname}/speed.json"], f"SPARC {sname} timed", block=True)
                del det
                gc.collect()
        print(f"SPARC {sname}: done")

if SSETTINGS is None:
    print("the SPARC setting is not chosen yet (see above); run the notebook again")
else:
    try:
        evaluate_sparc()
    except yc.SessionLimit as ex:
        FINISHED = False
        print(f"\nSTOPPED: {ex}\nEverything so far is saved on Hugging Face. Run the notebook again to continue.")
    sync.wait()
""")

md("""## 13. Results

* **Table 1**: every single model (`glance`, `pgz`) and every SPARC setting, on the test split.
* **Table 2**: the paired bootstrap. It gives the gain of one row over another on the same test images, with its 95 %
  interval. A gain is real when the whole interval is above zero.
* **Table 3**: the routing weights fitted on validation (which member counts how much, per scale bin).
* Charts and example images.

Everything is saved in `/kaggle/working/results` and on Hugging Face under `results/`.""")
code(r"""
def load_json(run, rel):
    p = RUNS / run / rel
    if not p.exists():
        sync.download(f"{run}/{rel}", p)
    return json.loads(p.read_text()) if p.exists() else None

def load_metrics():
    rows, M = [], {}
    for member in ACTIVE:
        run = run_of(member)
        cost = load_json(run, "eval/cost.json")
        for sname in (SINGLE or {}):
            m = load_json(run, f"eval/{sname}/metrics.json")
            if m:
                M[(member, sname)] = m
                rows.append(pgz.summary_row(m, load_json(run, f"eval/{sname}/speed.json"), cost))
    for sname, cfg in (SSETTINGS or {}).items():
        m = load_json(SRUN, f"eval/{sname}/metrics.json")
        if m:
            M[("sparc", sname)] = m
            used = {MEMBERS[x].get("weights_of", x) for x in cfg["members"]}
            p = sum((load_json(run_of(x), "eval/cost.json") or {}).get("params_M", 0) for x in used)
            rows.append(pr.summary_row(m, load_json(SRUN, f"eval/{sname}/speed.json"), p))
    df = pd.DataFrame(rows)
    if not df.empty:
        df["fusion"] = [M.get(("sparc", s), {}).get("config", {}).get("fusion", "-") if e == "sparc" else "-"
                        for e, s in zip(df["experiment"], df["setting"])]
    return df, M

def key_of(member, sname):
    # the evaluated entry holding a setting (several names can point to one setting)
    return ("sparc", ALIAS.get(sname, sname)) if member == "sparc" else (member, sname)

def preds_of(key):
    member, sname = key
    run = SRUN if member == "sparc" else run_of(member)
    p = RUNS / run / "eval" / sname / "preds_test.json.gz"
    if not p.exists():
        sync.download(f"{run}/eval/{sname}/preds_test.json.gz", p)
    return pf.load_preds(p) if p.exists() else None

def as_array(P):
    return np.array([[c, s, *b] for c, s, b in P], np.float32).reshape(-1, 6)

def results():
    df, M = load_metrics()
    if df.empty:
        print("nothing is evaluated yet")
        return
    OUT = W / "results"; OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / "results_all_columns.csv", index=False)
    COLS = {"experiment": "model", "setting": "setting", "fusion": "fusion", "passes_per_image": "passes/img",
            "GFLOPs_per_image": "GFLOPs/img", "params_M": "params (M)", "gpu_ms": "GPU ms/img", "cpu_ms": "CPU ms/img",
            "val_AP50": "val AP50", "val_AP50_rel_small": "val AP50 small", "AP50": "test AP50", "AP75": "test AP75",
            "AP50_95": "test AP50-95", "AP50_crack": "AP50 crack", "AP50_pothole": "AP50 pothole",
            "AP50_rel_small": "AP50 small (<1%)", "AP_rel_small": "AP small (<1%)", "AP_coco_small": "AP small (COCO)",
            "AR100_rel_small": "AR100 small", "P@conf": "P", "R@conf": "R", "F1@conf": "F1",
            "detected_relative_small": "small found @conf"}
    order = {k: i for i, k in enumerate(list(ACTIVE) + ["sparc"])}
    sorder = {k: i for i, k in enumerate(list(SINGLE or {}) + list(SSETTINGS or {}))}
    df["_o"] = df["experiment"].map(order) * 100 + df["setting"].map(sorder)
    table = df[[c for c in COLS if c in df] + ["_o"]].sort_values("_o").drop(columns="_o")
    table = table.rename(columns=COLS).round(3).reset_index(drop=True)
    table.to_csv(OUT / "table1_all_settings.csv", index=False)
    print("Table 1: test split, original image pixels (val columns: validation; routed fusion: out-of-fold)")
    display(table)
    if ALIAS:
        same = {n: k for n, k in ALIAS.items() if n != k}
        if same:
            print("same setting under two names:", ", ".join(f"{n} = {k}" for n, k in same.items()))

    PAIRS = [(("base_736", "glance"), ("sparc", "sparc"), "SPARC-YOLO vs baseline (YOLO26n, one pass)"),
             (("base_736", "pgz"), ("sparc", "sparc"), "SPARC-YOLO vs best single model (YOLO26n + zoom + flip)"),
             (("sparc", "prism_prev"), ("sparc", "sparc"), "SPARC-YOLO vs PRISM's best on test (2 members, fusion)"),
             (("sparc", "prism_best_val"), ("sparc", "sparc"), "SPARC-YOLO vs PRISM's best on validation (3 members)"),
             (("base_736", "pgz"), ("sparc", "sparc_lite"), "SPARC-lite vs best single model (YOLO26n + zoom + flip)"),
             (("base_736", "glance"), ("hr_1024", "glance"), "training at 1024 px vs 736 px (one pass)"),
             (("up_1024", "glance"), ("hr_1024", "glance"), "training at 1024 px vs only running at 1024 px"),
             (("base_736", "glance"), ("up_1024", "glance"), "running the 736 px model at 1024 px"),
             (("base_736", "glance"), ("v11_736", "glance"), "YOLO11n vs YOLO26n (one pass)"),
             (("sparc", "sparc_uniform"), ("sparc", "sparc_persp"), "perspective-routed vs uniform fusion"),
             (("sparc", "sparc_size"), ("sparc", "sparc_persp"), "routing by perspective-normalised vs plain size"),
             (("sparc", "sparc_global"), ("sparc", "sparc_persp"), "routing by size bin vs one weight per member"),
             (("sparc", "sparc_no_zoom"), ("sparc", "sparc"), "zoom views"),
             (("sparc", "sparc_single"), ("sparc", "sparc"), "committee vs the best single member")]
    PAIRS += [(("sparc", f"sparc_no_{m}"), ("sparc", "sparc"), f"the {m} member") for m in MEMBERS
              if MEMBERS[m].get("role") == "specialist"]
    todo = {}   # one test per pair of evaluated settings; a pair asked twice (same setting, two names) gets both labels
    for a, b, what in PAIRS:
        a, b = key_of(*a), key_of(*b)
        if a in M and b in M and a != b:
            todo.setdefault((a, b), []).append(what)
    boot = []
    for (a, b), whats in todo.items():
        what = " = ".join(whats)
        r = pf.paired_bootstrap(ITEMS["test"], preds_of(a), preds_of(b), NAMES, SMALL_PX2, n=BOOTSTRAP, seed=SEED)
        for tag, v in r.items():
            boot.append({"comparison": what, "A": " ".join(a), "B": " ".join(b),
                         "metric": "test AP50" + (" small (<1%)" if "small" in tag else ""),
                         "A value": round(v["A"], 4), "B value": round(v["B"], 4), "gain B-A": round(v["diff"], 4),
                         "95% interval": f"[{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]",
                         "real gain?": "yes" if v["ci95"][0] > 0 else ("worse" if v["ci95"][1] < 0 else "not shown")})
    if boot:
        bt = pd.DataFrame(boot)
        bt.to_csv(OUT / "table2_bootstrap.csv", index=False)
        print("\nTable 2: paired bootstrap on the test images")
        display(bt)

    # Table 3 and a chart: the routing weights fitted on validation
    rk = key_of("sparc", "sparc_persp")
    router = load_json(SRUN, f"eval/{rk[1]}/router.json") if rk in M else None
    if router and router.get("fusion") != "uniform":
        rt = pd.DataFrame(sp.router_table(router)).pivot(index="member", columns="bin", values="weight")
        rt = rt[[c for c in ("smaller than usual", "usual", "larger than usual", "all") if c in rt.columns]]
        rt.to_csv(OUT / "table3_routing_weights.csv")
        print(f"\nTable 3: routing weights of {rk[1]} (fitted on all of validation; weight 0 = not used in that bin)")
        display(rt)
        wm = rt.drop(index="(exponent gamma)", errors="ignore")
        fig, ax = plt.subplots(figsize=(2.2 * wm.shape[1] + 3, 0.6 * wm.shape[0] + 1.8))
        im = ax.imshow(wm.values.astype(float), cmap="Blues", vmin=0, vmax=max(1.0, float(wm.values.max())),
                       aspect="auto")
        ax.set_xticks(range(wm.shape[1])); ax.set_xticklabels([c.replace(" than", "\nthan") for c in wm.columns])
        ax.set_yticks(range(wm.shape[0])); ax.set_yticklabels(wm.index)
        for i in range(wm.shape[0]):
            for j in range(wm.shape[1]):
                v = float(wm.values[i, j])
                ax.text(j, i, f"{v:g}", ha="center", va="center", color="white" if v > 1.5 else INK, fontsize=9)
        ax.set_title("Member weight per scale bin (fitted on validation)", loc="left", color=INK)
        plt.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout(); fig.savefig(OUT / "chart_routing_weights.png", dpi=150, bbox_inches="tight"); plt.show()

    # chart: AP50 overall and on small damage
    d = df.sort_values("_o")
    labels = [f"{a}\n{b}" for a, b in zip(d["experiment"], d["setting"])]
    x = np.arange(len(d)); h = 0.38
    fig, ax = plt.subplots(figsize=(max(8, 0.8 * len(d) + 2), 4.4))
    ax.grid(axis="y", color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    ax.bar(x - h / 2 - 0.01, d["AP50"], h, color=BLUE, label="all objects")
    ax.bar(x + h / 2 + 0.01, d["AP50_rel_small"], h, color=ORANGE, label="small damage (under 1% of the image)")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7, rotation=45, ha="right")
    ax.set_ylabel("test AP50"); ax.set_title("AP50 overall and on small damage", color=INK, loc="left")
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / "chart_ap50.png", dpi=150, bbox_inches="tight"); plt.show()

    # chart: accuracy against compute
    if "GFLOPs_per_image" in d:
        fig, ax = plt.subplots(figsize=(7.5, 4.4))
        ax.grid(color=GRID, linewidth=0.8); ax.set_axisbelow(True)
        for _, r in d.iterrows():
            col = ORANGE if r["experiment"] == "sparc" else BLUE
            ax.scatter(r["GFLOPs_per_image"], r["AP50"], s=64, color=col, edgecolor="white", linewidth=2, zorder=3)
            ax.annotate(f"{r['experiment']} {r['setting']}", (r["GFLOPs_per_image"], r["AP50"]), xytext=(6, 4),
                        textcoords="offset points", color=INK, fontsize=7)
        ax.set_xscale("log"); ax.margins(x=0.25, y=0.15)
        ax.set_xlabel("GFLOPs per image (all passes, log scale)"); ax.set_ylabel("test AP50")
        ax.set_title("Accuracy against compute (orange = SPARC settings)", color=INK, loc="left")
        fig.tight_layout(); fig.savefig(OUT / "chart_ap50_vs_gflops.png", dpi=150, bbox_inches="tight"); plt.show()

    # examples: test images where SPARC finds more small damage than the plain baseline
    A, B = ("base_736", "glance"), ("sparc", "sparc")
    if A in M and B in M:
        pa, pb = preds_of(A), preds_of(B)
        ca, cb = M[A]["conf_threshold"]["value"], M[B]["conf_threshold"]["value"]
        cands = []
        for it in ITEMS["test"]:
            small = [b for b in it["boxes"] if (b[3] - b[1]) * (b[4] - b[2]) < SMALL_PX2]
            if not small:
                continue
            da, db = as_array(pa.get(it["stem"], [])), as_array(pb.get(it["stem"], []))
            def hits(dd, conf):
                dd = dd[dd[:, 1] >= conf]
                return sum(any(c == int(r[0]) and yc._iou(bx, r[2:6]) >= 0.5 for r in dd) for c, *bx in small)
            cands.append((hits(db, cb) - hits(da, ca), len(small), it, da, db))
        cands.sort(key=lambda t: (-t[0], -t[1]))
        panels = [pgz.draw_example(cv2.imread(it["file"]), it["boxes"], da, db, [], ca, cb)
                  for _, _, it, da, db in cands[:3]]
        if panels:
            pic = np.vstack([np.vstack([p, np.full((12, p.shape[1], 3), 255, np.uint8)]) for p in panels])
            cv2.imwrite(str(OUT / "examples_baseline_vs_sparc.jpg"), pic)
            plt.figure(figsize=(12, 6 * len(panels))); plt.imshow(cv2.cvtColor(pic, cv2.COLOR_BGR2RGB)); plt.axis("off")
            plt.title("left: baseline YOLO26n (one pass)   right: SPARC-YOLO; green = ground truth, blue = crack, "
                      "orange = pothole (each at its F1-best confidence from validation)", loc="left", fontsize=9)
            plt.show()

    try:
        (OUT / "table1_all_settings.md").write_text(table.to_markdown(index=False))
    except ImportError:
        (OUT / "table1_all_settings.md").write_text(table.to_string(index=False))
    for f in FIG.glob("*"):
        shutil.copy2(f, OUT / f.name)
    if SEL.exists():
        shutil.copy2(SEL, OUT / "sparc_selection.json")
    sync.push(OUT, "results", ["*"], "results tables and charts", block=True)
    print("saved in", OUT, "and on Hugging Face:", CKPT_REPO + "/results")

if ACTIVE:
    results()
print("\nALL DONE" if FINISHED and SSETTINGS is not None else "\nNOT FINISHED YET: run the notebook again to continue")
""")

md(r"""
## 14. Reading the results and writing them up

* **Main claim:** Table 2, "SPARC-YOLO vs baseline", "vs best single model" and "vs PRISM's best". Look at **AP50
  small** (the aim) and at **AP50 / AP50-95 overall**: SPARC must not lose on large damage.
* **Where the gain comes from** (Table 2): training at 1024 px (`hr_1024` vs `base_736` and vs `up_1024`); another
  family (`v11_736`); each specialist removed; routing vs uniform fusion; perspective-normalised vs plain size; zoom
  views; committee vs one member. Report every ablation, also the ones that did not help.
* **Table 3** is the interpretable part: if the high-resolution member gets more weight in the "smaller than usual"
  bin and less in the "larger than usual" bin, say so; if not, say that too.
* **Cost:** report passes, GFLOPs and GPU ms per image next to the accuracy, always. `sparc_lite` is the cheap variant.
* **Protocol, to state in the paper:**
  * the detectors are trained on the training split only; best weights chosen on validation by Ultralytics;
  * the routing weights are fitted on validation, and their validation numbers are out-of-fold (5 folds by image);
  * the SPARC setting is chosen on validation (list the search, Section 11);
  * test is used once, for the tables.
* **For the final table:** run with three seeds, `SEED = 0`, `1`, `2`, one run per seed. Members of seeds 1 and 2 are
  then trained here, because the earlier notebooks trained only seed 0. Report mean (std).
* **Method section:** the five steps are in the header of `sparc_yolo.py`. Add the bin edges (Section 7), the grids
  (`SPARC` in the config), the members and their training settings (epochs, batch, image size, Ultralytics version).
* **Before you write "novel":** search once more, for example in Consensus:
  * "detector ensemble fusion weights depending on object scale";
  * "mixture of experts object detection scale specialist high resolution";
  * "road damage detection ensemble perspective street view small cracks".

  If a paper already routes ensemble members by a perspective-normalised object size, cite it and narrow the claim to
  the road-damage setting and the evidence.
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}, "accelerator": "GPU"},
      "nbformat": 4, "nbformat_minor": 5}
out = HERE / "SPARC_YOLO_small_damage.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("wrote", out)

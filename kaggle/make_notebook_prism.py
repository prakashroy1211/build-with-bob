#!/usr/bin/env python3
"""Generate kaggle/PRISM_YOLO_small_damage.ipynb: PRISM-YOLO (perspective-aware re-scoring of integrated
multi-view detections) for small road damage in Indian street-view images, built on the lessons of the PF-YOLO and
PGZ-YOLO notebooks. Reuses their trained models and cached predictions, trains a larger member (YOLO26s, 736 px),
chooses the setting on validation, and reports general and small-object metrics in original image coordinates with
paired bootstrap tests. Resumable across Kaggle sessions, with checkpoints and every intermediate result on Hugging
Face.

Self-contained: the notebook carries scripts/yolo_compare.py, pf_yolo.py, pgz_yolo.py and prism_yolo.py. Re-run this
script after changing them.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
from nb_shared import HF_DOWNLOAD  # noqa: E402

TOOLS = {name: (REPO / "scripts" / name).read_text()
         for name in ("yolo_compare.py", "pf_yolo.py", "pgz_yolo.py", "prism_yolo.py")}
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})


md(r"""
# PRISM-YOLO: perspective-aware re-scoring of multi-view detections for small road damage in Indian street-view images

## 1. What the PGZ-YOLO notebook showed (YOLO26n, one seed, Kaggle T4)

All numbers are on the **test** split, in original image pixels (pycocotools). "Small" means under 1 % of the image
area (337 test boxes).

| model | inference | passes | GPU ms | test AP50 | AP50-95 | AP50 crack | AP50 pothole | AP50 small | AP small | F1 | small found |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base_736` (full images) | glance | 1 | 17 | 0.455 | 0.171 | 0.489 | 0.421 | 0.345 | 0.112 | 0.488 | 133 |
| `base_736` | **zoom + flip** | 4 | 46 | **0.480** | **0.185** | **0.516** | **0.445** | **0.366** | **0.119** | **0.494** | 131 |
| `pgz` (+ zoom crops) | glance | 1 | 17 | 0.417 | | 0.469 | 0.365 | 0.264 | 0.086 | 0.463 | 105 |
| `pgz` | zoom + flip | 4 | 46 | 0.444 | | 0.485 | 0.403 | 0.303 | 0.098 | 0.479 | 140 |
| `pgz` | all 9 windows | 11 | 78 | 0.443 | | 0.485 | 0.400 | 0.306 | 0.102 | 0.491 | 128 |

Paired bootstrap (gain, 95 % interval):
* **Zoom-aware training hurts:** −3.9 points AP50 [−7.1, −0.7]; −8.2 points small AP50 [−13.5, −2.8].
* **Zoom inference helps:** on the plain model +2.5 AP50 [+0.5, +4.4]; on the zoom-trained model +2.7 [+1.1, +4.3]
  and +4.0 small [+1.1, +7.0].
* **Flip test-time augmentation helps:** +1.6 AP50 [+0.5, +2.8], +2.2 small [+0.2, +4.2].
* **The guided windows equal all 9 windows** (difference 0.0) with 4 instead of 11 passes.

Lessons from all notebooks so far:
1. Native resolution (736 px) is better than 640 px.
2. A warp, a stride-4 head and training on zoom crops all **hurt**. Changing the detector's input or head did not
   pay off.
3. **Looking several times at the same image** (flip, zoom windows) **helps**, and most on a plain model trained on
   full images.
4. About 42 % of the missed small damage is found, with the right class and box, **but with a low score**. The score,
   not the box, is the bottleneck.
5. All nano models are within 1.5 points of each other, and **a larger model has not been tried**.
6. Note: the PF notebook gave the same `base_736` weights 0.447 AP50, against 0.455 here. The PF code ran NMS at IoU
   0.7, while PGZ and this notebook use the Ultralytics predict default of 0.5. The model and the images are the same.

## 2. PRISM-YOLO, the proposed method

```
                       ┌── member 1: YOLO26n 736 px ──┐   every member is trained on FULL images only
 image ── views ──────►├── member 2: YOLO26s 736 px ──┤   (lessons 1-2), each sees every view
  · whole image        └── (more members: optional) ──┘
  · mirror image                     │
  · K zoom windows, chosen ONCE from the members' fused glance
    (uncertain small detections + road prior, as in PGZ-YOLO)
                                     ▼
 INTEGRATE: cluster all boxes of all members and views (same class, IoU > 0.55 with the cluster's strongest box)
            per cluster: each source's best score and box, whether each source LOOKED at that place (coverage)
                                     ▼
 RE-SCORE:  a gradient-boosted tree model gives each cluster  P(true damage | features)
            agreement    score of every member in every view, coverage-aware mean, share of the sources that
                         looked and found it, spread of scores and boxes
            perspective  position; box size compared with the damage the TRAINING labels show at that image row
                         (far = small and high in the image); density of training damage at that place; road prior
            context      overlap with stronger boxes of the same class (duplicates, crack fragments) and of the
                         other class; number and strength of the image's detections
                                     ▼
 boxes with new scores, in the original image
```

* **Why it should help.** Lesson 4: the right boxes are often there, but ranked too low. PRISM gives every box more
  evidence than one score: a second detector, more views, and where the box sits in the street scene. A learnt
  second stage turns that evidence into a better score. Lessons 1–3: the detectors stay simple (full images, native
  resolution). The extra pixels come from the zoom views at inference, which is the part that helped.
* **Fitted on validation, tested on test.** The re-scorer is fitted on the validation split, with 5-fold
  cross-fitting by image, so every validation number is **out-of-fold**. The test split is scored by the model
  fitted on all of validation. Nothing is fitted or chosen on test.
* **Cost.** Each member costs 1 + 1 + K passes (glance, flip, zoom windows). The re-scorer costs well under 1 ms per
  image on the CPU. Every table reports passes, GFLOPs and measured time per image.

**Closest published work (cite it and say how PRISM differs).**
* Box fusion of ensembles and test-time augmentation: WBF (Solovyev et al., Image Vis. Comput. 2021). Probabilistic
  ensembling: ProbEn (Chen et al., ECCV 2022).
* Learnt re-scoring of detections: "Learning non-maximum suppression" (Hosang et al., CVPR 2017). Contextual
  rescoring for AP (Pato et al., CVPR 2020).
* Zoom-in and slicing for small objects: SAHI (ICIP 2022), Dynamic Zoom-in (CVPR 2018), ClusDet (ICCV 2019),
  ViCrop-Det (arXiv 2026).

PRISM differs from these in four ways:
* it **integrates several detectors and several views** with a coverage model (which view looked at which place);
* its **guided zoom windows** are shared by all members;
* its learnt re-scorer uses **street-view perspective features** taken from the training labels, together with
  **cross-view agreement**;
* it is **fitted out-of-fold on validation** and tested with paired bootstraps on Indian road images.

Search the literature once more before you write "first" (see Section 14).

## 3. What is run

| member | what | training |
|---|---|---|
| `base_736` | YOLO26n, 736 px, full images | **reused** from the PGZ (or PF) notebook, with its cached predictions |
| `s_736` | **YOLO26s**, 736 px, full images (lesson 5: capacity) | **trained here**, about 5–6 h on a T4 |
| `pgz_n` | the zoom-trained YOLO26n of the PGZ notebook | **reused** if found (a weaker but different member); never trained here |

1. **Single models**, with the PGZ code: `glance` (one pass) and `pgz` (zoom + flip, the setting PGZ chose on
   validation), for every member.
2. **PRISM search, on validation:** every subset of members × views (`flip`: glance + mirror; `pgz`: + zoom) ×
   (coverage-aware fusion, learnt re-scoring). The best learnt setting by mean(AP50, AP50 small) is **`prism`**, and
   then one more weight for small damage is tried.
3. **Ablations of `prism`**, every one on the same test images:

| setting | what changes |
|---|---|
| `prism_fusion` | no re-scorer: coverage-aware fusion of the same clusters |
| `prism_no_persp` | re-scorer without the perspective features |
| `prism_no_agree` | re-scorer without the per-member / per-view agreement features |
| `prism_no_context` | re-scorer without the context features |
| `prism_no_zoom` | no zoom windows (glance + mirror only) |
| `prism_all_windows` | all 9 windows instead of the guided ones |
| `prism_single` | the best single member with the same views and re-scorer |

4. **Paired bootstrap** (1000 resamples of the test images) for the main claims, **cost**, **time per image**
   (GPU FP16 and CPU), example images.

## 4. What to expect, honestly
**Scores of about 0.9 are not reachable on RDD2022 India with an honest protocol:**
* test images are never seen in training or in fitting;
* no image appears in more than one split;
* the metric is COCO-style AP in original pixels.

Crack boxes are ambiguous: two careful annotators draw them differently. The best result so far is 0.480 test AP50
and 0.366 AP50 on small damage. A realistic hope for PRISM is **a few more points on both**. That is a solid, honest
result if the bootstrap confirms it. If PRISM does not win, the tables show it, and the ablations tell you which part
failed. Papers that report about 0.9 on road damage usually report validation scores, precision at one threshold,
or data with copies across splits.

## 5. How to run
1. Settings: **Accelerator GPU** (T4 or P100), **Internet on**.
2. Add-ons → Secrets: **`HF_TOKEN`** (a Hugging Face token with **write** access), switched on for this notebook.
   It is the same token as for the earlier notebooks: it also reads their repos.
3. **Save Version → Save & Run All** (or **Run All** in an open session).

**Stopping and resuming.** Everything is saved to a private Hugging Face repo, `<your HF user>/rdd-india-prism-yolo`:
* the training checkpoint (`last.pt`), every `SYNC_MINUTES` and whenever training stops;
* the cached predictions;
* the validation search, even half-done;
* every evaluated setting.

Training stops by itself before the session limit. If the session is killed, at most `SYNC_MINUTES` of training is
lost. **Run the notebook again, in a new session or the same one, and it continues where it stopped.** Finished steps
are skipped, and a half-trained model continues from its last saved epoch.

**Time on a T4:**

| step | time |
|---|---|
| copying the reused members | a few minutes |
| `s_736` training | about 5–6 h |
| cached predictions | about 10 min |
| single-model evaluation | about 10 min |
| PRISM search on validation (CPU) | 15–30 min |
| PRISM evaluation and timing | about 30 min |

In total about 7 h: one run of the notebook, or two if Kaggle stops it.
""")

code(r"""
# ---------------- CONFIG ----------------
HF_DATASET = "aiswarya9302/RDD2022_India_2class_balance"   # the same 2-class data as before
DATA_ZIP   = "RDD2022_India_2class.zip"
PGZ_REPO   = "auto"   # the PGZ-YOLO notebook's repo (trained models + cached predictions); "auto" = <HF user>/rdd-india-pgz-yolo
PF_REPO    = "auto"   # the PF-YOLO notebook's repo (fallback for base_736);              "auto" = <HF user>/rdd-india-pf-yolo
CKPT_REPO  = "auto"   # this notebook's private repo;                                     "auto" = <HF user>/rdd-india-prism-yolo

MODELS = {"yolo26n": "yolo26n.pt", "yolo26s": "yolo26s.pt", "yolo26m": "yolo26m.pt"}

# the detectors ("members"), prepared one after another in this order. "reuse": where a finished copy may be taken
# from ("pgz:<run>" = PGZ_REPO, "pf:<run>" = PF_REPO), when it was trained with the same settings.
MEMBERS = {
    "base_736": {"model": "yolo26n", "imgsz": 736, "batch": 32, "reuse": ["pgz:base_736", "pf:base_736"]},
    "s_736":    {"model": "yolo26s", "imgsz": 736, "batch": 16},                            # NEW: trained here
    "pgz_n":    {"model": "yolo26n", "imgsz": 736, "batch": 32, "reuse": ["pgz:pgz"], "reuse_only": True},
    # larger or sharper members (each about 9-12 h on a T4); remove a # to add one:
    # "m_736":  {"model": "yolo26m", "imgsz": 736, "batch": 8},
    # "s_960":  {"model": "yolo26s", "imgsz": 960, "batch": 8},
}
SEED = 0

# inference: the zoom windows (as in PGZ-YOLO) and PRISM
INFER = {"lam": 0.5, "tau": 0.15, "cand_area": 0.02, "cand_min": 0.02, "cand_cap": 0.5, "zoom_max_area": 0.03,
         "fuse_iou": 0.55, "border": 0.01}
PGZ_SETTING = "auto"   # K, w_zoom and flip chosen on validation by the PGZ notebook; "auto" = read from PGZ_REPO
PRISM = {"max_clusters": 150, "folds": 5,
         "gbdt": {"max_iter": 200, "learning_rate": 0.06, "max_leaf_nodes": 31, "min_samples_leaf": 40,
                  "l2_regularization": 1.0}}
SEARCH = {"views": ["flip", "pgz"], "rescore": ["none", "gbdt"], "small_weight": [1.0, 2.0]}
SPEED_PRISM = ["prism", "prism_no_zoom", "prism_single"]   # PRISM settings whose time per image is measured

# training: the same recipe as the earlier notebooks (batch per member above)
EPOCHS, PATIENCE, WORKERS, CACHE = 100, 30, 4, "ram"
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
import ultralytics, torch, sklearn
print("ultralytics", ultralytics.__version__, "| torch", torch.__version__, "| scikit-learn", sklearn.__version__,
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
PGZ_REPO = f"{me['name']}/rdd-india-pgz-yolo" if PGZ_REPO == "auto" else PGZ_REPO
PF_REPO = f"{me['name']}/rdd-india-pf-yolo" if PF_REPO == "auto" else PF_REPO
CKPT_REPO = f"{me['name']}/rdd-india-prism-yolo" if CKPT_REPO == "auto" else CKPT_REPO
api.create_repo(CKPT_REPO, repo_type="model", private=True, exist_ok=True)
print("reusing from", PGZ_REPO, "and", PF_REPO, "| this notebook saves to the private repo", CKPT_REPO)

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
for sp in ("train", "val", "test"):
    print(f"{sp:5s} {len(list((DATA.parent / sp / 'images').glob('*'))):5d} images")
""")

md("""## 7. What the training labels say about the street scene

Both priors are computed from the **training** labels only. The oversampled `_aug` copies are left out, so every real
image counts once.
* **Road prior** (for choosing zoom windows, as in PGZ-YOLO): the share of the small training boxes that lie inside
  each of the 3 × 3 windows.
* **Perspective prior** (a re-scorer feature): per class, the typical box size along the image row, and where in the
  image damage is common.""")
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
print("road prior: share of the small training boxes inside each window (top row = top of the image):")
for r in PRIOR.reshape(3, 3):
    print("   " + "  ".join(f"{v:5.2f}" for v in r))

def show_priors():
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    a = ax[0]
    a.grid(color=GRID, linewidth=0.8); a.set_axisbelow(True)
    rows = np.asarray(TRAIN_ROWS, float)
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
    d = sum(np.exp(PERSP.dens_small[c]) for c in PERSP.dens_small)
    im = b.imshow(d / d.mean(), cmap="Blues", extent=(0, 1, 1, 0))
    b.set_xlabel("x"); b.set_ylabel("image row"); b.set_title("Where small damage is (density, 1 = uniform)",
                                                             loc="left", color=INK)
    plt.colorbar(im, ax=b, fraction=0.046)
    fig.tight_layout(); fig.savefig(FIG / "perspective_prior.png", dpi=150, bbox_inches="tight"); plt.show()

show_priors()
(FIG / "perspective_prior.json").write_text(json.dumps({"road_prior": PRIOR.round(4).tolist(),
                                                        "perspective": PERSP.summary()}, indent=1))
""")

md("""## 8. Plan

Members: `new` = not started; `partial` = continues from its last epoch; `trained` = done. `cache` lists the cached
predictions (`val`, `test`).""")
code(r"""
RUNS = W / "runs"
sync = yc.HubSync(api, CKPT_REPO, W, every_min=SYNC_MINUTES)
SRC = {"pgz": yc.HubSync(api, PGZ_REPO, W / "_pgz", every_min=1e9), "pf": yc.HubSync(api, PF_REPO, W / "_pf", every_min=1e9)}
ITEMS = {s: yc.split_items(DATA, s) for s in ("val", "test")}
SMALL_PX2 = 0.01 * float(np.median([it["W"] * it["H"] for it in ITEMS["test"]]))
PRUN = f"prism_s{SEED}"          # the PRISM results live in runs/prism_s0/eval/<setting>/

def run_of(member):
    return f"{member}_s{SEED}"

def hub_has(path):
    return path in sync.files()

def plan_table():
    sync.files(refresh=True)
    for m, e in MEMBERS.items():
        run = run_of(m)
        st = yc.run_status(run, RUNS / run, sync.files())
        cache = ",".join(s for s in ("val", "test")
                         if hub_has(f"{run}/eval/raw_{s}.npz") or (RUNS / run / "eval" / f"raw_{s}.npz").exists())
        how = "reused" if e.get("reuse_only") else ("reused or trained" if e.get("reuse") else "trained here")
        print(f"{m:10s} {e['model']:8s} {e['imgsz']} px  batch {e['batch']:3d}  {how:18s} {st:9s} cache: {cache or '-'}")
    n_set = sum(1 for f in sync.files() if f.startswith(f"{PRUN}/eval/") and f.endswith("/metrics.json"))
    print(f"PRISM: search {'done' if hub_has(f'{PRUN}/selection.json') else 'not done'}; {n_set} settings evaluated")

plan_table()
""")

md("""## 9. Members: reuse or train, then cache the predictions (GPU)

For each member:
1. Copy it from an earlier notebook's repo, if it was trained there with the same settings. Otherwise train it, or
   continue its training.
2. Run it once over validation and test. This one pass covers the whole image, the mirror image and all 9 windows.

Every setting is later replayed from this cache on the CPU. If time runs out, the cell stops with a message.
Everything is on Hugging Face, so run the notebook again.""")
code(r"""
CFG = dict(runs=str(RUNS), epochs=EPOCHS, workers=WORKERS, device=DEVICE, patience=PATIENCE, cache=CACHE,
           extra_train_args=EXTRA_TRAIN_ARGS, min_minutes=STOP_MARGIN_MIN)

def run_cfg(e):
    return {**CFG, "seed": SEED, "imgsz": e["imgsz"], "batch": e["batch"], "data": str(DATA)}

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
            print(f"{member}: copied from {src.repo}/{src_run}" + (f" with its cached predictions" if got else ""))
            return True
    return False

def cache_run(run, e):
    from ultralytics import YOLO
    best = RUNS / run / "weights" / "best.pt"
    model = None
    for split in ("val", "test"):
        if raw_file(run, split, e):
            continue
        need_time(f"caching the {split} predictions of {run}")
        model = model or YOLO(str(best))
        print(f"{run}: caching predictions on {split} (whole image, mirror image and {len(WINDOWS)} windows)")
        raw = pgz.predict_raw(model, ITEMS[split], e["imgsz"], DEVICE, WINDOWS, flip=True, border=INFER["border"])
        pgz.save_raw(raw, RUNS / run / "eval" / f"raw_{split}.npz")
        sync.push(RUNS / run, run, [f"eval/raw_{split}.npz"], f"{run}: {split} predictions cached", block=True)
    cost = RUNS / run / "eval" / "cost.json"
    if not cost.exists() and not sync.download(f"{run}/eval/cost.json", cost):
        cost.write_text(json.dumps(pgz.model_cost(best, e["imgsz"]), indent=1))
        sync.push(RUNS / run, run, ["eval/cost.json"], f"{run}: cost", block=True)
    del model

ACTIVE, FINISHED = [], True
for member, e in MEMBERS.items():
    run = run_of(member)
    try:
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
        cache_run(run, e)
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

Each member is evaluated alone, in two ways:
* `glance`: one pass;
* `pgz`: zoom + flip, the setting the PGZ notebook chose on validation.

These are the baselines PRISM must beat.

All metrics are pycocotools in **original image pixels**:
* AP50, AP75, AP50-95 and AR;
* per class;
* small / medium / large, by COCO area and by share of the image.

Precision, recall and F1 are given at the confidence that maximises F1 **on validation**. The time per image covers
the whole pipeline at batch 1 (GPU FP16, CPU FP32).""")
code(r"""
import pandas as pd
from IPython.display import display

RAWS = {}

def raws_of(member):
    if member not in RAWS:
        e = MEMBERS[member]
        RAWS[member] = {s: pgz.load_raw(raw_file(run_of(member), s, e)) for s in ("val", "test")}
    return RAWS[member]

def names_of(run):
    from ultralytics import YOLO
    return {int(k): v for k, v in YOLO(str(RUNS / run / "weights" / "best.pt")).names.items()}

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
    sp = ev / sname / "speed.json"
    if not sp.exists():
        sync.download(f"{run}/eval/{sname}/speed.json", sp)
    if not (sp.exists() and json.loads(sp.read_text()).get("config_key") == pgz.cfg_key(cfg)):
        need_time(f"timing {run} with {sname}", 10)
        files = [it["file"] for it in ITEMS["test"]]
        best = RUNS / run / "weights" / "best.pt"
        speed = {"config_key": pgz.cfg_key(cfg)}
        if torch.cuda.is_available() and DEVICE != "cpu" and LATENCY_GPU_IMAGES:
            speed["gpu"] = pgz.pipeline_latency(best, files, e["imgsz"], WINDOWS, PRIOR, cfg, DEVICE, True,
                                                LATENCY_GPU_IMAGES)
        if LATENCY_CPU_IMAGES:
            speed["cpu"] = pgz.pipeline_latency(best, files, e["imgsz"], WINDOWS, PRIOR, cfg, "cpu", False,
                                                LATENCY_CPU_IMAGES, warmup=3)
        sp.write_text(json.dumps(speed, indent=1))
        sync.push(RUNS / run, run, [f"eval/{sname}/speed.json"], f"{run}: {sname} timed", block=True)

NAMES, SINGLE = None, None
if ACTIVE:
    NAMES = names_of(run_of(ACTIVE[0]))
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

md("""## 11. PRISM: choose the setting on VALIDATION (CPU)

Every subset of the ready members × views × re-scorer is scored on **validation**. The re-scorer's numbers are
**out-of-fold**: each image is scored by a model fitted without it. The score is the mean of AP50 (all objects) and
AP50 on small damage.

The best setting with the learnt re-scorer becomes `prism`, and one more weight for small damage is tried. The
ablations change one part of `prism` at a time. The test split is not used here. The search saves itself as it goes,
so a stopped search continues next time.""")
code(r"""
SEL = RUNS / PRUN / "selection.json"
PART = RUNS / PRUN / "selection_partial.json"
DCACHE = {}
PSETTINGS = None

def data_for(cfg, split):
    # clusters and features of a split for a setting (shared by the settings that differ only in the re-scorer)
    k = (pr.cluster_key(cfg), split)
    if k not in DCACHE:
        print(f"building {split} clusters: {' + '.join(cfg['members'])}, views {cfg['views']}")
        DCACHE[k] = pr.build_split([raws_of(m)[split] for m in cfg["members"]], WINDOWS, PRIOR, PERSP, cfg,
                                   ITEMS[split], log=print)
    return DCACHE[k]

def search_key(members):
    return hashlib.sha1(json.dumps([SEARCH, PRISM, INFER, PGZ_CFG, SEED, {m: MEMBERS[m] for m in members}],
                                   sort_keys=True, default=str).encode()).hexdigest()[:10]

def base_cfg():
    return {**INFER, "K": PGZ_CFG["K"], "w_zoom": PGZ_CFG["w_zoom"], **PRISM, "seed": SEED}

def choose_prism(members):
    key = search_key(members)
    if not SEL.exists():
        sync.download(f"{PRUN}/selection.json", SEL)
    if SEL.exists():
        s = json.loads(SEL.read_text())
        if s.get("key") == key:
            return s
        print("the members or the search settings changed; searching again")
    rows = {}
    if not PART.exists():
        sync.download(f"{PRUN}/selection_partial.json", PART)
    if PART.exists():
        p = json.loads(PART.read_text())
        if p.get("key") == key:
            rows = p["rows"]
            print(f"continuing the search: {len(rows)} settings already scored")
    def score(cfg):
        k = pr.cfg_key(cfg)
        if k not in rows:
            need_time("the PRISM search on validation", 10)
            out = pr.run_setting(cfg, data_for(cfg, "val"))
            q = pgz.quick_scores(ITEMS["val"], out["preds_val"], NAMES, SMALL_PX2)
            rows[k] = {"setting": pr.describe(cfg), "members": "+".join(cfg["members"]), "views": cfg["views"],
                       "rescore": cfg["rescore"], "small_weight": cfg["small_weight"], "val AP50": q["AP50"],
                       "val AP50 small": q["AP50_small"], "score": pgz.selection_score(q), "cfg": cfg}
            PART.parent.mkdir(parents=True, exist_ok=True)
            PART.write_text(json.dumps({"key": key, "rows": rows}, indent=1, default=float))
            sync.maybe_push(RUNS / PRUN, PRUN, ["selection_partial.json"], "PRISM search: partial")
            print(f"  {rows[k]['setting']:70s} val AP50 {q['AP50']:.4f}  small {q['AP50_small']:.4f}")
        return rows[k]
    t0 = time.time()
    for cfg in pr.grid(members, SEARCH["views"], SEARCH["rescore"], base_cfg()):
        score(cfg)
    learnt = [r for r in rows.values() if r["rescore"] == "gbdt" and r["small_weight"] == 1.0]
    best = max(learnt, key=lambda r: r["score"])
    for sw in SEARCH["small_weight"]:
        if sw != 1.0:
            r = score(pr.prism_cfg({**best["cfg"], "small_weight": sw}))
            best = r if r["score"] > best["score"] else best
    P = pr.prism_cfg(best["cfg"])
    singles = [r for r in learnt if "+" not in r["members"] and r["views"] == P["views"]]
    settings = {"prism": P,
                "prism_fusion": pr.prism_cfg({**P, "rescore": "none"}),
                "prism_no_persp": pr.prism_cfg({**P, "features": "no_persp"}),
                "prism_no_agree": pr.prism_cfg({**P, "features": "no_agree"}),
                "prism_no_context": pr.prism_cfg({**P, "features": "no_context"}),
                "prism_no_zoom": pr.prism_cfg({**P, "views": "flip"}),
                "prism_all_windows": pr.prism_cfg({**P, "views": "all"})}
    if len(P["members"]) > 1 and singles:
        top = max(singles, key=lambda r: r["score"])
        settings["prism_single"] = pr.prism_cfg({**P, "members": top["cfg"]["members"]})
    if P["views"] == "flip":
        settings.pop("prism_no_zoom")
    s = {"key": key, "chosen_on": "validation (re-scorer out-of-fold)", "score": "mean of val AP50 and val AP50 small",
         "members": members, "proposed": P, "settings": settings, "names": NAMES, "seconds": round(time.time() - t0),
         "table": [{k: v for k, v in r.items() if k != "cfg"} for r in rows.values()]}
    SEL.write_text(json.dumps(s, indent=1, default=float))
    sync.push(RUNS / PRUN, PRUN, ["selection.json", "selection_partial.json"], "PRISM setting chosen on validation",
              block=True)
    return s

if FINISHED and ACTIVE:
    try:
        S_ = choose_prism(ACTIVE)
        PSETTINGS = S_["settings"]
        tab = pd.DataFrame(S_["table"]).sort_values("score", ascending=False)
        display(tab.drop(columns=["setting"]).round(4).reset_index(drop=True))
        print("\nPRISM setting (chosen on validation):", pr.describe(S_["proposed"]))
    except yc.SessionLimit as ex:
        FINISHED = False
        print(f"\nSTOPPED: {ex}\nThe search so far is saved. Run the notebook again to continue.")
    sync.wait()
else:
    print("the members are not all ready yet (see above); run the notebook again")
""")

md("""## 12. PRISM: evaluate on validation (out-of-fold) and test, and time the pipeline

Each setting is scored like this:
1. The re-scorer is fitted on the **whole** validation split.
2. That model scores the **test** split.
3. The validation numbers are the out-of-fold ones.

The time per image covers every pass of every member, the window choice, the clustering, the features and the
re-scorer.""")
code(r"""
def prism_models(cfg, device, half):
    from ultralytics import YOLO
    return [YOLO(str(RUNS / run_of(m) / "weights" / "best.pt")) for m in cfg["members"]]

def evaluate_prism():
    ev = RUNS / PRUN / "eval"
    gfl = {m: cost_of(m)["GFLOPs_per_pass"] for m in ACTIVE}
    for sname, cfg in PSETTINGS.items():
        mp = ev / sname / "metrics.json"
        if not mp.exists():
            sync.download(f"{PRUN}/eval/{sname}/metrics.json", mp)
        if not (mp.exists() and json.loads(mp.read_text()).get("config_key") == pr.cfg_key(cfg)):
            need_time(f"evaluating PRISM {sname}", 15)
            Dv, Dt = data_for(cfg, "val"), data_for(cfg, "test")
            out = pr.run_setting(cfg, Dv, Dt)
            stats = {**pr.cost_of(cfg, Dt["windows_per_image"], gfl), "windows_per_image": Dt["windows_per_image"],
                     "share_zoomed": Dt["share_zoomed"]}
            pr.evaluate_preds(PRUN, sname, cfg, {"val": out["preds_val"], "test": out["preds_test"]}, ITEMS, NAMES,
                              ev / sname, stats)
            sync.push(RUNS / PRUN, PRUN, [f"eval/{sname}/*"], f"PRISM {sname} evaluated", block=True)
        sp = ev / sname / "speed.json"
        if sname in SPEED_PRISM:
            if not sp.exists():
                sync.download(f"{PRUN}/eval/{sname}/speed.json", sp)
            if not (sp.exists() and json.loads(sp.read_text()).get("config_key") == pr.cfg_key(cfg)):
                need_time(f"timing PRISM {sname}", 15)
                clf = pr.fit_rescorer(data_for(cfg, "val"), cfg) if cfg["rescore"] == "gbdt" else None
                files = [it["file"] for it in ITEMS["test"]]
                imgsz = [MEMBERS[m]["imgsz"] for m in cfg["members"]]
                speed, det = {"config_key": pr.cfg_key(cfg)}, None
                if torch.cuda.is_available() and DEVICE != "cpu" and LATENCY_GPU_IMAGES:
                    det = pr.PRISMDetector(prism_models(cfg, DEVICE, True), imgsz, WINDOWS, PRIOR, PERSP, cfg, clf,
                                           device=DEVICE, half=True)
                    speed["gpu"] = pr.pipeline_latency(det, files, LATENCY_GPU_IMAGES)
                if LATENCY_CPU_IMAGES:
                    det = pr.PRISMDetector(prism_models(cfg, "cpu", False), imgsz, WINDOWS, PRIOR, PERSP, cfg, clf,
                                           device="cpu", half=False)
                    speed["cpu"] = pr.pipeline_latency(det, files, LATENCY_CPU_IMAGES, warmup=3)
                sp.write_text(json.dumps(speed, indent=1))
                sync.push(RUNS / PRUN, PRUN, [f"eval/{sname}/speed.json"], f"PRISM {sname} timed", block=True)
                del det
                gc.collect()
        print(f"PRISM {sname}: done")

if PSETTINGS is None:
    print("the PRISM setting is not chosen yet (see above); run the notebook again")
else:
    try:
        evaluate_prism()
    except yc.SessionLimit as ex:
        FINISHED = False
        print(f"\nSTOPPED: {ex}\nEverything so far is saved on Hugging Face. Run the notebook again to continue.")
    sync.wait()
""")

md("""## 13. Results

* **Table 1**: every single model (`glance`, `pgz`) and every PRISM setting, on the test split.
* **Table 2**: the paired bootstrap. It gives the gain of one row over another on the same test images, with its 95 %
  interval. A gain is real when the whole interval is above zero.
* Two charts, and example images.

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
    params = sum((load_json(run_of(m), "eval/cost.json") or {}).get("params_M", 0) for m in ACTIVE)
    for sname, cfg in (PSETTINGS or {}).items():
        m = load_json(PRUN, f"eval/{sname}/metrics.json")
        if m:
            M[("prism", sname)] = m
            p = sum((load_json(run_of(x), "eval/cost.json") or {}).get("params_M", 0) for x in cfg["members"])
            rows.append(pr.summary_row(m, load_json(PRUN, f"eval/{sname}/speed.json"), p))
    return pd.DataFrame(rows), M

def preds_of(key):
    member, sname = key
    run = PRUN if member == "prism" else run_of(member)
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
    COLS = {"experiment": "model", "setting": "setting", "passes_per_image": "passes/img", "GFLOPs_per_image": "GFLOPs/img",
            "gpu_ms": "GPU ms/img", "cpu_ms": "CPU ms/img", "val_AP50": "val AP50", "val_AP50_rel_small": "val AP50 small",
            "AP50": "test AP50", "AP75": "test AP75", "AP50_95": "test AP50-95", "AP50_crack": "AP50 crack",
            "AP50_pothole": "AP50 pothole", "AP50_rel_small": "AP50 small (<1%)", "AP_rel_small": "AP small (<1%)",
            "AP_coco_small": "AP small (COCO)", "AR100_rel_small": "AR100 small", "P@conf": "P", "R@conf": "R",
            "F1@conf": "F1", "detected_relative_small": "small found @conf"}
    order = {k: i for i, k in enumerate(list(ACTIVE) + ["prism"])}
    sorder = {k: i for i, k in enumerate(list(SINGLE or {}) + list(PSETTINGS or {}))}
    df["_o"] = df["experiment"].map(order) * 100 + df["setting"].map(sorder)
    table = df[[c for c in COLS if c in df] + ["_o"]].sort_values("_o").drop(columns="_o")
    table = table.rename(columns=COLS).round(3).reset_index(drop=True)
    table.to_csv(OUT / "table1_all_settings.csv", index=False)
    print("Table 1: test split, original image pixels (val columns: validation; PRISM val = out-of-fold)")
    display(table)

    PAIRS = [(("base_736", "glance"), ("prism", "prism"), "PRISM-YOLO vs baseline (YOLO26n, one pass)"),
             (("base_736", "pgz"), ("prism", "prism"), "PRISM-YOLO vs the best so far (YOLO26n + zoom + flip)"),
             (("s_736", "pgz"), ("prism", "prism"), "PRISM-YOLO vs the best single model with zoom + flip"),
             (("base_736", "glance"), ("s_736", "glance"), "capacity: YOLO26s vs YOLO26n (one pass)"),
             (("prism", "prism_fusion"), ("prism", "prism"), "learnt re-scoring vs coverage-aware fusion"),
             (("prism", "prism_no_persp"), ("prism", "prism"), "perspective features"),
             (("prism", "prism_no_agree"), ("prism", "prism"), "agreement features"),
             (("prism", "prism_no_context"), ("prism", "prism"), "context features"),
             (("prism", "prism_no_zoom"), ("prism", "prism"), "zoom views"),
             (("prism", "prism_single"), ("prism", "prism"), "several members vs the best single member")]
    boot = []
    for a, b, what in PAIRS:
        if a not in M or b not in M:
            continue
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

    # chart 1: AP50 overall and on small damage
    d = df.sort_values("_o")
    labels = [f"{a}\n{b}" for a, b in zip(d["experiment"], d["setting"])]
    x = np.arange(len(d)); h = 0.38
    fig, ax = plt.subplots(figsize=(max(8, 0.9 * len(d) + 2), 4.4))
    ax.grid(axis="y", color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    ax.bar(x - h / 2 - 0.01, d["AP50"], h, color=BLUE, label="all objects")
    ax.bar(x + h / 2 + 0.01, d["AP50_rel_small"], h, color=ORANGE, label="small damage (under 1% of the image)")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7, rotation=45, ha="right")
    ax.set_ylabel("test AP50"); ax.set_title("AP50 overall and on small damage", color=INK, loc="left")
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / "chart_ap50.png", dpi=150, bbox_inches="tight"); plt.show()

    # chart 2: accuracy against compute
    if "GFLOPs_per_image" in d:
        fig, ax = plt.subplots(figsize=(7.5, 4.4))
        ax.grid(color=GRID, linewidth=0.8); ax.set_axisbelow(True)
        for _, r in d.iterrows():
            col = ORANGE if r["experiment"] == "prism" else BLUE
            ax.scatter(r["GFLOPs_per_image"], r["AP50"], s=64, color=col, edgecolor="white", linewidth=2, zorder=3)
            ax.annotate(f"{r['experiment']} {r['setting']}", (r["GFLOPs_per_image"], r["AP50"]), xytext=(6, 4),
                        textcoords="offset points", color=INK, fontsize=7)
        ax.set_xscale("log"); ax.margins(x=0.25, y=0.15)
        ax.set_xlabel("GFLOPs per image (all passes, log scale)"); ax.set_ylabel("test AP50")
        ax.set_title("Accuracy against compute (orange = PRISM settings)", color=INK, loc="left")
        fig.tight_layout(); fig.savefig(OUT / "chart_ap50_vs_gflops.png", dpi=150, bbox_inches="tight"); plt.show()

    # examples: test images where PRISM finds more small damage than the plain baseline
    A, B = ("base_736", "glance"), ("prism", "prism")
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
            cv2.imwrite(str(OUT / "examples_baseline_vs_prism.jpg"), pic)
            plt.figure(figsize=(12, 6 * len(panels))); plt.imshow(cv2.cvtColor(pic, cv2.COLOR_BGR2RGB)); plt.axis("off")
            plt.title("left: baseline YOLO26n (one pass)   right: PRISM-YOLO; green = ground truth, blue = crack, "
                      "orange = pothole (each at its F1-best confidence from validation)", loc="left", fontsize=9)
            plt.show()

    try:
        (OUT / "table1_all_settings.md").write_text(table.to_markdown(index=False))
    except ImportError:
        (OUT / "table1_all_settings.md").write_text(table.to_string(index=False))
    for f in FIG.glob("*"):
        shutil.copy2(f, OUT / f.name)
    if SEL.exists():
        shutil.copy2(SEL, OUT / "prism_selection.json")
    sync.push(OUT, "results", ["*"], "results tables and charts", block=True)
    print("saved in", OUT, "and on Hugging Face:", CKPT_REPO + "/results")

if ACTIVE:
    results()
print("\nALL DONE" if FINISHED and PSETTINGS is not None else "\nNOT FINISHED YET: run the notebook again to continue")
""")

md(r"""
## 14. Reading the results and writing them up

* **Main claim:** Table 2, "PRISM-YOLO vs baseline" and "PRISM-YOLO vs the best so far". Look at **AP50 small**
  (the aim) and at **AP50 / AP50-95 overall**: PRISM must not lose on large damage.
* **Where the gain comes from** (Table 2): capacity (YOLO26s vs YOLO26n); learnt re-scoring vs fusion; each feature
  group; zoom views; several members vs one. Report every ablation, also the ones that did not help.
* **Cost:** report passes, GFLOPs and GPU ms per image next to the accuracy, always. `prism_no_zoom` and
  `prism_single` are the cheaper variants.
* **Protocol, to state in the paper:**
  * the detectors are trained on the training split only;
  * best weights are chosen on validation by Ultralytics (mAP50-95);
  * the re-scorer is fitted on validation, and its validation numbers are out-of-fold (5 folds by image);
  * the PRISM setting is chosen on validation (list the search grid, Section 11);
  * test is used once, for the tables.
* **For the final table:** run with three seeds, `SEED = 0`, `1`, `2`, one run per seed. Seeds 1 and 2 of every
  member are then trained here, because earlier notebooks trained only seed 0. Report mean (std).
* **Method section:** the four steps are in the header of `prism_yolo.py`. Add:
  * the feature list (`prism_yolo.feature_names`);
  * the re-scorer settings (`PRISM` in the config);
  * the perspective figure (Section 7);
  * the training settings (epochs, batch, image size, Ultralytics version).
* **Before you write "novel":** search once more, for example in Consensus:
  * "learned rescoring of object detections with geometric context features";
  * "ensemble of detectors with test-time augmentation and learned box fusion for small objects";
  * "road damage detection perspective prior street view".

  If a paper already combines multi-view detector ensembles, coverage-aware fusion **and** a learnt perspective-aware
  re-scorer, cite it and narrow the claim.
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}, "accelerator": "GPU"},
      "nbformat": 4, "nbformat_minor": 5}
out = HERE / "PRISM_YOLO_small_damage.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("wrote", out)

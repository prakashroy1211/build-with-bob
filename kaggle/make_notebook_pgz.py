#!/usr/bin/env python3
"""Generate kaggle/PGZ_YOLO_small_damage.ipynb: PGZ-YOLO (perspective-guided zoom) for small road damage in Indian
street-view images, built on the lessons of the PF-YOLO study. Trains the zoom-aware detector, reuses the YOLO26n
736 px baseline of the PF-YOLO notebook, chooses the inference setting on validation, and reports general and
small-object metrics in original image coordinates with paired bootstrap tests. Resumable across Kaggle sessions,
with checkpoints and every intermediate result on Hugging Face.

Self-contained: the notebook carries scripts/yolo_compare.py, scripts/pf_yolo.py and scripts/pgz_yolo.py. Re-run
this script after changing them.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
from nb_shared import HF_DOWNLOAD  # noqa: E402

YC = (REPO / "scripts" / "yolo_compare.py").read_text()
PF = (REPO / "scripts" / "pf_yolo.py").read_text()
PGZ = (REPO / "scripts" / "pgz_yolo.py").read_text()
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})


md(r"""
# PGZ-YOLO: perspective-guided zoom for small road damage in Indian street-view images

## 1. What the PF-YOLO study showed (the previous notebook, YOLO26n, one seed, Kaggle T4)

All numbers are in original image coordinates on the **test** split. "Small" means under 1 % of the image area.

| experiment | GFLOPs | test AP50 | test AP50-95 | AP50 small | AP small | AR100 small | small found |
|---|---:|---:|---:|---:|---:|---:|---:|
| `base` (640 px) | 5.4 | 0.436 | 0.169 | 0.320 | 0.103 | 0.347 | 128/337 |
| `pf` (warp x and y) | 5.4 | 0.427 | 0.165 | **0.269** | 0.089 | 0.348 | 114/337 |
| `pf_y` (warp y only) | 5.4 | 0.418 | 0.164 | 0.324 | 0.112 | 0.328 | 132/337 |
| **`base_736` (native resolution)** | 7.2 | **0.447** | **0.175** | **0.339** | **0.113** | 0.344 | 131/337 |
| `pf_736` | 7.2 | 0.429 | 0.165 | 0.328 | 0.108 | 0.344 | 135/337 |
| `base_p2` (stride-4 head) | 7.1 | 0.422 | 0.167 | 0.296 | 0.100 | **0.361** | 116/337 |

What we learn (no gain was proven by the bootstrap with one seed, so these are directions):
1. **More pixels help.** Native resolution is the only change that improved both the overall and the small-object
   numbers, on validation as well as test.
2. **Warping does not help.** The non-uniform warp changes the shape of thin cracks (x warp: small AP50 −4.5
   points).
3. **A stride-4 head does not help.** P2 finds the most small objects (best AR100 small), but ranks them badly
   (lower AP), and it costs 32 % more.
4. From the earlier error analysis: **about 42 % of the missed small damage is found, with the right class and box,
   but with a low score.**

So the next method should spend extra pixels **only where small damage is likely**. It should enlarge them
**uniformly** (no warp, no new head). And it should give the detector **a second, closer look** at what it was unsure
about, so those low scores can rise.

## 2. PGZ-YOLO, the proposed method

```
 image ──► 1. GLANCE: detector on the whole image (native 736 px)
              │ uncertain small detections (score 0.02 – 0.5, under 2 % of the image)
              ▼
           2. WHERE TO LOOK: 3 × 3 grid of half-image windows; each window scores
              gain = Σ capped scores of uncertain small detections inside it (not yet covered)
                   + λ · road prior (share of small TRAINING boxes inside the window)
              greedy: take the best window while gain ≥ τ, at most K windows
              │
              ▼
           3. ZOOM: crop each chosen window, enlarge about 2×, run the SAME detector
              (no new weights); drop boxes cut by the window border; map boxes back
              │
              ▼
           4. COVERAGE-AWARE FUSION of glance (+ optional flipped glance) and zooms:
              fused score = Σ w_s · score_s / Σ (w_s of every pass that SAW that place)
 ──► boxes in the original image
```

* **Road prior**, learnt from the training labels only. In this data, small damage is far from the camera, near the
  vanishing point. The bottom-middle window holds 72 % of the small training boxes, the centre one 39 %, and the top
  row almost none. So the method also looks where small damage *usually* is, even when the glance saw nothing.
* **Uncertainty guide.** Low-scored small detections of the glance mark where a closer look can change the decision.
  This targets lesson 4 directly.
* **Coverage-aware fusion.** A box outside every zoom window keeps its glance score, where plain box fusion would
  halve it. A small object scored 0.2 by the glance and 0.8 by a zoom (weight 2) gets (0.2 + 1.6)/3 = 0.6. A glance
  false alarm that a zoom looked at and did not confirm is lowered.
* **Zoom-aware training.** The detector is trained once on the full images **plus zoom crops** of the training
  images: crops around small damage, and some crops of plain road placed by the prior. It learns both scales.
* **Cost.** One glance plus, on average, about 1–2 zooms per image. Images with nothing uncertain and a weak prior
  get no zoom. Every table reports the **passes per image, the GFLOPs per image and the measured time per image**,
  so the extra cost is visible.

**Closest published work (cite it and say how PGZ differs).**
* SAHI (Akyon et al., ICIP 2022) slices the whole image into tiles; the `all_windows` setting here is that control.
* Zoom-in detectors for aerial images: Dynamic Zoom-in Network (CVPR 2018), ClusDet (ICCV 2019), DMNet (CVPRW
  2020), AdaZoom (arXiv 2021).
* ViCrop-Det (arXiv 2026) chooses crops from the attention entropy of a transformer detector, is training-free, and
  merges with NMS.

PGZ-YOLO is new in four ways. It combines **a road-geometry prior learnt from street-view labels** with **the
detector's own score uncertainty** (any one-stage detector, including NMS-free YOLO26). It uses **coverage-aware
fusion** and **zoom-aware training**. And it is evaluated on Indian street-view road damage with matched,
bootstrapped comparisons.

## 3. What is run

| experiment | what it is | training |
|---|---|---|
| `base_736` | baseline: YOLO26n at native 736 px, full images only | **reused from the PF-YOLO notebook** (no retraining) when its settings match |
| `pgz` | **PGZ-YOLO**: YOLO26n at 736 px trained on full images + zoom crops | about 4–5 h on a T4 |

Each trained model is then evaluated with several **inference settings**. They are replayed from one cached pass, so
no retraining is needed:

| setting | what it is |
|---|---|
| `glance` | one pass on the whole image (normal YOLO) |
| `glance_flip` | + a horizontally flipped pass (simple test-time augmentation) |
| `zoom_prior` | zoom windows from the road prior only (the same windows for every image) |
| `zoom_cand` | zoom windows from the uncertain detections only |
| **`pgz`** | **proposed**: prior + uncertainty, coverage-aware fusion |
| `all_windows` | all 9 windows (SAHI-style slicing): the accuracy/compute control |

The free choices (K = 1, 2 or 3 windows, zoom weight 1 or 2, flip or not) are **chosen on validation**, by the mean of
AP50 and AP50 on small damage. The test split is never used to choose. The ablation shows each part's share:
* `base_736 glance` → `pgz glance`: zoom-aware training;
* `pgz glance` → `pgz pgz`: zoom inference;
* `base_736 pgz`: zoom inference without zoom training;
* `zoom_prior` / `zoom_cand` vs `pgz`: the two guides;
* `all_windows`: accuracy and cost of slicing everything.

A paired bootstrap on the test images gives the 95 % interval of each gain.

## 4. What to expect, honestly
**Scores of about 0.9 are not reachable on RDD2022 India with an honest protocol** (test images never seen in
training, no copies of an image across splits, COCO-style AP). The labels of cracks are themselves ambiguous: two
careful annotators do not draw the same crack boxes. On this data the best model so far reaches 0.447 test AP50. A
realistic aim for PGZ-YOLO is **a few points more AP50 on small damage, and a point or two overall**, at a cost shown
in the table. If it does not beat `base_736`, the table shows that and it is reported as it is. Papers that report
about 0.9 on road damage usually report validation scores or precision at one threshold, or have copies of the same
image in train and test.

## 5. How to run
1. Settings: **Accelerator GPU** (T4 or P100), **Internet on**.
2. Add-ons → Secrets: **`HF_TOKEN`** (a Hugging Face token with **write** access), switched on for this notebook.
3. **Save Version → Save & Run All** (or **Run All** in an open session).

**Stopping and resuming.** Everything is saved to a private Hugging Face repo (`<your HF user>/rdd-india-pgz-yolo`):
* the training checkpoint (`last.pt`), every `SYNC_MINUTES` and whenever training stops;
* the cached predictions, the chosen setting, and every evaluated setting.

Training stops by itself before the session limit. If the session is killed, at most `SYNC_MINUTES` of training is
lost. **Run the notebook again, in a new session or the same one, and it continues where it stopped.** Finished steps
are skipped, and a half-trained model continues from its last saved epoch.

**Time on a T4:** zoom crops 2–3 min; `pgz` training about 4–5 h; cached predictions about 5 min per model and split;
choosing the setting on validation about 10 min (CPU); evaluation and timing about 15 min. In total about 5–6 h, one
run of the notebook.
""")

code(r"""
# ---------------- CONFIG ----------------
HF_DATASET = "aiswarya9302/RDD2022_India_2class_balance"   # the same 2-class data as before
DATA_ZIP   = "RDD2022_India_2class.zip"
PF_REPO    = "auto"   # the PF-YOLO notebook's repo (its trained 736 px baseline is reused); "auto" = <HF user>/rdd-india-pf-yolo
CKPT_REPO  = "auto"   # this notebook's private repo; "auto" = <your HF user>/rdd-india-pgz-yolo

MODELS = {"yolo26n": "yolo26n.pt", "yolo26s": "yolo26s.pt", "yolo11n": "yolo11n.pt"}

# trained (or reused) one after another, in this order
EXPERIMENTS = {
    "base_736": {"model": "yolo26n", "imgsz": 736, "zoom_train": False, "reuse": "base_736"},  # baseline (reused)
    "pgz":      {"model": "yolo26n", "imgsz": 736, "zoom_train": True},                         # PROPOSED
    # a larger backbone (about 3x slower to train, about 8-10 h each on a T4; remove the # to add both):
    # "base_736_s": {"model": "yolo26s", "imgsz": 736, "zoom_train": False},
    # "pgz_s":      {"model": "yolo26s", "imgsz": 736, "zoom_train": True},
}
SEEDS = [0]     # for the final paper table: [0, 1, 2] (seeds 1 and 2 of base_736 are then trained here)

# zoom crops added to the training set
ZOOM = {"crop": 0.5,         # window side as a share of the image side (0.5 -> 3 x 3 windows, about 2x zoom)
        "jitter": 0.25,      # training crops vary in size by +-25 %
        "max_crops": 2,      # at most this many crops around the small damage of one image
        "bg_prob": 0.25,     # share of the images without small damage that give one crop of plain road
        "min_visible": 0.3}  # a box cut by a crop is kept (clipped) when at least 30 % of it is inside
ZOOM_SEED = 0

# inference: fixed parts, and what is tried on validation
INFER  = {"lam": 0.5, "tau": 0.15, "cand_area": 0.02, "cand_min": 0.02, "cand_cap": 0.5, "zoom_max_area": 0.03,
          "fuse_iou": 0.55, "border": 0.01}
SEARCH = {"policies": ["prior", "cand", "pgz"], "K": [1, 2, 3], "w_zoom": [1.0, 2.0], "try_flip": True}
SELECT_EXPERIMENT = "pgz"     # whose VALIDATION results choose the setting (seed SEEDS[0])
BASE_SETTINGS = ["glance", "pgz"]   # settings evaluated for models trained without zoom crops
SPEED_SETTINGS = ["glance", "pgz", "all_windows"]   # settings whose time per image is measured

# training: keep these equal to the PF-YOLO notebook, so its base_736 run can be reused
EPOCHS, PATIENCE, BATCH, WORKERS, CACHE = 100, 30, 32, 4, "ram"
EXTRA_TRAIN_ARGS = {}
REUSE_BASELINE = True

SESSION_HOURS = 11.5
SYNC_MINUTES  = 10
LATENCY_GPU_IMAGES, LATENCY_CPU_IMAGES = 100, 20
BOOTSTRAP = 1000

# advanced
DEVICE = 0
DATA_DIR = "/tmp/rdd_data"     # the original data
ZOOM_DIR = "/tmp/rdd_zoom"     # the zoom crops (about 0.2 GB)
STOP_MARGIN_MIN = 20           # do not start training a run with less than this many minutes left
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
try:
    import pycocotools
except ImportError:
    pip("pycocotools")

W = Path("/kaggle/working"); W.mkdir(parents=True, exist_ok=True)
TOOLS = W / "tools"; TOOLS.mkdir(exist_ok=True)
(TOOLS / "yolo_compare.py").write_text(""" + repr(YC) + r""")
(TOOLS / "pf_yolo.py").write_text(""" + repr(PF) + r""")
(TOOLS / "pgz_yolo.py").write_text(""" + repr(PGZ) + r""")
sys.path.insert(0, str(TOOLS))
import yolo_compare as yc
import pf_yolo as pf
import pgz_yolo as pgz
import ultralytics, torch
print("ultralytics", ultralytics.__version__, "| torch", torch.__version__, "| GPU:",
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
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
if PF_REPO == "auto":
    PF_REPO = f"{me['name']}/rdd-india-pf-yolo"
if CKPT_REPO == "auto":
    CKPT_REPO = f"{me['name']}/rdd-india-pgz-yolo"
api.create_repo(CKPT_REPO, repo_type="model", private=True, exist_ok=True)
print("the 736 px baseline is reused from", PF_REPO, "| this notebook saves to the private repo", CKPT_REPO)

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

md("""## 7. Zoom windows, the road prior and the zoom crops for training

The prior is computed from the **training** labels only: the share of the small training boxes that lie wholly
inside each window. The zoom crops are made once (the same crops for every seed) and added to the training set.
Validation and test stay the original images.""")
code(r"""
import numpy as np, cv2
import matplotlib.pyplot as plt
INK, INK2, BLUE, ORANGE, GRID = "#191919", "#666666", "#257de0", "#f47230", "#e6e6e6"
plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
FIG = W / "figures"; FIG.mkdir(exist_ok=True)

WINDOWS = pgz.grid_windows(ZOOM["crop"])
TRAIN_LABELS = pf.label_dir(DATA, "train")
PRIOR = pgz.window_prior(pf.read_yolo_labels(TRAIN_LABELS), WINDOWS)
n = int(round(len(WINDOWS) ** 0.5))
print(f"{len(WINDOWS)} windows ({n} x {n}), each {ZOOM['crop']:.0%} of the image side")
print("share of the small training boxes inside each window (top row = top of the image):")
for r in PRIOR.reshape(n, n):
    print("   " + "  ".join(f"{v:5.2f}" for v in r))

ZOOM_DATA = pgz.make_zoom_dataset(DATA, ZOOM_DIR, seed=ZOOM_SEED, **ZOOM)
ZINFO = json.loads((Path(ZOOM_DIR) / "zoom.json").read_text())
print(f"{ZINFO['n_crops']} zoom crops added to {ZINFO['n_train_images']} training images "
      f"({ZINFO['n_crops_with_small']} around small damage, {ZINFO['n_crops_background']} of plain road); "
      f"average zoom {ZINFO['mean_zoom']:.2f}x; {ZINFO['n_small_boxes_in_crops']} small boxes in the crops")

def show_windows():
    val_lab = pf.label_dir(DATA, "val")
    best = max(sorted(val_lab.glob("*.txt")), key=lambda f: sum(float(l.split()[3]) * float(l.split()[4]) < 0.01
                                                             for l in f.read_text().splitlines() if l.strip()))
    img = cv2.imread(str(next((DATA.parent / "val" / "images").glob(best.stem + ".*"))))
    H, Wd = img.shape[:2]
    over = img.copy()
    for (x0, y0, x1, y1), p in zip(pgz.windows_px(WINDOWS, Wd, H), PRIOR):
        cv2.rectangle(over, (x0 + 3, y0 + 3), (x1 - 3, y1 - 3), (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(over, f"{p:.2f}", ((x0 + x1) // 2 - 22, (y0 + y1) // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (255, 255, 255), 2, cv2.LINE_AA)
    for l in best.read_text().splitlines():
        c, x, y, w, h = map(float, l.split()[:5])
        cv2.rectangle(over, (int((x - w / 2) * Wd), int((y - h / 2) * H)), (int((x + w / 2) * Wd), int((y + h / 2) * H)),
                      (224, 125, 37) if int(c) == 0 else (48, 114, 244), 2)
    crops = sorted((Path(ZOOM_DIR) / "train_zoom" / "images").glob("*.jpg"))[:4]
    tiles = []
    for p in crops:
        im = cv2.resize(cv2.imread(str(p)), (H // 2, H // 2))
        lab = (Path(ZOOM_DIR) / "train_zoom" / "labels" / f"{p.stem}.txt").read_text().splitlines()
        for l in lab:
            c, x, y, w, h = map(float, l.split()[:5])
            s = H // 2
            cv2.rectangle(im, (int((x - w / 2) * s), int((y - h / 2) * s)), (int((x + w / 2) * s), int((y + h / 2) * s)),
                          (224, 125, 37) if int(c) == 0 else (48, 114, 244), 2)
        tiles.append(im)
    while len(tiles) < 4:
        tiles.append(np.full((H // 2, H // 2, 3), 255, np.uint8))
    right = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:4])])
    right = cv2.resize(right, (int(right.shape[1] * H / right.shape[0]), H))
    pic = np.hstack([over, np.full((H, 12, 3), 255, np.uint8), right])
    cv2.imwrite(str(FIG / "pgz_windows_and_crops.jpg"), pic)
    plt.figure(figsize=(12, 6)); plt.imshow(cv2.cvtColor(pic, cv2.COLOR_BGR2RGB)); plt.axis("off")
    plt.title("left: the 3 x 3 zoom windows with the road prior (share of small training boxes inside); "
              "right: training zoom crops (blue = crack, orange = pothole)", loc="left", fontsize=9)
    plt.show()

show_windows()
""")

md("""## 8. Plan

`new`: not started; `partial`: continues from its last epoch; `trained`: trained. `cache` shows the cached
predictions (`val`, `test`); `settings` counts the inference settings already evaluated.""")
code(r"""
RUNS = W / "runs"
sync = yc.HubSync(api, CKPT_REPO, W, every_min=SYNC_MINUTES)
pf_sync = yc.HubSync(api, PF_REPO, W / "_pf", every_min=1e9)
PLAN = [(f"{exp}_s{seed}", exp, e, seed) for seed in SEEDS for exp, e in EXPERIMENTS.items()]
ITEMS = {s: yc.split_items(DATA, s) for s in ("val", "test")}
SMALL_PX2 = 0.01 * float(np.median([it["W"] * it["H"] for it in ITEMS["test"]]))

def hub_has(path):
    return path in sync.files()

def plan_table():
    sync.files(refresh=True)
    for run, exp, e, seed in PLAN:
        st = yc.run_status(run, RUNS / run, sync.files())
        cache = ",".join(s for s in ("val", "test")
                         if hub_has(f"{run}/eval/raw_{s}.npz") or (RUNS / run / "eval" / f"raw_{s}.npz").exists())
        n_set = sum(1 for f in sync.files() if f.startswith(f"{run}/eval/") and f.endswith("/metrics.json"))
        print(f"{run:16s} {e['model']:8s} {e['imgsz']} px  zoom crops: {'yes' if e['zoom_train'] else 'no ':3s}  "
              f"{st:9s} cache: {cache or '-':9s} settings: {n_set}")

plan_table()
""")

md("""## 9. Train, then cache the predictions (GPU)

For each model: train (or reuse, or continue), then run it once over validation and test. This one pass covers the
whole image, the flipped image and all 9 windows. Every inference setting is later replayed from this cache on the
CPU. If time runs out, the cell stops with a message; everything is on Hugging Face, so run the notebook again.""")
code(r"""
CFG = dict(runs=str(RUNS), epochs=EPOCHS, batch=BATCH, workers=WORKERS, device=DEVICE, patience=PATIENCE, cache=CACHE,
           extra_train_args=EXTRA_TRAIN_ARGS, min_minutes=STOP_MARGIN_MIN)

def run_cfg(e, seed):
    return {**CFG, "seed": seed, "imgsz": e["imgsz"], "data": str(ZOOM_DATA if e["zoom_train"] else DATA)}

def ensure_info(run, exp, e, seed):
    info = RUNS / run / "run_info.json"
    if info.exists() or sync.download(f"{run}/run_info.json", info):
        return
    info.parent.mkdir(parents=True, exist_ok=True)
    info.write_text(json.dumps({"experiment": exp, "seed": seed, **e, "spec": MODELS[e["model"]],
                                "zoom": ZOOM if e["zoom_train"] else None, "zoom_info": ZINFO if e["zoom_train"] else None},
                               indent=1))
    sync.push(RUNS / run, run, ["run_info.json"], f"{run}: settings", block=True)

def raw_file(run, split, e):
    # the cached predictions of a run on a split, if present (local or on the hub) and made with these windows
    p = RUNS / run / "eval" / f"raw_{split}.npz"
    if not p.exists():
        sync.download(f"{run}/eval/raw_{split}.npz", p)
    if p.exists():
        try:
            r = pgz.load_raw(p)
            if np.allclose(r["windows"], WINDOWS) and r["meta"].get("imgsz") == e["imgsz"] and r["meta"].get("flip"):
                return p
            print(f"{run}: cached {split} predictions were made with other windows; making them again")
        except Exception as ex:
            print(f"{run}: cannot read the cached {split} predictions ({type(ex).__name__}); making them again")
        p.unlink()
    return None

def cache_run(run, e):
    from ultralytics import YOLO
    best = RUNS / run / "weights" / "best.pt"
    model = None
    for split in ("val", "test"):
        if raw_file(run, split, e):
            continue
        need_time(f"caching the {split} predictions of {run}")
        model = model or YOLO(str(best))
        print(f"{run}: caching predictions on {split} (whole image, flipped image and {len(WINDOWS)} windows)")
        raw = pgz.predict_raw(model, ITEMS[split], e["imgsz"], DEVICE, WINDOWS, flip=True, border=INFER["border"])
        pgz.save_raw(raw, RUNS / run / "eval" / f"raw_{split}.npz")
        sync.push(RUNS / run, run, [f"eval/raw_{split}.npz"], f"{run}: {split} predictions cached", block=True)
    # Ultralytics' own validation of the plain model on test: PR curves and the confusion matrix for the paper
    uj = RUNS / run / "eval" / "ultralytics_test.json"
    if not uj.exists() and not sync.download(f"{run}/eval/ultralytics_test.json", uj):
        need_time(f"the Ultralytics test plots of {run}")
        model = model or YOLO(str(best))
        r = model.val(data=str(DATA), split="test", imgsz=e["imgsz"], batch=16, conf=0.001, device=DEVICE, plots=True,
                      project=str(RUNS / run / "eval"), name="ultralytics_test", exist_ok=True, verbose=False)
        b = r.box
        uj.write_text(json.dumps({"P": float(b.mp), "R": float(b.mr), "mAP50": float(b.map50), "mAP50_95": float(b.map),
                                  "note": "Ultralytics' interpolation; the tables use pycocotools"}, indent=1))
        sync.push(RUNS / run, run, ["eval/ultralytics_test.json", "eval/ultralytics_test/*.png"],
                  f"{run}: Ultralytics test plots", block=True)
    del model

FINISHED = True
for run, exp, e, seed in PLAN:
    try:
        ensure_info(run, exp, e, seed)
        status = yc.run_status(run, RUNS / run, sync.files())
        if status == "new" and REUSE_BASELINE and e.get("reuse") and not e["zoom_train"]:
            want = {"epochs": EPOCHS, "imgsz": e["imgsz"], "batch": BATCH, "seed": seed, "patience": PATIENCE}
            if pf.import_compare_run(pf_sync, f"{e['reuse']}_s{seed}", RUNS / run, want):
                sync.push(RUNS / run, run, yc.TRAIN_FILES + ("train_done.json",), f"{run}: copied from {PF_REPO}",
                          block=True)
                status = "trained"
        yc.fetch_run(sync, run, RUNS / run, status)
        if status in ("new", "partial"):
            yc.train_run(run, MODELS[e["model"]], run_cfg(e, seed), sync, deadline=DEADLINE)
        cache_run(run, e)
        print(f"{run}: trained and cached")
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
print("\nALL MODELS TRAINED AND CACHED" if FINISHED else "\nNOT FINISHED YET: run the notebook again")
""")

md("""## 10. Choose the inference setting on VALIDATION (CPU)

Every combination in `SEARCH` is replayed on the cached **validation** predictions of `SELECT_EXPERIMENT`, and
scored by the mean of AP50 (all objects) and AP50 on small damage. The best `pgz` combination becomes the proposed
setting. The other settings in the ablation use the same K, zoom weight and flip, so that only the window choice
differs. The test split is not used here.""")
code(r"""
import pandas as pd
from IPython.display import display

SEL = W / "selection" / "selection.json"
NAMES = None
SETTINGS = None

def names_of(run):
    from ultralytics import YOLO
    return {int(k): v for k, v in YOLO(str(RUNS / run / "weights" / "best.pt")).names.items()}

def search_key():
    return hashlib.sha1(json.dumps([SEARCH, INFER, ZOOM["crop"], SELECT_EXPERIMENT, SEEDS[0],
                                    EXPERIMENTS[SELECT_EXPERIMENT]], sort_keys=True).encode()).hexdigest()[:10]

def choose_setting():
    sel_run = f"{SELECT_EXPERIMENT}_s{SEEDS[0]}"
    if not SEL.exists():
        sync.download("selection/selection.json", SEL)
    if SEL.exists():
        s = json.loads(SEL.read_text())
        if s.get("key") == search_key():
            return s
        print("the search settings changed; choosing again")
    raw_p = raw_file(sel_run, "val", EXPERIMENTS[SELECT_EXPERIMENT])
    if raw_p is None:
        raise yc.SessionLimit(f"{sel_run} has no cached validation predictions yet")
    need_time("choosing the inference setting", max(EVAL_MARGIN_MIN, 15))
    raw = pgz.load_raw(raw_p)
    names = names_of(sel_run)
    rows, t0 = [], time.time()
    def score(cfg):
        p, st = pgz.infer(raw, PRIOR, cfg)
        q = pgz.quick_scores(ITEMS["val"], p, names, SMALL_PX2)
        rows.append({"setting": pgz.describe(cfg), "policy": cfg["policy"], "K": cfg.get("K"), "w_zoom": cfg.get("w_zoom"),
                     "flip": cfg.get("flip", False), "val AP50": q["AP50"], "val AP50 small": q["AP50_small"],
                     "score": pgz.selection_score(q), "passes/img": st["passes_per_image"], "cfg": pgz.infer_cfg(cfg)})
        return rows[-1]
    for cfg in pgz.grid(SEARCH["policies"], SEARCH["K"], SEARCH["w_zoom"], base=INFER):
        score(cfg)
    best = max((r for r in rows if r["policy"] == "pgz"), key=lambda r: r["score"])
    if SEARCH.get("try_flip"):
        fl = score({**best["cfg"], "flip": True})
        best = fl if fl["score"] > best["score"] else best
    P = best["cfg"]
    settings = {"glance": pgz.infer_cfg({**INFER, "policy": "none", "flip": False}),
                "glance_flip": pgz.infer_cfg({**INFER, "policy": "none", "flip": True}),
                "zoom_prior": pgz.infer_cfg({**P, "policy": "prior"}),
                "zoom_cand": pgz.infer_cfg({**P, "policy": "cand"}),
                "pgz": P,
                "all_windows": pgz.infer_cfg({**P, "policy": "all", "K": 99})}
    s = {"key": search_key(), "chosen_on": f"{sel_run} validation", "score": "mean of val AP50 and val AP50 small",
         "proposed": P, "settings": settings, "names": names, "seconds": round(time.time() - t0),
         "table": [{k: v for k, v in r.items() if k != "cfg"} for r in rows]}
    SEL.parent.mkdir(parents=True, exist_ok=True)
    SEL.write_text(json.dumps(s, indent=1, default=float))
    sync.push(SEL.parent, "selection", ["selection.json"], "inference setting chosen on validation", block=True)
    return s

try:
    S_ = choose_setting()
    SETTINGS, NAMES = S_["settings"], {int(k): v for k, v in S_["names"].items()}
    tab = pd.DataFrame(S_["table"]).sort_values("score", ascending=False)
    display(tab.drop(columns=["policy"]).round(4).reset_index(drop=True))
    print("\nproposed setting (chosen on validation):", pgz.describe(S_["proposed"]))
except yc.SessionLimit as ex:
    FINISHED = False
    print(f"\nSTOPPED: {ex}\nRun the notebook again to continue.")
""")

md("""## 11. Evaluate every model with every setting, and time the pipeline

All metrics are pycocotools in **original image pixels** (AP50, AP75, AP50-95, AR, per class, and small / medium /
large by COCO area and by share of the image). Precision, recall and F1 are given at the confidence that maximises F1
**on validation** (and at 0.25). The time per image covers the whole pipeline: every detector pass, the window choice
and the fusion. It is measured at batch 1 on the GPU in FP16 and on the CPU in FP32.""")
code(r"""
RAWS = {}

def raws_of(run, e):
    if run not in RAWS:
        RAWS[run] = {s: pgz.load_raw(raw_file(run, s, e)) for s in ("val", "test")}
    return RAWS[run]

def settings_for(e):
    return list(SETTINGS) if e["zoom_train"] else [s for s in BASE_SETTINGS if s in SETTINGS]

def evaluate_all():
    for run, exp, e, seed in PLAN:
        if not all(raw_file(run, s, e) for s in ("val", "test")):
            print(f"{run}: not cached yet; skipped")
            continue
        ev = RUNS / run / "eval"
        cost = ev / "cost.json"
        if not cost.exists() and not sync.download(f"{run}/eval/cost.json", cost):
            cost.write_text(json.dumps(pgz.model_cost(RUNS / run / "weights" / "best.pt", e["imgsz"]), indent=1))
            sync.push(RUNS / run, run, ["eval/cost.json"], f"{run}: cost", block=True)
        for sname in settings_for(e):
            cfg = SETTINGS[sname]
            mp = ev / sname / "metrics.json"
            if not mp.exists():
                sync.download(f"{run}/eval/{sname}/metrics.json", mp)
            if not (mp.exists() and json.loads(mp.read_text()).get("config_key") == pgz.cfg_key(cfg)):
                need_time(f"evaluating {run} with {sname}", 10)
                pgz.evaluate_config(run, sname, cfg, ITEMS, raws_of(run, e), PRIOR, NAMES, ev / sname)
                sync.push(RUNS / run, run, [f"eval/{sname}/*"], f"{run}: {sname} evaluated", block=True)
            sp = ev / sname / "speed.json"
            if sname in SPEED_SETTINGS:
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
        RAWS.pop(run, None)
        print(f"{run}: all settings evaluated")

if SETTINGS is None:
    print("the inference setting is not chosen yet (see above); run the notebook again")
else:
    try:
        evaluate_all()
    except yc.SessionLimit as ex:
        FINISHED = False
        print(f"\nSTOPPED: {ex}\nEverything so far is saved on Hugging Face. Run the notebook again to continue.")
    sync.wait()
""")

md("""## 12. Results

* **Table 1**: every model with every setting, test split. The first row of each block is the plain detector.
* **Table 2**: the paired bootstrap. It gives the gain of one row over another on the same test images, with its 95 %
  interval. A gain is real when the whole interval is above zero.
* Two charts, and example images.

Everything is saved in `/kaggle/working/results` and on Hugging Face under `results/`.""")
code(r"""
def load_metrics():
    rows, M = [], {}
    for run, exp, e, seed in PLAN:
        ev = RUNS / run / "eval"
        cost = json.loads((ev / "cost.json").read_text()) if (ev / "cost.json").exists() else None
        for sname in (settings_for(e) if SETTINGS else []):
            mp = ev / sname / "metrics.json"
            if not mp.exists():
                sync.download(f"{run}/eval/{sname}/metrics.json", mp)
            if not mp.exists():
                continue
            m = json.loads(mp.read_text())
            sp = ev / sname / "speed.json"
            if not sp.exists():
                sync.download(f"{run}/eval/{sname}/speed.json", sp)
            speed = json.loads(sp.read_text()) if sp.exists() else None
            M[(run, sname)] = m
            rows.append(pgz.summary_row(m, speed, cost))
    return pd.DataFrame(rows), M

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
    exp_order = {k: i for i, k in enumerate(EXPERIMENTS)}
    set_order = {k: i for i, k in enumerate(SETTINGS)}
    df["_o"] = df["experiment"].map(exp_order) * 100 + df["setting"].map(set_order)
    num = [c for c in COLS if c in df and c not in ("experiment", "setting", "detected_relative_small")]
    if df["seed"].nunique() > 1:
        g = df.groupby(["experiment", "setting"])
        table = (g[num].mean().round(3).astype(str) + " (" + g[num].std().round(3).astype(str) + ")").reset_index()
        table["_o"] = g["_o"].first().values
    else:
        table = df[[c for c in COLS if c in df] + ["_o"]].copy()
    table = table.sort_values("_o").drop(columns="_o").rename(columns=COLS).round(3).reset_index(drop=True)
    table.to_csv(OUT / "table1_all_settings.csv", index=False)
    print("Table 1: test split, original image pixels (val columns: validation)")
    display(table)

    # Table 2: paired bootstrap on the test images
    def preds(run, sname):
        p = RUNS / run / "eval" / sname / "preds_test.json.gz"
        if not p.exists():
            sync.download(f"{run}/eval/{sname}/preds_test.json.gz", p)
        return pf.load_preds(p) if p.exists() else None
    PAIRS = [(("base_736", "glance"), ("pgz", "pgz"), "PGZ-YOLO vs baseline"),
             (("base_736", "glance"), ("pgz", "glance"), "zoom-aware training alone"),
             (("pgz", "glance"), ("pgz", "pgz"), "zoom inference (zoom-trained model)"),
             (("base_736", "glance"), ("base_736", "pgz"), "zoom inference without zoom training"),
             (("pgz", "glance"), ("pgz", "glance_flip"), "flip only"),
             (("pgz", "all_windows"), ("pgz", "pgz"), "PGZ vs all windows (SAHI-style)"),
             (("base_736_s", "glance"), ("pgz_s", "pgz"), "PGZ-YOLO-s vs baseline-s")]
    boot = []
    for seed in SEEDS:
        for (ea, sa), (eb, sb), what in PAIRS:
            ra, rb = f"{ea}_s{seed}", f"{eb}_s{seed}"
            if (ra, sa) not in M or (rb, sb) not in M:
                continue
            pa, pb = preds(ra, sa), preds(rb, sb)
            r = pf.paired_bootstrap(ITEMS["test"], pa, pb, NAMES, SMALL_PX2, n=BOOTSTRAP, seed=seed)
            for tag, v in r.items():
                boot.append({"comparison": what, "seed": seed, "A": f"{ea} {sa}", "B": f"{eb} {sb}",
                             "metric": "test AP50" + (" small (<1%)" if "small" in tag else ""),
                             "A value": round(v["A"], 4), "B value": round(v["B"], 4), "gain B-A": round(v["diff"], 4),
                             "95% interval": f"[{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]",
                             "real gain?": "yes" if v["ci95"][0] > 0 else ("worse" if v["ci95"][1] < 0 else "not shown")})
    if boot:
        bt = pd.DataFrame(boot)
        bt.to_csv(OUT / "table2_bootstrap.csv", index=False)
        print("\nTable 2: paired bootstrap on the test images")
        display(bt)

    # chart 1: AP50 overall and on small damage, per model and setting
    mean = df.groupby(["experiment", "setting"]).mean(numeric_only=True)
    mean["_o"] = [exp_order[a] * 100 + set_order[b] for a, b in mean.index]
    mean = mean.sort_values("_o")
    labels = [f"{a}\n{b}" for a, b in mean.index]
    x = np.arange(len(mean)); h = 0.38
    fig, ax = plt.subplots(figsize=(max(7, 1.0 * len(mean) + 2), 4.2))
    ax.grid(axis="y", color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    ax.bar(x - h / 2 - 0.01, mean["AP50"], h, color=BLUE, label="all objects")
    ax.bar(x + h / 2 + 0.01, mean["AP50_rel_small"], h, color=ORANGE, label="small damage (under 1% of the image)")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("test AP50"); ax.set_title("AP50 overall and on small damage", color=INK, loc="left")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, -0.2), ncol=2, fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / "chart_ap50.png", dpi=150, bbox_inches="tight"); plt.show()

    # chart 2: small-damage AP50 against compute
    if "GFLOPs_per_image" in mean:
        fig, ax = plt.subplots(figsize=(7, 4.2))
        ax.grid(color=GRID, linewidth=0.8); ax.set_axisbelow(True)
        for (a, b), r in mean.iterrows():
            col = ORANGE if b == "pgz" else BLUE
            ax.scatter(r["GFLOPs_per_image"], r["AP50_rel_small"], s=64, color=col, edgecolor="white", linewidth=2, zorder=3)
            ax.annotate(f"{a} {b}", (r["GFLOPs_per_image"], r["AP50_rel_small"]), xytext=(6, 4), textcoords="offset points",
                        color=INK, fontsize=8)
        ax.margins(x=0.25, y=0.15)
        ax.set_xlabel("GFLOPs per image (all passes)"); ax.set_ylabel("test AP50 on small damage")
        ax.set_title("Small-damage accuracy against compute (orange = PGZ)", color=INK, loc="left")
        fig.tight_layout(); fig.savefig(OUT / "chart_small_vs_gflops.png", dpi=150, bbox_inches="tight"); plt.show()

    # examples: test images where PGZ finds more small damage than the plain detector
    run = f"pgz_s{SEEDS[0]}"
    if (run, "pgz") in M and (run, "glance") in M:
        raw = pgz.load_raw(raw_file(run, "test", EXPERIMENTS["pgz"]))
        per = pgz.per_image(raw)
        ca, cb = M[(run, "glance")]["conf_threshold"]["value"], M[(run, "pgz")]["conf_threshold"]["value"]
        P = SETTINGS["pgz"]
        cands = []
        for i, it in enumerate(ITEMS["test"]):
            small = [b for b in it["boxes"] if (b[3] - b[1]) * (b[4] - b[2]) < SMALL_PX2]
            if not small:
                continue
            Wd, H = raw["W"][i], raw["H"][i]
            src, sel = pgz.image_sources(per, i, Wd, H, raw["windows"], PRIOR, P)
            fused = pgz.fuse_image(src, Wd, H, P["fuse_iou"], P["zoom_max_area"], P["border"], P["max_det"])
            def hits(d, conf):
                d = d[d[:, 1] >= conf]
                return sum(any(c == int(r[0]) and yc._iou(b, r[2:6]) >= 0.5 for r in d) for c, *b in small)
            gain = hits(fused, cb) - hits(per["g"][i], ca)
            cands.append((gain, len(small), i, fused, sel))
        cands.sort(key=lambda t: (-t[0], -t[1]))
        panels = []
        for gain, _, i, fused, sel in cands[:3]:
            it = ITEMS["test"][i]
            img = cv2.imread(it["file"])
            wins = [pgz.windows_px(raw["windows"], raw["W"][i], raw["H"][i])[j] for j in sel]
            panels.append(pgz.draw_example(img, it["boxes"], per["g"][i], fused, wins, ca, cb))
        if panels:
            pic = np.vstack([np.vstack([p, np.full((12, p.shape[1], 3), 255, np.uint8)]) for p in panels])
            cv2.imwrite(str(OUT / "examples_glance_vs_pgz.jpg"), pic)
            plt.figure(figsize=(12, 6 * len(panels))); plt.imshow(cv2.cvtColor(pic, cv2.COLOR_BGR2RGB)); plt.axis("off")
            plt.title("left: plain detector (glance)   right: PGZ-YOLO with its zoom windows (white); "
                      "green = ground truth, blue = crack, orange = pothole", loc="left", fontsize=9)
            plt.show()

    try:
        (OUT / "table1_all_settings.md").write_text(table.to_markdown(index=False))
    except ImportError:
        (OUT / "table1_all_settings.md").write_text(table.to_string(index=False))
    for f in FIG.glob("*"):
        shutil.copy2(f, OUT / f.name)
    sync.push(OUT, "results", ["*"], "results tables and charts", block=True)
    print("saved in", OUT, "and on Hugging Face:", CKPT_REPO + "/results")

results()
print("\nALL DONE" if FINISHED and SETTINGS is not None else "\nNOT FINISHED YET: run the notebook again to continue")
""")

md(r"""
## 13. Reading the results and writing them up

* **Main claim:** `pgz pgz` against `base_736 glance`, in Table 2 ("PGZ-YOLO vs baseline"). Look first at **AP50
  small** and **AP small**, the aim of the method. Then check **AP50 and AP50-95 overall**: PGZ must not lose on
  large damage.
* **Where the gain comes from** (Table 2):
  * zoom-aware training alone (`pgz glance` vs `base_736 glance`);
  * zoom inference (`pgz pgz` vs `pgz glance`);
  * zoom inference without zoom training (`base_736 pgz`).

  In Table 1, `zoom_prior`, `zoom_cand` and `pgz` show what each guide adds. `all_windows` shows what slicing
  everything gives, and at what cost. If `pgz` comes close to `all_windows` with fewer passes, that is the efficiency
  claim.
* **Cost:** report `passes/img`, `GFLOPs/img` and `GPU ms/img` next to the accuracy, always.
* **Chosen on validation, reported on test.** The setting was chosen on validation (Section 10). Say so in the paper,
  and list the search grid.
* **For the final table:** set `SEEDS = [0, 1, 2]` and run again. Finished runs are skipped. Seeds 1 and 2 of
  `base_736` are trained here, because the PF-YOLO notebook trained only seed 0. Report mean (std) over the seeds.
* **To push the absolute numbers further** (honest ways):
  * the larger backbone (`base_736_s` and `pgz_s` in `EXPERIMENTS`);
  * more epochs (set the same `EPOCHS` for both models).

  Both cost training time. Neither will bring the scores near 0.9 on this data.
* **Method section:** the four steps and equations are in the header of `pgz_yolo.py`. Add the window prior table
  (Section 7), the zoom-crop statistics, and the training settings (epochs, batch, image size, Ultralytics version).
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}, "accelerator": "GPU"},
      "nbformat": 4, "nbformat_minor": 5}
out = HERE / "PGZ_YOLO_small_damage.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("wrote", out)

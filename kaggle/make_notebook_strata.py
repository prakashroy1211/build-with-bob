#!/usr/bin/env python3
"""Generate kaggle/STRATA_YOLO_small_damage.ipynb: STRATA-YOLO (committee self-training with perspective-size-stratified
pseudo-labels and scale-adaptive consensus) for small road damage in Indian street-view images, built on the lessons of
the PF, PGZ, PRISM and SPARC notebooks. Reuses SPARC's committee as the teacher, labels the 1,959 unlabelled official
RDD2022 India test images with it, trains student detectors on train + those images, chooses the final committee on
validation, and reports general and small-object metrics in original image coordinates with paired bootstrap tests.
Resumable across Kaggle sessions, with checkpoints and every intermediate result on Hugging Face.

Self-contained: the notebook carries scripts/yolo_compare.py, pf_yolo.py, pgz_yolo.py, prism_yolo.py, sparc_yolo.py
and strata_yolo.py. Re-run this script after changing them.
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
                      "strata_yolo.py")}
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})


md(r"""
# STRATA-YOLO: committee self-training with perspective-stratified pseudo-labels for small road damage in Indian street-view images

## 1. What the SPARC-YOLO notebook showed (seed 0, Kaggle T4)

All numbers are on the **test** split, in original image pixels (pycocotools). "Small" means under 1 % of the image
area (337 test boxes). GFLOPs are per image, for all passes.

| setting | detectors | passes | GFLOPs | test AP50 | AP50-95 | AP50 small | AP small | F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| baseline: one pass | YOLO26n 736 px | 1 | 7 | 0.455 | 0.171 | 0.345 | 0.112 | 0.488 |
| zoom + flip (PGZ) | YOLO26n | 4 | 29 | 0.480 | 0.185 | 0.366 | 0.119 | 0.494 |
| PRISM, plain fusion | YOLO26s + zoom-trained YOLO26n, flip | 4 | 69 | 0.493 | 0.195 | 0.367 | 0.123 | 0.512 |
| **SPARC (chosen on validation)** | 5 detectors, image + mirror, plain fusion | 10 | 129 | **0.520** | **0.206** | 0.404 | 0.137 | **0.533** |
| SPARC-lite | zoom-trained YOLO26n + YOLO11n, flip | 4 | 31 | 0.494 | 0.190 | 0.366 | 0.119 | 0.525 |
| SPARC, size-routed fusion | the same 5 | 10 | 129 | 0.509 | 0.202 | **0.436** | **0.147** | 0.528 |

The five detectors: YOLO26n 736 px, YOLO26s 736 px, the zoom-trained YOLO26n, YOLO26n trained at 1024 px, YOLO11n.

Paired bootstrap (gain, 95 % interval):
* **SPARC beats everything before it.** +6.4 AP50 [+4.0, +8.9] and +5.8 small AP50 [+1.2, +10.3] over the baseline;
  +2.7 / +3.7 over PRISM's best on test. All significant.
* **The committee is what helps:** +6.9 / +6.6 over its best single member with the same views (significant).
* **The committee is saturated.** On validation the best 4-, 5- and 6-detector subsets are within 0.5 points.
  Removing the 1024 px detector changes nothing (−0.1); removing YOLO11n costs 0.4 points (not significant).
* **Fitting the fusion did not help.** Perspective-routed fusion was worse than the plain mean on test
  (−0.4 AP50, −1.1 small AP50, significant), and every fitted weight stayed close to 1. Routing by plain size gave
  the best small AP50 (0.436), but lost 1.1 AP50, and validation preferred the plain mean.
* **More pixels or capacity do not help one detector.** YOLO26n trained at 1024 px: −2.3 AP50 and −5.2 small AP50
  against 736 px (not significant). Running the 736 px model at 1024 px: −4.1 / −5.7 (significant, worse).

Lessons from all five notebooks:
1. Native resolution (736 px) and looking twice (mirror, zoom) help; warps, a stride-4 head, zoom-crop training,
   1024 px training and a larger model do not.
2. **Several different detectors help most** (+6 to +7 points). With five, the committee is saturated.
3. **Anything fitted on validation beyond a mean failed** (a re-scorer, member weights, routing): about 900 true
   detections in the validation split are too few.
4. Neither model size nor resolution helps one detector, so **the limit is the training data**, not the model.

The next lever is therefore **more training data from the same roads and cameras**. There is such data: the
**1,959 official RDD2022 India test images**. RDD2022 never released their labels, so they are in none of our splits,
and nobody has used them for training here.

## 2. STRATA-YOLO, the proposed method

```
 1,959 unlabelled India images (official RDD2022 test folder)
    │  leave out every near-duplicate frame of a validation or test image (64×64 grey correlation ≥ 0.95)
    ▼
 TEACHER = the SPARC committee (5 detectors, image + mirror, coverage-aware mean)     trained before; not retrained
    │  boxes with fused scores
    ▼
 STRATIFIED PSEUDO-LABELS (new): keep a box when its score ≥ τ[class, stratum]
    stratum = perspective-normalised size z = (log area − typical log area of that class at that image row) / spread
              → "smaller than usual for its row" | "usual" | "larger than usual"   (tertiles of the training boxes)
    τ       = the threshold with the best F1 of the teacher in that stratum, on VALIDATION (the teacher never saw it)
    ▼
 STUDENTS: YOLO26n and YOLO11n, 736 px, trained from COCO weights on train + the pseudo-labelled images,
           with exactly the earlier recipe                                            real-time single models
    ▼
 FINAL COMMITTEE = teachers + students, fused with SCALE-ADAPTIVE CONSENSUS (new): the boxes of SMALL damage are
           grouped at a lower IoU. Members, views and that IoU are chosen on VALIDATION.
```

* **Why the pool.** Lesson 4: data is the limit. The teacher (0.520 AP50) labels far better than one detector (0.455),
  so the students learn from labels close to the committee's quality, on images from the same roads.
* **Why stratified thresholds.** One threshold per class keeps mostly large, near damage: small, far damage gets lower
  scores from every detector (PRISM: about 42 % of the missed small damage is found with the right box but a low
  score). A student trained on such labels learns that small damage is background. STRATA chooses one threshold per
  class and per perspective-normalised size stratum, each the F1-best for its stratum. The student `st_n_glob`, trained
  on labels with one threshold per class, is the ablation.
* **Why scale-adaptive consensus.** A few pixels of disagreement between two detectors are a large share of a small
  box, so their boxes of one small damage often overlap with IoU < 0.55 and form two weak clusters (one of them a
  false positive). Grouping the boxes of small leaders at a lower IoU joins them.
* **Few choices, all on validation (lesson 3).** Per class and stratum one threshold; for the fusion one IoU; the
  members and views. No learnt re-scorer, no weights.
* **Leakage guard.** The pool images that are near-duplicate frames of a validation or test image are left out
  (Section 10 lists them), so no student trains on a copy of a test image, not even with machine labels.

**Closest published work (cite it and say how STRATA differs).**
* Self-training and teacher–student semi-supervised detection: Noisy Student (Xie et al., CVPR 2020), STAC (Sohn et
  al., 2020), Unbiased Teacher (Liu et al., ICLR 2021), Soft Teacher (Xu et al., ICCV 2021), Dense Teacher (Zhou et al.,
  ECCV 2022).
* Adaptive pseudo-label thresholds: Consistent-Teacher (Wang et al., CVPR 2023: per-class thresholds from a Gaussian
  mixture of the scores).
* Scale in semi-supervised detection: Scale-Equivalent Distillation (Guo et al., CVPR 2022), PseCo (Li et al.,
  ECCV 2022).
* Box fusion of several detectors: WBF (Solovyev et al., Image Vis. Comput. 2021).

STRATA differs:
* its thresholds are **stratified by a street-view perspective prior** (size relative to what the training labels show
  at that image row), not by class alone or by raw size, and each is the F1-best on held-out validation labels;
* its teacher is a **committee of different detectors** with coverage-aware fusion, used offline, and the students
  join the committee afterwards;
* it **guards against near-duplicate frames** between the unlabelled pool and the test split;
* its fusion uses a **lower IoU for small boxes**;
* every claim is tested with **paired bootstraps** on the same test images, and cost is reported next to accuracy.

Search the literature once more before you write "first" (see Section 16).

## 3. What is run

| detector | what | training |
|---|---|---|
| `base_736`, `s_736`, `pgz_n`, `hr_1024`, `v11_736` | the SPARC committee (the teacher) | **reused** from the SPARC notebook (or earlier ones) |
| `st_n` | **student** YOLO26n, 736 px, train + pool with **stratified** pseudo-labels | **trained here**, about 2–2.5 h |
| `st_v11` | **student** YOLO11n, 736 px, the same labels | **trained here**, about 2–2.5 h |
| `st_n_glob` | ablation: YOLO26n, 736 px, pool labels with **one threshold per class** | **trained here**, about 2–2.5 h |

1. **The pool and its pseudo-labels** (Section 10): near-duplicates left out; the teacher's thresholds per class and
   stratum on validation; how good these labels are on validation, per stratum, against one threshold per class.
2. **Single models** with the PGZ code: `glance` (one pass) and `pgz` (zoom + flip). The students against `base_736`
   and `v11_736` answer "does self-training help one real-time detector?".
3. **STRATA search on validation:** every subset of the teachers and students × views (`flip`, `pgz`), plain fusion;
   then the scale-adaptive consensus (`SEARCH["sac"]`) for the best `SEARCH["sac_top"]` of them. The best by
   mean(AP50, AP50 small) is **`strata`**; the best under `LITE_GFLOPS` is **`strata_lite`**.
4. **Ablations**, every one on the same test images:

| setting | what changes |
|---|---|
| `sparc_prev` | the teacher alone: SPARC's choice, re-run here (should give 0.520) |
| `strata_no_students` | `strata` without the students |
| `strata_students` | the students alone (with `strata`'s views and fusion) |
| `strata_sac_off` / `strata_sac_on` | without / with the scale-adaptive consensus |
| `strata_size` | `strata` with size-routed fusion (SPARC's best small AP50) |
| `strata_single` | the best single member with the same views |
| `st_n` vs `st_n_glob` | stratified vs one-per-class pseudo-label thresholds |

5. **Paired bootstrap** (1000 resamples of the test images) for every claim; cost; time per image; examples.

## 4. What to expect, honestly
**Scores of about 0.9 are not reachable on RDD2022 India with an honest protocol** (test images never seen in
training or fitting, no image in two splits, COCO-style AP in original pixels). Crack boxes are ambiguous: two careful
annotators draw them differently, and that caps every model. Published results on RDD2022 India are in the same range
as ours. The best so far is **0.520 test AP50 and 0.404 AP50 on small damage** (SPARC). A realistic hope for STRATA
is **one to three points more for one real-time detector** (the student against the baseline) and **up to about one
to two points more for the committee**. If the bootstrap confirms it, that is a solid, publishable result. If STRATA
does not win, the tables show it, and the ablations say which part failed. Papers that report about 0.9 on road damage
usually report validation scores, precision at one threshold, or data with copies across splits.

## 5. How to run
1. Settings: **Accelerator GPU** (T4 or P100), **Internet on**.
2. Add-ons → Secrets: **`HF_TOKEN`** (a Hugging Face token with **write** access), switched on for this notebook.
   It is the same token as for the earlier notebooks: it also reads their repos and the official India zip.
3. **Save Version → Save & Run All** (or **Run All** in an open session).

**Stopping and resuming.** Everything is saved to a private Hugging Face repo, `<your HF user>/rdd-india-strata-yolo`:
* the training checkpoint (`last.pt`) of the student in training, every `SYNC_MINUTES` and whenever training stops;
* the list of pool images, the teacher's predictions on them and the pseudo-labels;
* the cached predictions of every detector; the validation search, even half-done; every evaluated setting.

Training stops by itself before the session limit. If the session is killed, at most `SYNC_MINUTES` of training is
lost. **Run the notebook again, in a new session or the same one, and it continues where it stopped.** Finished steps
are skipped; a half-trained student continues from its last saved epoch, on the same pseudo-labels.

**Time on a T4:**

| step | time |
|---|---|
| copying the teacher detectors | a few minutes |
| the pool: download (0.7 GB), near-duplicate check, teacher predictions | 15–25 min |
| `st_n`, `st_v11`, `st_n_glob` training | about 2–2.5 h each |
| cached predictions (3 students) | about 15 min |
| single-model evaluation and timing | about 40 min |
| STRATA search on validation (CPU) | 20–40 min |
| STRATA evaluation and timing | about 30 min |

In total about 9–11 h: one or two runs of the notebook.
""")

code(r"""
# ---------------- CONFIG ----------------
HF_DATASET   = "aiswarya9302/RDD2022_India_2class_balance"   # the same 2-class data as before
DATA_ZIP     = "RDD2022_India_2class.zip"
POOL_DATASET = "aiswarya9302/RDD_Official_Dataset"           # the official RDD2022 India release
POOL_ZIP     = "RDD2022_India_Official.zip"                  # its India/test/images: 1,959 images without labels
POOL_PART    = ["test", "images"]                            # the folder inside the zip that holds the pool
NEAR_DUP_R   = 0.95   # a pool image this similar to a validation or test image (64x64 grey correlation) is left out
SPARC_REPO = "auto"   # the SPARC-YOLO notebook's repo (the teacher);    "auto" = <HF user>/rdd-india-sparc-yolo
PRISM_REPO = "auto"   # fallbacks for the teacher's detectors;           "auto" = <HF user>/rdd-india-prism-yolo
PGZ_REPO   = "auto"   #                                                  "auto" = <HF user>/rdd-india-pgz-yolo
PF_REPO    = "auto"   #                                                  "auto" = <HF user>/rdd-india-pf-yolo
CKPT_REPO  = "auto"   # this notebook's private repo;                    "auto" = <HF user>/rdd-india-strata-yolo
MODELS = {"yolo26n": "yolo26n.pt", "yolo26s": "yolo26s.pt", "yolo11n": "yolo11n.pt", "yolov8n": "yolov8n.pt"}

# the detectors, prepared one after another in this order.
#   teacher: from the SPARC notebook (reuse: where a finished copy may be taken from; reuse_only: never trained here)
#   student: trained here on train + the pool labelled by the teacher (labels: which pseudo-labels, see PSEUDO)
#   ablation: a student that only answers an ablation question (not offered to the committee search)
MEMBERS = {
    "base_736":  {"model": "yolo26n", "imgsz": 736, "batch": 32, "role": "teacher",
                  "reuse": ["sparc:base_736", "prism:base_736", "pgz:base_736", "pf:base_736"]},
    "s_736":     {"model": "yolo26s", "imgsz": 736, "batch": 16, "role": "teacher",
                  "reuse": ["sparc:s_736", "prism:s_736"], "reuse_only": True},
    "pgz_n":     {"model": "yolo26n", "imgsz": 736, "batch": 32, "role": "teacher",
                  "reuse": ["sparc:pgz_n", "prism:pgz_n", "pgz:pgz"], "reuse_only": True},
    "hr_1024":   {"model": "yolo26n", "imgsz": 1024, "batch": 16, "role": "teacher", "reuse": ["sparc:hr_1024"],
                  "reuse_only": True},
    "v11_736":   {"model": "yolo11n", "imgsz": 736, "batch": 32, "role": "teacher", "reuse": ["sparc:v11_736"],
                  "reuse_only": True},
    "st_n":      {"model": "yolo26n", "imgsz": 736, "batch": 32, "role": "student", "labels": "strata"},   # NEW
    "st_v11":    {"model": "yolo11n", "imgsz": 736, "batch": 32, "role": "student", "labels": "strata"},   # NEW
    "st_n_glob": {"model": "yolo26n", "imgsz": 736, "batch": 32, "role": "ablation", "labels": "global"},  # NEW
    # another student family (about 2.5 h on a T4); remove the # to add it:
    # "st_v8": {"model": "yolov8n", "imgsz": 736, "batch": 32, "role": "student", "labels": "strata"},
}
SEED = 0

# the teacher: "auto" = the SPARC notebook's choice on validation (its members and views, plain fusion);
# or for example {"members": ["base_736", "s_736", "pgz_n", "hr_1024", "v11_736"], "views": "flip"}
TEACHER_SETTING = "auto"
# pseudo-labels: one threshold per class and stratum ("persp": perspective-normalised size; "size": plain size;
# "class": one per class), each the F1-best of the teacher on validation
PSEUDO = {"strata": {"strata": "persp"}, "global": {"strata": "class"}}
PL_COMMON = {"t_min": 0.05, "t_max": 0.95, "max_boxes": 50, "keep_empty": True}

# inference: the zoom windows (as in PGZ-YOLO) and the clusters (as in PRISM / SPARC)
INFER = {"lam": 0.5, "tau": 0.15, "cand_area": 0.02, "cand_min": 0.02, "cand_cap": 0.5, "zoom_max_area": 0.03,
         "fuse_iou": 0.55, "border": 0.01}
PGZ_SETTING = "auto"   # K, w_zoom and flip chosen on validation by the PGZ notebook; "auto" = read from PGZ_REPO
SPARC = {"max_clusters": 150, "folds": 5, "sweeps": 3, "tol": 1e-4,
         "w_grid": [0.0, 0.25, 0.5, 1.0, 2.0, 4.0], "gamma_grid": [0.5, 0.7, 0.85, 1.0, 1.2, 1.5]}
GATE_BINS = 3          # strata: tertiles of the training boxes
SEARCH = {"views": ["flip", "pgz"], "sac": [0.45, 0.35], "sac_top": 6}   # sac: IoU for grouping small boxes
LITE_GFLOPS = 40.0     # STRATA-lite: the best setting with at most this many GFLOPs per image
SPEED_STRATA = ["strata", "strata_lite", "strata_single"]   # settings whose time per image is measured

# training: the same recipe as the earlier notebooks (batch per detector above)
EPOCHS, PATIENCE, WORKERS, CACHE = 100, 30, 4, "ram"   # "ram" falls back to no cache when memory is short
EXTRA_TRAIN_ARGS = {}

SESSION_HOURS = 11.5
SYNC_MINUTES  = 10
LATENCY_GPU_IMAGES, LATENCY_CPU_IMAGES = 100, 20
BOOTSTRAP = 1000

# advanced
DEVICE = 0
DATA_DIR = "/tmp/rdd_data"
POOL_DIR = "/tmp/rdd_pool"
STUDENT_DIR = "/tmp/strata_students"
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
import strata_yolo as st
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
SPARC_REPO, PRISM_REPO = auto(SPARC_REPO, "rdd-india-sparc-yolo"), auto(PRISM_REPO, "rdd-india-prism-yolo")
PGZ_REPO, PF_REPO = auto(PGZ_REPO, "rdd-india-pgz-yolo"), auto(PF_REPO, "rdd-india-pf-yolo")
CKPT_REPO = auto(CKPT_REPO, "rdd-india-strata-yolo")
api.create_repo(CKPT_REPO, repo_type="model", private=True, exist_ok=True)
print("teacher from", SPARC_REPO, "(fallbacks:", PRISM_REPO, PGZ_REPO, PF_REPO + ")",
      "| this notebook saves to the private repo", CKPT_REPO)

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
* **Strata:** the perspective-normalised size of a box is z = (log area − typical log area at its row) / spread. The
  stratum edges are the tertiles of z over the training boxes (also used by SPARC's routing).""")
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
print("strata edges: perspective z", np.round(GATE_EDGES["persp"], 3).tolist(),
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
    b.set_title("Strata: smaller than usual | usual | larger", loc="left", color=INK)
    b.legend(frameon=False)
    fig.tight_layout(); fig.savefig(FIG / "perspective_prior_and_strata.png", dpi=150, bbox_inches="tight"); plt.show()

show_priors()
(FIG / "priors.json").write_text(json.dumps({"road_prior": PRIOR.round(4).tolist(), "perspective": PERSP.summary(),
                                             "strata_edges": GATE_EDGES}, indent=1))
""")

md("""## 8. Plan

Detectors: `new` = not started; `partial` = continues from its last epoch; `trained` = done. `cache` lists the cached
predictions (`val`, `test`, and for the teachers `pool`).""")
code(r"""
RUNS = W / "runs"
sync = yc.HubSync(api, CKPT_REPO, W, every_min=SYNC_MINUTES)
SRC = {"sparc": yc.HubSync(api, SPARC_REPO, W / "_sparc", every_min=1e9),
       "prism": yc.HubSync(api, PRISM_REPO, W / "_prism", every_min=1e9),
       "pgz": yc.HubSync(api, PGZ_REPO, W / "_pgz", every_min=1e9),
       "pf": yc.HubSync(api, PF_REPO, W / "_pf", every_min=1e9)}
ITEMS = {s: yc.split_items(DATA, s) for s in ("val", "test")}
SMALL_PX2 = 0.01 * float(np.median([it["W"] * it["H"] for it in ITEMS["test"]]))
SRUN = f"strata_s{SEED}"          # the STRATA results live in runs/strata_s0/
ROLE = {m: e["role"] for m, e in MEMBERS.items()}

def run_of(member):
    return f"{member}_s{SEED}"

def weights_path(member):
    return RUNS / run_of(member) / "weights" / "best.pt"

def hub_has(path):
    return path in sync.files()

def plan_table():
    sync.files(refresh=True)
    for m, e in MEMBERS.items():
        run = run_of(m)
        st_ = yc.run_status(run, RUNS / run, sync.files())
        cache = ",".join(s for s in ("val", "test", "pool")
                         if hub_has(f"{run}/eval/raw_{s}.npz") or (RUNS / run / "eval" / f"raw_{s}.npz").exists())
        how = ("reused" if e.get("reuse_only") else "reused or trained" if e.get("reuse")
               else f"trained here ({e.get('labels')} labels)")
        print(f"{m:10s} {e['role']:8s} {e['model']:8s} {e['imgsz']:4d} px  batch {e.get('batch', '-')!s:>3s}  "
              f"{how:28s} {st_:10s} cache: {cache or '-'}")
    pls = [v for v in PSEUDO if hub_has(f"{SRUN}/pseudo/{v}.json")]
    n_set = sum(1 for f in sync.files() if f.startswith(f"{SRUN}/eval/") and f.endswith("/metrics.json"))
    print(f"pool list: {'done' if hub_has(f'{SRUN}/pool.json') else 'not done'}; pseudo-labels: "
          f"{', '.join(pls) or 'none yet'}; STRATA search: "
          f"{'done' if hub_has(f'{SRUN}/selection.json') else 'not done'}; {n_set} settings evaluated")

plan_table()
""")

md("""## 9. The teacher's detectors: copy them, cache their predictions (GPU)

Each teacher detector is copied from the SPARC notebook's repo (or an earlier one) with its cached predictions on
validation and test. A missing cache is made again: one pass over the split covers the whole image, the mirror
image and all 9 windows. Every setting is later replayed from these caches on the CPU.""")
code(r"""
CFG = dict(runs=str(RUNS), epochs=EPOCHS, workers=WORKERS, device=DEVICE, patience=PATIENCE, cache=CACHE,
           extra_train_args=EXTRA_TRAIN_ARGS, min_minutes=STOP_MARGIN_MIN)

def run_cfg(e):
    return {**CFG, "seed": SEED, "imgsz": e["imgsz"], "batch": e["batch"], "data": str(DATA),
            "cache": e.get("cache", CACHE)}

def ensure_info(run, member, e):
    info = RUNS / run / "run_info.json"
    if info.exists() or sync.download(f"{run}/run_info.json", info):
        return json.loads(info.read_text())
    info.parent.mkdir(parents=True, exist_ok=True)
    info.write_text(json.dumps({"member": member, "seed": SEED, **e, "spec": MODELS[e["model"]]}, indent=1))
    sync.push(RUNS / run, run, ["run_info.json"], f"{run}: settings", block=True)
    return json.loads(info.read_text())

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

def stopped(ex, what="Everything so far"):
    global FINISHED
    FINISHED = False
    print(f"\nSTOPPED: {ex}\n{what} is saved on Hugging Face ({CKPT_REPO}). "
          "Run the notebook again (Save & Run All) to continue from here.")

ACTIVE, FINISHED = [], True
for member, e in MEMBERS.items():
    if e["role"] != "teacher":
        continue
    run = run_of(member)
    try:
        status = yc.run_status(run, RUNS / run, sync.files())
        if status == "new" and e.get("reuse") and try_reuse(member, e):
            status = "trained"
        if status == "new" and e.get("reuse_only"):
            print(f"{member}: no finished copy with the same settings in {', '.join(e['reuse'])}; left out "
                  "(this detector is only reused, never trained here)")
            continue
        ensure_info(run, member, e)
        yc.fetch_run(sync, run, RUNS / run, status)
        if status in ("new", "partial"):
            yc.train_run(run, MODELS[e["model"]], run_cfg(e), sync, deadline=DEADLINE)
        cache_run(member)
        ACTIVE.append(member)
        print(f"{member}: ready")
    except yc.SessionLimit as ex:
        stopped(ex)
        break
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
sync.wait()
TEACHERS = [m for m in ACTIVE if ROLE[m] == "teacher"]
print("\nteacher detectors ready:", TEACHERS)
""")

md("""## 10. The unlabelled pool and its pseudo-labels

1. The official India zip is downloaded and its `test/images` folder unpacked: the pool.
2. Every pool image that is a **near-duplicate frame of a validation or test image** is left out (the list is printed).
3. The **teacher** is SPARC's committee as chosen on validation by the SPARC notebook (its members and views; plain
   fusion). Its detectors look at every pool image (whole image and mirror image).
4. **Thresholds** per class and stratum (or per class only, for the ablation), each the F1-best of the teacher on the
   **validation** split. A box of the teacher becomes a pseudo-label when its fused score reaches the threshold of its
   class and stratum.
5. Table 0 shows how good such labels are, on validation, per stratum: precision and recall of the teacher's kept boxes.
   (The thresholds were chosen on the same validation images, so these numbers are a little optimistic; they compare
   the two kinds of thresholds fairly, because both were chosen the same way.)

Everything is saved on Hugging Face, so a new session reuses the same pseudo-labels.""")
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

def base_cfg():
    return {**INFER, "K": PGZ_CFG["K"], "w_zoom": PGZ_CFG["w_zoom"], **SPARC, "gate_edges": GATE_EDGES, "seed": SEED}

def teacher_setting():
    if TEACHER_SETTING != "auto":
        return sp.sparc_cfg({**base_cfg(), "views": "flip", **TEACHER_SETTING, "fusion": "uniform"})
    p = W / "_sparc" / f"sparc_s{SEED}" / "selection.json"
    sel = None
    if p.exists() or SRC["sparc"].download(f"sparc_s{SEED}/selection.json", p):
        sel = json.loads(p.read_text())
    else:
        print("the SPARC notebook's choice was not found; the teacher is every teacher detector, image + mirror")
    return st.teacher_cfg(sel, TEACHERS, base_cfg())

NAMES = PGZ_CFG = TEACHER = POOL = None
PL, POOL_FILES, TD = {}, None, {}
POOL_JSON = RUNS / SRUN / "pool.json"

def pool_images():
    # the unlabelled images on this machine (downloaded and unpacked once per session, only when needed)
    global POOL_FILES
    if POOL_FILES is None:
        d = Path(POOL_DIR) / "images"
        files = sorted(p for p in d.glob("*") if p.suffix.lower() in st.IMG_EXT) if d.exists() else []
        if not files:
            inp = Path("/kaggle/input")
            zips = sorted(inp.glob("**/" + POOL_ZIP)) if inp.exists() else []
            z = zips[0] if zips else hf_download(POOL_DATASET, POOL_ZIP)
            print("unpacking the unlabelled images from", z)
            files = st.extract_pool(z, d, tuple(p.lower() for p in POOL_PART))
            if str(z).startswith(str(W)):
                os.remove(z)   # free disk
            if not files:
                raise RuntimeError(f"no images under {'/'.join(POOL_PART)} in {POOL_ZIP}")
        POOL_FILES = {f.stem: f for f in files}
    return POOL_FILES

def pool_list():
    # the pool without the near-duplicates of validation and test images (made once, saved on the hub)
    key = hashlib.sha1(json.dumps([POOL_DATASET, POOL_ZIP, POOL_PART, NEAR_DUP_R,
                                   [it["stem"] for it in ITEMS["val"] + ITEMS["test"]]]).encode()).hexdigest()[:10]
    if not POOL_JSON.exists():
        sync.download(f"{SRUN}/pool.json", POOL_JSON)
    if POOL_JSON.exists():
        p = json.loads(POOL_JSON.read_text())
        if p.get("key") == key:
            return p
    need_time("preparing the unlabelled images", 10)
    items = st.pool_items(list(pool_images().values()))
    n_ref = len(ITEMS["val"]) + len(ITEMS["test"])
    print(f"{len(items)} unlabelled images; looking for near-duplicates of the {n_ref} validation and test images")
    kept, dropped = st.filter_pool(items, ITEMS["val"] + ITEMS["test"], NEAR_DUP_R)
    p = {"key": key, "source": f"{POOL_DATASET}/{POOL_ZIP}", "images": len(items), "r_min": NEAR_DUP_R,
         "kept": [[it["stem"], it["W"], it["H"]] for it in kept], "dropped": dropped}
    POOL_JSON.parent.mkdir(parents=True, exist_ok=True)
    POOL_JSON.write_text(json.dumps(p, indent=1))
    sync.push(RUNS / SRUN, SRUN, ["pool.json"], "STRATA: the unlabelled pool", block=True)
    return p

def pool_items_here():
    files = pool_images()
    missing = [s for s, *_ in POOL["kept"] if s not in files]
    if missing:
        raise RuntimeError(f"{len(missing)} pool images listed on the hub are not in {POOL_ZIP} (e.g. {missing[:3]})")
    return [{"file": str(files[s]), "stem": s, "W": w, "H": h, "boxes": []} for s, w, h in POOL["kept"]]

def pool_raw(member):
    # the teacher detector's predictions on the pool (whole image and mirror; the windows too if the teacher zooms)
    run, e = run_of(member), MEMBERS[member]
    need_win = TEACHER["views"] in ("pgz", "all")
    stems = [s for s, *_ in POOL["kept"]]
    p = RUNS / run / "eval" / "raw_pool.npz"
    if not p.exists():
        sync.download(f"{run}/eval/raw_pool.npz", p)
    if p.exists():
        try:
            r = pgz.load_raw(p)
            win_ok = (len(r["windows"]) == len(WINDOWS) and np.allclose(r["windows"], WINDOWS)) if need_win else True
            if r["stems"] == stems and r["meta"].get("imgsz") == e["imgsz"] and r["meta"].get("flip") and win_ok:
                return r
        except Exception as ex:
            print(f"{run}: cannot read the cached pool predictions ({type(ex).__name__}); making them again")
        p.unlink()
    need_time(f"the pool predictions of {run}")
    from ultralytics import YOLO
    print(f"{run}: predicting the {len(stems)} pool images at {e['imgsz']} px")
    raw = pgz.predict_raw(YOLO(str(weights_path(member))), pool_items_here(), e["imgsz"], DEVICE,
                          WINDOWS if need_win else [], flip=True, border=INFER["border"])
    pgz.save_raw(raw, p)
    sync.push(RUNS / run, run, ["eval/raw_pool.npz"], f"{run}: pool predictions cached", block=True)
    return raw

def teacher_split(split):
    # the teacher's clusters on a split ("val" with ground truth, or "pool")
    if split not in TD:
        if split == "pool":
            raws = [pool_raw(m) for m in TEACHER["members"]]
            TD[split] = (sp.build_split(raws, WINDOWS, PRIOR, PERSP, TEACHER, None, NAMES, log=print), raws)
        else:
            raws = [raws_of(m)[split] for m in TEACHER["members"]]
            TD[split] = (sp.build_split(raws, WINDOWS, PRIOR, PERSP, TEACHER, ITEMS[split], NAMES, log=print), raws)
    return TD[split]

def make_pseudo(variant):
    pcfg = st.pl_cfg({**PL_COMMON, **PSEUDO[variant]})
    stems = [s for s, *_ in POOL["kept"]]
    key = st.pl_key(pcfg, TEACHER, stems, GATE_EDGES)
    p = RUNS / SRUN / "pseudo" / f"{variant}.json"
    if not p.exists():
        sync.download(f"{SRUN}/pseudo/{variant}.json", p)
    if p.exists():
        d = json.loads(p.read_text())
        if d.get("key") == key:
            return d
        print(f"pseudo-labels '{variant}': the teacher, the pool or the settings changed; making them again")
    need_time(f"the pseudo-labels '{variant}'", 10)
    Dv, _ = teacher_split("val")
    Dp, rawp = teacher_split("pool")
    T = st.choose_thresholds(Dv, ITEMS["val"], PERSP, pcfg, GATE_EDGES)
    L = st.pseudo_labels(Dp, T, rawp[0]["W"], rawp[0]["H"], pcfg)
    d = {"key": key, "variant": variant, "cfg": pcfg, "teacher": TEACHER, "thresholds": T,
         "quality_val": st.label_quality(Dv, ITEMS["val"], T, PERSP, "persp", GATE_EDGES, NAMES),
         "stats_pool": st.label_stats(L, PERSP, "persp", GATE_EDGES, Dv["classes"], NAMES),
         "images": len(L), "images_with_labels": sum(1 for v in L.values() if v),
         "boxes": sum(len(v) for v in L.values()), "labels": L}
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d, default=float))
    sync.push(RUNS / SRUN, SRUN, [f"pseudo/{variant}.json"], f"STRATA: pseudo-labels '{variant}'", block=True)
    return d

if TEACHERS:
    try:
        NAMES = names_of(TEACHERS[0])
        PGZ_CFG = pgz_setting()
        TEACHER = teacher_setting()
        print("teacher:", sp.describe(TEACHER))
        POOL = pool_list()
        print(f"pool: {POOL['images']} official test images; {len(POOL['dropped'])} left out as near-duplicates of a "
              f"validation or test image (correlation >= {POOL['r_min']}); {len(POOL['kept'])} used")
        if POOL["dropped"]:
            display(pd.DataFrame(POOL["dropped"]).rename(columns={"stem": "pool image", "near": "near-duplicate of",
                                                                  "r": "correlation"}).head(40))
        for variant in PSEUDO:
            PL[variant] = make_pseudo(variant)
            T = PL[variant]["thresholds"]
            print(f"pseudo-labels '{variant}': {PL[variant]['boxes']} boxes on {PL[variant]['images_with_labels']} "
                  f"of {PL[variant]['images']} images; thresholds (rows: classes, columns: strata):",
                  np.round(T["thr"], 3).tolist())
        q = pd.concat([pd.DataFrame(PL[v]["quality_val"]).assign(thresholds=v) for v in PL])
        q = q.pivot_table(index=["class", "stratum"], columns="thresholds",
                          values=["ground truth", "pseudo-labels", "precision", "recall"], sort=False)
        print("\nTable 0: the teacher's kept boxes on VALIDATION, per class and stratum "
              "(strata = stratified thresholds; global = one threshold per class)")
        display(q.round(3))
    except yc.SessionLimit as ex:
        stopped(ex)
    sync.wait()
else:
    print("no teacher detector is ready (see above); run the notebook again")
""")

md("""## 11. Students: train them on train + the pseudo-labelled pool (GPU)

Each student is trained from the COCO weights, with exactly the recipe of the earlier detectors (epochs, patience,
image size, batch, seed). Its training data is the 2-class training split plus the pool images with their
pseudo-labels; validation and test are unchanged. The checkpoint goes to Hugging Face every `SYNC_MINUTES` and when the
session is about to end. Run the notebook again and a half-trained student continues from its last epoch.""")
code(r"""
def student_data(variant):
    pl = PL[variant]
    return st.write_student_data(DATA, pool_images(), pl["labels"], Path(STUDENT_DIR) / variant, pl["key"], pl["cfg"])

if FINISHED and PL:
    for member, e in MEMBERS.items():
        if e["role"] not in ("student", "ablation"):
            continue
        run, variant = run_of(member), e["labels"]
        if variant not in PL:
            print(f"{member}: its pseudo-labels '{variant}' are not in PSEUDO; left out")
            continue
        try:
            status = yc.run_status(run, RUNS / run, sync.files())
            info = ensure_info(run, member, {**e, "pseudo_key": PL[variant]["key"]})
            if info.get("pseudo_key") != PL[variant]["key"]:
                print(f"WARNING {member}: it was trained (or started) on other pseudo-labels than the current ones. "
                      f"To train it again on the current ones, delete the folder {run} in {CKPT_REPO}.")
            yc.fetch_run(sync, run, RUNS / run, status)
            if status in ("new", "partial"):
                need_time(f"training {run}", STOP_MARGIN_MIN)
                yml = student_data(variant)
                print(f"{member}: train split + {json.loads((yml.parent / 'done.json').read_text())['images']} pool "
                      f"images with '{variant}' pseudo-labels")
                yc.train_run(run, MODELS[e["model"]], {**run_cfg(e), "data": str(yml)}, sync, deadline=DEADLINE)
            cache_run(member)
            ACTIVE.append(member)
            print(f"{member}: ready")
        except yc.SessionLimit as ex:
            stopped(ex)
            break
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    sync.wait()
elif not PL:
    print("the pseudo-labels are not ready (see above); run the notebook again")
print("\nALL DETECTORS READY:" if FINISHED else "\nNOT FINISHED YET (run the notebook again); ready so far:", ACTIVE)
""")

md("""## 12. Single models (the PGZ code)

Each detector alone, in two ways: `glance` (one pass) and `pgz` (zoom + flip, the PGZ notebook's choice on validation).
The main questions: is the student better than the same detector trained on the labelled images only (`st_n` vs
`base_736`, `st_v11` vs `v11_736`), and do stratified thresholds beat one threshold per class (`st_n` vs `st_n_glob`)?

All metrics are pycocotools in **original image pixels**: AP50, AP75, AP50-95 and AR; per class; small / medium /
large, by COCO area and by share of the image. Precision, recall and F1 are at the confidence that maximises F1 **on
validation**. The time per image covers the whole pipeline at batch 1 (GPU FP16, CPU FP32).""")
code(r"""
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

SINGLE = None
if ACTIVE and PGZ_CFG is not None:
    SINGLE = {"glance": pgz.infer_cfg({**INFER, "policy": "none", "flip": False}), "pgz": PGZ_CFG}
    try:
        for member in ACTIVE:
            for sname, cfg in SINGLE.items():
                eval_single(member, sname, cfg)
            print(f"{member}: single-model settings evaluated")
    except yc.SessionLimit as ex:
        stopped(ex)
    sync.wait()
""")

md("""## 13. STRATA: choose the setting on VALIDATION (CPU)

1. Every subset of the ready teachers and students × views, with plain fusion (PRISM's coverage-aware mean), on
   validation.
2. The scale-adaptive consensus (small boxes grouped at the IoUs in `SEARCH["sac"]`) for the best `SEARCH["sac_top"]`.
3. The best setting by mean(AP50, AP50 small) becomes **`strata`**; the best with at most `LITE_GFLOPS` GFLOPs per
   image becomes **`strata_lite`**. The ablations change one part of `strata` at a time.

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
        print(f"building {split} clusters: {sp.describe(cfg)}")
        DCACHE[k] = sp.build_split([raws_of(m)[split] for m in cfg["members"]], WINDOWS, PRIOR, PERSP, cfg,
                                   ITEMS[split], NAMES, log=print)
    return DCACHE[k]

def gflops():
    return {m: cost_of(m)["GFLOPs_per_pass"] for m in ACTIVE}

def candidates():
    return [m for m in ACTIVE if ROLE[m] in ("teacher", "student")]

def search_key(members):
    return hashlib.sha1(json.dumps([SEARCH, SPARC, INFER, PGZ_CFG, SEED, GATE_EDGES, LITE_GFLOPS, TEACHER,
                                    {m: MEMBERS[m] for m in members},
                                    {v: PL[v]["key"] for v in PL}], sort_keys=True, default=str)
                        .encode()).hexdigest()[:10]

def ablations(P, rows, members):
    # the settings evaluated on test: strata, strata_lite and one change of strata at a time
    c = lambda **kw: sp.sparc_cfg({**P, **kw})
    S = {"strata": P}
    lite = [r for r in rows.values() if r["GFLOPs/img"] <= LITE_GFLOPS]
    if lite:
        S["strata_lite"] = sp.sparc_cfg(max(lite, key=lambda r: r["score"])["cfg"])
    S["sparc_prev"] = TEACHER
    teachers = [m for m in P["members"] if ROLE[m] == "teacher"]
    students = [m for m in members if ROLE[m] == "student"]
    if teachers and len(teachers) < len(P["members"]):
        S["strata_no_students"] = c(members=teachers)
    if students:
        S["strata_students"] = c(members=students)
    S["strata_sac_off"] = c(fuse_iou_small=None)
    sac = [r for r in rows.values() if r.get("small-box IoU") is not None]
    if P.get("fuse_iou_small") is not None:
        S["strata_sac_on"] = P
    elif sac:
        S["strata_sac_on"] = c(fuse_iou_small=max(sac, key=lambda r: r["score"])["small-box IoU"])
    S["strata_size"] = c(fusion="size")
    if len(P["members"]) > 1:
        singles = [r for r in rows.values() if "+" not in r["members"] and r["views"] == P["views"]
                   and r.get("small-box IoU") is None]
        if singles:
            S["strata_single"] = c(members=max(singles, key=lambda r: r["score"])["cfg"]["members"])
    keep, alias = {}, {}
    for name, cfg in S.items():     # one entry per distinct setting; the other names point to it
        k = sp.cfg_key(cfg)
        first = next((n for n, x in keep.items() if sp.cfg_key(x) == k), None)
        if first is None:
            keep[name] = cfg
        alias[name] = first or name
    return keep, alias

def choose_strata(members):
    key = search_key(members)
    if not SEL.exists():
        sync.download(f"{SRUN}/selection.json", SEL)
    if SEL.exists():
        s = json.loads(SEL.read_text())
        if s.get("key") == key:
            return s
        print("the detectors or the search settings changed; searching again")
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
            need_time("the STRATA search on validation", 10)
            D = data_for(cfg, "val")
            out = sp.run_setting(cfg, D)
            q = pgz.quick_scores(ITEMS["val"], out["preds_val"], NAMES, SMALL_PX2)
            cost = pr.cost_of(cfg, D["windows_per_image"], gfl)
            rows[k] = {"setting": sp.describe(cfg), "members": "+".join(cfg["members"]), "views": cfg["views"],
                       "small-box IoU": cfg.get("fuse_iou_small"),
                       "students": sum(ROLE[m] == "student" for m in cfg["members"]),
                       "val AP50": q["AP50"], "val AP50 small": q["AP50_small"], "score": pgz.selection_score(q),
                       "passes/img": cost["passes_per_image"], "GFLOPs/img": cost["GFLOPs_per_image"], "cfg": cfg}
            PART.parent.mkdir(parents=True, exist_ok=True)
            PART.write_text(json.dumps({"key": key, "rows": rows}, indent=1, default=float))
            sync.maybe_push(RUNS / SRUN, SRUN, ["selection_partial.json"], "STRATA search: partial")
            print(f"  {rows[k]['setting']:90s} val AP50 {q['AP50']:.4f}  small {q['AP50_small']:.4f}")
        return rows[k]
    t0 = time.time()
    for cfg in sp.grid(members, SEARCH["views"], ["uniform"], base_cfg()):
        score(cfg)
    plain = sorted((r for r in rows.values() if r["small-box IoU"] is None), key=lambda r: -r["score"])
    for r in plain[:SEARCH["sac_top"]]:
        for v in SEARCH["sac"]:
            score(sp.sparc_cfg({**r["cfg"], "fuse_iou_small": v}))
    best = max(rows.values(), key=lambda r: r["score"])
    P = sp.sparc_cfg(best["cfg"])
    settings, alias = ablations(P, rows, members)
    s = {"key": key, "chosen_on": "validation", "score": "mean of val AP50 and val AP50 small", "members": members,
         "proposed": P, "settings": settings, "alias": alias, "names": NAMES, "seconds": round(time.time() - t0),
         "table": [{k: v for k, v in r.items() if k != "cfg"} for r in rows.values()]}
    SEL.write_text(json.dumps(s, indent=1, default=float))
    sync.push(RUNS / SRUN, SRUN, ["selection.json", "selection_partial.json"], "STRATA setting chosen on validation",
              block=True)
    return s

if FINISHED and ACTIVE and TEACHER is not None:
    try:
        S_ = choose_strata(candidates())
        SSETTINGS, ALIAS = S_["settings"], S_["alias"]
        tab = pd.DataFrame(S_["table"]).sort_values("score", ascending=False)
        display(tab.drop(columns=["setting"]).round(4).reset_index(drop=True).head(25))
        print("\nSTRATA setting (chosen on validation):", sp.describe(S_["proposed"]))
        print("evaluated on test next:", ", ".join(SSETTINGS))
    except yc.SessionLimit as ex:
        stopped(ex, "The search so far")
    sync.wait()
else:
    print("the detectors are not all ready yet (see above); run the notebook again")
""")

md("""## 14. STRATA: evaluate on validation and test, and time the pipeline

Each setting is scored on validation and test (a routed fusion is fitted on validation; its validation numbers are
out-of-fold). The time per image covers every pass of every detector, the window choice and the clustering.""")
code(r"""
def strata_models(cfg):
    from ultralytics import YOLO
    return [YOLO(str(weights_path(m))) for m in cfg["members"]]

def evaluate_strata():
    ev = RUNS / SRUN / "eval"
    gfl = gflops()
    for sname, cfg in SSETTINGS.items():
        mp = ev / sname / "metrics.json"
        if not mp.exists():
            sync.download(f"{SRUN}/eval/{sname}/metrics.json", mp)
        if not (mp.exists() and json.loads(mp.read_text()).get("config_key") == sp.cfg_key(cfg)):
            need_time(f"evaluating STRATA {sname}", 15)
            Dv, Dt = data_for(cfg, "val"), data_for(cfg, "test")
            out = sp.run_setting(cfg, Dv, Dt)
            stats = {**pr.cost_of(cfg, Dt["windows_per_image"], gfl), "windows_per_image": Dt["windows_per_image"],
                     "share_zoomed": Dt["share_zoomed"]}
            sp.evaluate_preds(SRUN, sname, cfg, {"val": out["preds_val"], "test": out["preds_test"]}, ITEMS, NAMES,
                              ev / sname, stats, out["router"])
            sync.push(RUNS / SRUN, SRUN, [f"eval/{sname}/*"], f"STRATA {sname} evaluated", block=True)
        if sname in {ALIAS.get(n, n) for n in SPEED_STRATA}:
            sp_file = ev / sname / "speed.json"
            if not sp_file.exists():
                sync.download(f"{SRUN}/eval/{sname}/speed.json", sp_file)
            if not (sp_file.exists() and json.loads(sp_file.read_text()).get("config_key") == sp.cfg_key(cfg)):
                need_time(f"timing STRATA {sname}", 15)
                router = json.loads((ev / sname / "router.json").read_text())
                files = [it["file"] for it in ITEMS["test"]]
                imgsz = [MEMBERS[m]["imgsz"] for m in cfg["members"]]
                speed, det = {"config_key": sp.cfg_key(cfg)}, None
                if torch.cuda.is_available() and DEVICE != "cpu" and LATENCY_GPU_IMAGES:
                    det = st.STRATADetector(strata_models(cfg), imgsz, WINDOWS, PRIOR, PERSP, cfg, router,
                                            device=DEVICE, half=True)
                    speed["gpu"] = pr.pipeline_latency(det, files, LATENCY_GPU_IMAGES)
                if LATENCY_CPU_IMAGES:
                    det = st.STRATADetector(strata_models(cfg), imgsz, WINDOWS, PRIOR, PERSP, cfg, router,
                                            device="cpu", half=False)
                    speed["cpu"] = pr.pipeline_latency(det, files, LATENCY_CPU_IMAGES, warmup=3)
                sp_file.write_text(json.dumps(speed, indent=1))
                sync.push(RUNS / SRUN, SRUN, [f"eval/{sname}/speed.json"], f"STRATA {sname} timed", block=True)
                del det
                gc.collect()
        print(f"STRATA {sname}: done")

if SSETTINGS is None:
    print("the STRATA setting is not chosen yet (see above); run the notebook again")
else:
    try:
        evaluate_strata()
    except yc.SessionLimit as ex:
        stopped(ex)
    sync.wait()
""")

md("""## 15. Results

* **Table 0** (Section 10): how good the pseudo-labels are on validation, per stratum.
* **Table 1**: every single model (`glance`, `pgz`) and every STRATA setting, on the test split.
* **Table 2**: the paired bootstrap. It gives the gain of one row over another on the same test images, with its 95 %
  interval. A gain is real when the whole interval is above zero.
* **Table 3**: training of the students next to the detectors trained on the labelled images only.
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
            M[("strata", sname)] = m
            p = sum((load_json(run_of(x), "eval/cost.json") or {}).get("params_M", 0) for x in cfg["members"])
            rows.append(pr.summary_row(m, load_json(SRUN, f"eval/{sname}/speed.json"), p))
    df = pd.DataFrame(rows)
    if not df.empty:
        cfg_of = lambda e, s: M.get(("strata", s), {}).get("config", {}) if e == "strata" else {}
        df["fusion"] = [cfg_of(e, s).get("fusion", "-") if e == "strata" else "-"
                        for e, s in zip(df["experiment"], df["setting"])]
        df["small-box IoU"] = [cfg_of(e, s).get("fuse_iou_small") if e == "strata" else None
                               for e, s in zip(df["experiment"], df["setting"])]
    return df, M

def key_of(member, sname):
    # the evaluated entry holding a setting (several names can point to one setting)
    return ("strata", ALIAS.get(sname, sname)) if member == "strata" else (member, sname)

def preds_of(key):
    member, sname = key
    run = SRUN if member == "strata" else run_of(member)
    p = RUNS / run / "eval" / sname / "preds_test.json.gz"
    if not p.exists():
        sync.download(f"{run}/eval/{sname}/preds_test.json.gz", p)
    return pf.load_preds(p) if p.exists() else None

def as_array(P):
    return np.array([[c, s, *b] for c, s, b in P], np.float32).reshape(-1, 6)

def pseudo_chart(OUT):
    if not PL:
        return
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    cols = {"strata": ORANGE, "global": BLUE}
    a = ax[0]
    a.grid(axis="y", color=GRID, linewidth=0.8); a.set_axisbelow(True)
    labels = [f"{r['class']}\n{r['stratum'].replace(' than', chr(10) + 'than')}"
              for r in next(iter(PL.values()))["stats_pool"]]
    x = np.arange(len(labels)); h = 0.8 / len(PL)
    for k, (v, d) in enumerate(PL.items()):
        a.bar(x + (k - (len(PL) - 1) / 2) * h, [r["pseudo-labels"] for r in d["stats_pool"]], h * 0.95,
              color=cols.get(v, INK2), label=f"{v} thresholds")
    a.set_xticks(x); a.set_xticklabels(labels, fontsize=8)
    a.set_ylabel("pseudo-labels on the pool"); a.legend(frameon=False)
    a.set_title("Pseudo-labels per class and stratum", loc="left", color=INK)
    b = ax[1]
    b.grid(color=GRID, linewidth=0.8); b.set_axisbelow(True)
    short = {"smaller than usual": "smaller", "usual": "usual", "larger than usual": "larger"}
    qs = {v: [r for r in d["quality_val"] if r["class"] != "all"] for v, d in PL.items()}
    ok = lambda r: np.isfinite(r["recall"]) and np.isfinite(r["precision"])
    if {"strata", "global"} <= set(qs):     # an arrow from one threshold per class to the stratified thresholds
        for g, s in zip(qs["global"], qs["strata"]):
            if ok(g) and ok(s) and (g["recall"], g["precision"]) != (s["recall"], s["precision"]):
                b.annotate("", (s["recall"], s["precision"]), (g["recall"], g["precision"]),
                           arrowprops={"arrowstyle": "->", "color": INK2, "linewidth": 0.8})
    for v, q in qs.items():
        filled = v != "global"
        b.scatter([r["recall"] for r in q], [r["precision"] for r in q], s=60, zorder=3, label=f"{v} thresholds",
                  color=cols.get(v, INK2) if filled else "white", edgecolor=cols.get(v, INK2), linewidth=1.8)
    for r in qs.get("strata", next(iter(qs.values()))):
        if ok(r):
            b.annotate(f"{r['class']}, {short.get(r['stratum'], r['stratum'])}", (r["recall"], r["precision"]),
                       xytext=(5, -10), textcoords="offset points", fontsize=7, color=INK2)
    b.set_xlim(0, 1.05); b.set_ylim(0, 1.05)
    b.set_xlabel("recall (validation)"); b.set_ylabel("precision (validation)")
    b.set_title("The teacher's kept boxes, per stratum (validation)", loc="left", color=INK)
    b.legend(frameon=False, loc="lower left")
    fig.tight_layout(); fig.savefig(OUT / "chart_pseudo_labels.png", dpi=150, bbox_inches="tight"); plt.show()

def results():
    df, M = load_metrics()
    if df.empty:
        print("nothing is evaluated yet")
        return
    OUT = W / "results"; OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / "results_all_columns.csv", index=False)
    COLS = {"experiment": "model", "setting": "setting", "fusion": "fusion", "small-box IoU": "small-box IoU",
            "passes_per_image": "passes/img", "GFLOPs_per_image": "GFLOPs/img", "params_M": "params (M)",
            "gpu_ms": "GPU ms/img", "cpu_ms": "CPU ms/img", "val_AP50": "val AP50",
            "val_AP50_rel_small": "val AP50 small", "AP50": "test AP50", "AP75": "test AP75",
            "AP50_95": "test AP50-95", "AP50_crack": "AP50 crack", "AP50_pothole": "AP50 pothole",
            "AP50_rel_small": "AP50 small (<1%)", "AP_rel_small": "AP small (<1%)", "AP_coco_small": "AP small (COCO)",
            "AR100_rel_small": "AR100 small", "P@conf": "P", "R@conf": "R", "F1@conf": "F1",
            "detected_relative_small": "small found @conf"}
    order = {k: i for i, k in enumerate(list(ACTIVE) + ["strata"])}
    sorder = {k: i for i, k in enumerate(list(SINGLE or {}) + list(SSETTINGS or {}))}
    df["_o"] = df["experiment"].map(order) * 100 + df["setting"].map(sorder)
    table = df[[c for c in COLS if c in df] + ["_o"]].sort_values("_o").drop(columns="_o")
    table = table.rename(columns=COLS).round(3).reset_index(drop=True)
    table.to_csv(OUT / "table1_all_settings.csv", index=False)
    print("Table 1: test split, original image pixels (val columns: validation)")
    display(table)
    if ALIAS:
        same = {n: k for n, k in ALIAS.items() if n != k}
        if same:
            print("same setting under two names:", ", ".join(f"{n} = {k}" for n, k in same.items()))

    PAIRS = [(("base_736", "glance"), ("strata", "strata"), "STRATA-YOLO vs baseline (YOLO26n, one pass)"),
             (("base_736", "pgz"), ("strata", "strata"), "STRATA-YOLO vs YOLO26n + zoom + flip"),
             (("strata", "sparc_prev"), ("strata", "strata"), "STRATA-YOLO vs SPARC-YOLO (the teacher)"),
             (("base_736", "pgz"), ("strata", "strata_lite"), "STRATA-lite vs YOLO26n + zoom + flip"),
             (("strata", "sparc_prev"), ("strata", "strata_lite"), "STRATA-lite vs SPARC-YOLO"),
             (("base_736", "glance"), ("st_n", "glance"), "student vs no pool (YOLO26n, one pass)"),
             (("base_736", "pgz"), ("st_n", "pgz"), "student vs no pool (YOLO26n, zoom + flip)"),
             (("v11_736", "glance"), ("st_v11", "glance"), "student vs no pool (YOLO11n, one pass)"),
             (("st_n_glob", "glance"), ("st_n", "glance"), "stratified vs one-per-class thresholds (one pass)"),
             (("st_n_glob", "pgz"), ("st_n", "pgz"), "stratified vs one-per-class thresholds (zoom + flip)"),
             (("base_736", "glance"), ("st_n_glob", "glance"), "one-per-class pseudo-labels vs no pool (one pass)"),
             (("strata", "strata_sac_off"), ("strata", "strata_sac_on"), "scale-adaptive consensus"),
             (("strata", "strata_no_students"), ("strata", "strata"), "the students in the committee"),
             (("strata", "sparc_prev"), ("strata", "strata_students"), "the students alone vs the teacher"),
             (("strata", "strata"), ("strata", "strata_size"), "size-routed vs plain fusion"),
             (("strata", "strata_single"), ("strata", "strata"), "committee vs the best single member")]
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

    # Table 3: training of the students and of the same detectors without the pool
    tr = []
    for member in ACTIVE:
        if ROLE[member] == "teacher" and member not in ("base_736", "v11_736"):
            continue
        d = load_json(run_of(member), "train_done.json") or {}
        info = load_json(run_of(member), "run_info.json") or {}
        tr.append({"detector": member, "model": MEMBERS[member]["model"],
                   "training data": f"train + pool ({info.get('labels')} labels)" if ROLE[member] != "teacher"
                   else "train", "epochs run": d.get("epochs_run"), "best epoch": d.get("best_epoch"),
                   "best val mAP50 (Ultralytics)": d.get("best_val_mAP50"), "hours": d.get("train_hours")})
    if tr:
        t3 = pd.DataFrame(tr)
        t3.to_csv(OUT / "table3_training.csv", index=False)
        print("\nTable 3: training (Ultralytics' own validation numbers, for reference)")
        display(t3)
    if PL:
        q = pd.concat([pd.DataFrame(PL[v]["quality_val"]).assign(thresholds=v) for v in PL])
        q.to_csv(OUT / "table0_pseudo_label_quality_val.csv", index=False)
        pd.concat([pd.DataFrame(PL[v]["stats_pool"]).assign(thresholds=v) for v in PL]).to_csv(
            OUT / "table0_pseudo_labels_pool.csv", index=False)
        pseudo_chart(OUT)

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
            col = ORANGE if r["experiment"] == "strata" else BLUE
            ax.scatter(r["GFLOPs_per_image"], r["AP50"], s=64, color=col, edgecolor="white", linewidth=2, zorder=3)
            ax.annotate(f"{r['experiment']} {r['setting']}", (r["GFLOPs_per_image"], r["AP50"]), xytext=(6, 4),
                        textcoords="offset points", color=INK, fontsize=7)
        ax.set_xscale("log"); ax.margins(x=0.25, y=0.15)
        ax.set_xlabel("GFLOPs per image (all passes, log scale)"); ax.set_ylabel("test AP50")
        ax.set_title("Accuracy against compute (orange = STRATA settings)", color=INK, loc="left")
        fig.tight_layout(); fig.savefig(OUT / "chart_ap50_vs_gflops.png", dpi=150, bbox_inches="tight"); plt.show()

    # examples: test images where STRATA finds more small damage than the plain baseline
    A, B = ("base_736", "glance"), key_of("strata", "strata")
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
            cv2.imwrite(str(OUT / "examples_baseline_vs_strata.jpg"), pic)
            plt.figure(figsize=(12, 6 * len(panels))); plt.imshow(cv2.cvtColor(pic, cv2.COLOR_BGR2RGB)); plt.axis("off")
            plt.title("left: baseline YOLO26n (one pass)   right: STRATA-YOLO; green = ground truth, blue = crack, "
                      "orange = pothole (each at its F1-best confidence from validation)", loc="left", fontsize=9)
            plt.show()

    try:
        (OUT / "table1_all_settings.md").write_text(table.to_markdown(index=False))
    except ImportError:
        (OUT / "table1_all_settings.md").write_text(table.to_string(index=False))
    for f in FIG.glob("*"):
        shutil.copy2(f, OUT / f.name)
    for f in (SEL, POOL_JSON):
        if f.exists():
            shutil.copy2(f, OUT / f"strata_{f.name}")
    sync.push(OUT, "results", ["*"], "results tables and charts", block=True)
    print("saved in", OUT, "and on Hugging Face:", CKPT_REPO + "/results")

if ACTIVE and NAMES is not None:
    results()
print("\nALL DONE" if FINISHED and SSETTINGS is not None else "\nNOT FINISHED YET: run the notebook again to continue")
""")

md(r"""
## 16. Reading the results and writing them up

* **Main claims** (Table 2):
  * "STRATA-YOLO vs SPARC-YOLO": does the committee with students beat the teacher? Look at **AP50 small** (the aim)
    and **AP50 / AP50-95 overall**: STRATA must not lose on large damage.
  * "student vs no pool": does self-training help **one real-time detector**? This is the
    practical result: the student costs exactly as much as the baseline.
  * "stratified vs one-per-class thresholds": the part of the method that is new for self-training.
* **Table 0 and its chart** are the interpretable part: with one threshold per class, how much of the small stratum
  is kept (recall) and how clean it is (precision), against the stratified thresholds. Say what you see, also if the
  difference is small.
* **Scale-adaptive consensus** ("scale-adaptive consensus" row): report it whether it helps or not.
* **Cost:** report passes, GFLOPs and GPU ms per image next to the accuracy, always. The student alone is the cheapest
  STRATA variant (one pass); `strata_lite` is the best one under `LITE_GFLOPS`.
* **Protocol, to state in the paper:**
  * the detectors are trained on the training split only (the students also on the pool with machine labels); best
    weights chosen on validation by Ultralytics;
  * the pool is the official RDD2022 India test folder (no labels released); near-duplicates of validation and test
    frames are removed (Section 10 lists them);
  * the pseudo-label thresholds, the committee and its fusion are chosen on validation;
  * test is used once, for the tables.
* **For the final table:** run with three seeds, `SEED = 0`, `1`, `2`, one run per seed. The teacher detectors of seeds
  1 and 2 must exist first (the earlier notebooks trained only seed 0). Report mean (std).
* **Method section:** the five steps are in the header of `strata_yolo.py`. Add the strata edges (Section 7), the
  thresholds (Section 10), the members and their training settings (epochs, batch, image size, Ultralytics version).
* **Before you write "novel":** search once more, for example in Consensus:
  * "semi-supervised object detection pseudo-label threshold per object scale";
  * "self-training road damage detection unlabeled images";
  * "ensemble teacher pseudo-labels small object detection";
  * "weighted boxes fusion IoU threshold small objects".

  If a paper already stratifies pseudo-label thresholds by object size, cite it and narrow the claim to the
  perspective-normalised strata, the committee teacher and the road-damage evidence.
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}, "accelerator": "GPU"},
      "nbformat": 4, "nbformat_minor": 5}
out = HERE / "STRATA_YOLO_small_damage.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("wrote", out)

#!/usr/bin/env python3
"""Generate kaggle/CLEAR_YOLO_small_damage.ipynb: CLEAR-YOLO (Consistency-aware Labels, Evaluation And Retraining) for
small road damage in Indian street-view images. It reads the STRATA notebook's results, measures why every method ends
near 0.52 AP50 (error types, an oracle, label agreement between frames of the same spot), builds a review package for
the validation and test labels, applies a person's decisions, re-evaluates every earlier setting on the original and
the corrected labels, and trains the final STRATA committee on train + validation. Resumable across Kaggle sessions,
with checkpoints and every intermediate result on Hugging Face.

Self-contained: the notebook carries scripts/yolo_compare.py, pf_yolo.py, pgz_yolo.py, prism_yolo.py, sparc_yolo.py,
strata_yolo.py and clear_yolo.py. Re-run this script after changing them.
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
                      "strata_yolo.py", "clear_yolo.py")}
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})


md(r"""
# CLEAR-YOLO: why the scores stop near 0.52, and what to do about it

**Project:** small road and infrastructure damage detection in Indian street-view images (RDD2022 India, 2 classes:
crack, pothole). **CLEAR** = Consistency-aware Labels, Evaluation And Retraining.

## 1. What the STRATA notebook showed (seed 0, Kaggle T4, test split, original pixels)

| setting | AP50 | AP50 small (< 1 % of the image) | F1 |
|---|---|---|---|
| baseline: YOLO26n, one pass | 0.456 | 0.346 | 0.487 |
| SPARC committee (5 detectors) | 0.520 | 0.404 | |
| **STRATA committee (7 detectors, the best so far)** | **0.527** | **0.400** | **0.543** |

STRATA did not beat SPARC (+0.8 / −0.4 points, not significant). Five different methods (PF, PGZ, PRISM, SPARC,
STRATA) all end near 0.52. So the question was not "which architecture next" but "what stops every architecture".

## 2. The diagnosis (measured on the STRATA notebook's own predictions)

1. **The detectors find the damage.** Among the top 100 boxes per image, 92 % of the labelled damage has a box with
   IoU ≥ 0.5 (85 % of the small damage); at IoU ≥ 0.1, 99 %. AP50 at a looser IoU of 0.1 is 0.745 (small 0.649).
2. **Half of the confident "false positives" are the same damage boxed differently.** At the F1-best confidence,
   49 % of STRATA's false positives are *granularity* errors: one box over a crack network where the label has
   several boxes, or several boxes where the label has one. 18 % are boxes on images that have no label at all, and
   18 % boxes far from any label; some of these are real, unlabelled damage (the review package shows them).
3. **The labels disagree with themselves.** The data has many near-duplicate frames of the same spot (632 pairs).
   In 20 pairs of *nearly identical* frames (a point on the road moves less than 15 px between them), the boxes of the
   two frames agree only 54 % of the time (box F1 at IoU 0.5; 74 % even at IoU 0.1): the same cracks are boxed as
   three tall boxes in one frame and one wide box in the next. A detector cannot learn which of two equally good
   boxes a labeller will draw.
4. **The ceiling.** Taking every error out of STRATA's ranking (an oracle that uses the test labels) gives
   0.916 AP50 and 0.844 small AP50. Taking out only the granularity errors gives +8.5 / +8.1 points. That 0.9 is the
   ceiling of this test set for a *perfect* ranking, not a target a real detector can reach on these labels.
5. **Things that were tried and did not help** (all measured): a re-ranker of the boxes with 29 nesting and geometry
   features (no gain on validation), gating images with a "has damage" score, suppressing boxes inside boxes, merging
   nested boxes in both labels and predictions, more training data for the re-ranker (flat).

**So a sixth architecture would give a sixth result near 0.52.** The numbers are limited by the labels and by a metric
that punishes a correct box drawn at another granularity.

## 3. The method

1. **Diagnose** (Section 8): AP at IoU 0.1 … 0.75; the type of every error (a TIDE-like breakdown with two new
   granularity types); the oracle table; the nesting of the labels; a **granularity-tolerant F1** (a box over several
   labels, or several boxes over one label, counts when their union box has IoU ≥ 0.5; the idea of DetEval's
   many-to-one matching for text detection).
2. **Measure the label noise directly** (Section 9): near-duplicate frames of the same spot, aligned with ORB features
   and a RANSAC homography; their boxes are compared in one frame.
3. **Review the validation and test labels, with the detectors' help but without their bias** (Section 10). Two
   detectors that differ (the one-pass baseline and the STRATA committee) suggest places where a label may be wrong:
   `MISSING` damage, another `GRANULARITY`, an `UNSUPPORTED` label (no detector sees anything there), a wrong
   `CLASS`. A person decides each one **by the box rules below**, looking only at the photo; the page never shows which
   detector made the suggestion or its score. 50 random images without any suggestion are checked too (`AUDIT`), to
   estimate the errors the detectors cannot point at.
4. **Re-evaluate everything** (Section 14) on the original labels and on the corrected labels, with the same code:
   every earlier setting, the same thresholds rule (F1-best on validation), paired bootstrap on the test images.
5. **The final detector** (Sections 12–13): the STRATA committee exactly as validation chose it in the STRATA notebook
   (frozen), with its trainable members retrained on **train + validation** for the number of epochs validation chose
   for each of them. Nothing is chosen on seen data; the test split is used once.

**Box rules for the review** (write them in the paper; they make the labels consistent):

* **P1** One box per pothole: the whole hole, tight, its rim included.
* **P2** One box per connected crack network (alligator or block cracking, a crack with its branches).
* **P3** A long single crack gets one box while it runs straight; split it where it bends sharply or where a gap of
  clean road at least as wide as the crack's box is short.
* **P4** No box on patches, manholes, shadows, wet marks, tyre marks, oil, road markings or the road's edge.
* **P5** Damage too far or too blurred to tell what it is gets no box; damage you can see clearly gets one, however small.
* **P6** When unsure, answer "unsure": the label stays as it is.

## 4. What to expect, honestly

* **Original labels:** the final committee trained on train + validation sees 21 % more labelled images. Expect a
  small gain (around +0.5 to +1.5 AP50, probably not significant). That is the realistic number for the standard
  benchmark, and it is not 0.9.
* **Corrected labels:** how much the scores move depends on what the review finds. It cannot be known before the
  review is done. The measured upper bound is the oracle: 0.916 / 0.844.
* **Never:** correct the test labels from the model's output without a person deciding, or report the corrected-label
  numbers as if they were the standard benchmark. Both numbers go in the paper, clearly named.
* The paper's contribution is the diagnosis (granularity error types, frame-pair agreement, the oracle ceiling), the
  review protocol and its effect on every method, and the final committee. That is a contribution of its own, not a
  new detector.

## 5. How to run

1. Kaggle: **Settings > Accelerator > GPU T4**, Internet **on**, secret `HF_TOKEN` (with **write** access) switched on.
   `STRATA_REPO = "auto"` reads `<your HF user>/rdd-india-strata-yolo`, the STRATA notebook's repo; nothing there is
   changed. This notebook saves to the private repo `<your HF user>/rdd-india-clear-yolo`.
2. **Save & Run All.** The first run does the analysis and the review package (about 15 min, CPU), then trains the
   final committee (about 7 h on a T4). If the session ends, run it again: everything finished is reused from Hugging
   Face, and a half-trained detector continues from its last saved epoch (saved every `SYNC_MINUTES` minutes and just
   before the session limit).
3. **The review** (can be done while the training runs): in your Hugging Face repo, folder `review`, download
   `review_val.zip` and `review_test.zip` (or take them from this notebook's output). Unzip, open `review.html` in a
   browser, answer each card (buttons or keys 1–4; `j` / `k` move), then press **Save decisions_val.csv** (or
   `decisions_test.csv`). Upload that file into the `review` folder of the same repo (**Files and versions > review >
   Add file > Upload files**), or attach it to the notebook as a Kaggle dataset.
4. **Run All again.** The notebook finds the decisions, makes the corrected labels, and adds the corrected-label
   results. Optional: with the validation decisions in place, set `TV_LABELS = "corrected"` to train the final
   committee on the corrected validation labels too (another 7 h).

| part | time (T4) |
|---|---|
| analysis, frame pairs, review package | about 15 min (CPU) |
| final committee: 4 detectors on train + validation | about 7 h |
| test predictions and tables | about 15 min |
""")

code(r"""
# ---------------- CONFIG ----------------
HF_DATASET   = "aiswarya9302/RDD2022_India_2class_balance"   # the same 2-class data as before
DATA_ZIP     = "RDD2022_India_2class.zip"
POOL_DATASET = "aiswarya9302/RDD_Official_Dataset"           # the unlabelled images of the STRATA students
POOL_ZIP     = "RDD2022_India_Official.zip"
POOL_PART    = ["test", "images"]
STRATA_REPO  = "auto"   # the STRATA notebook's repo, read only;   "auto" = <HF user>/rdd-india-strata-yolo
CKPT_REPO    = "auto"   # this notebook's private repo;           "auto" = <HF user>/rdd-india-clear-yolo
SEED = 0
MODELS = {"yolo26n": "yolo26n.pt", "yolo26s": "yolo26s.pt", "yolo11n": "yolo11n.pt", "yolov8n": "yolov8n.pt"}

# the STRATA committee's detectors (as trained by the earlier notebooks). kind: "plain" = trained on the labelled
# images; "student" = trained on them + the pseudo-labelled pool; "zoom" = trained on zoom crops (not retrained here)
MEMBERS = {
    "base_736": {"model": "yolo26n", "imgsz": 736, "batch": 32, "kind": "plain"},
    "s_736":    {"model": "yolo26s", "imgsz": 736, "batch": 16, "kind": "plain"},
    "pgz_n":    {"model": "yolo26n", "imgsz": 736, "batch": 32, "kind": "zoom"},
    "hr_1024":  {"model": "yolo26n", "imgsz": 1024, "batch": 16, "kind": "plain"},
    "v11_736":  {"model": "yolo11n", "imgsz": 736, "batch": 32, "kind": "plain"},
    "st_n":     {"model": "yolo26n", "imgsz": 736, "batch": 32, "kind": "student"},
    "st_v11":   {"model": "yolo11n", "imgsz": 736, "batch": 32, "kind": "student"},
}
# the members retrained on train + validation (the others are used as trained on train only).
# Adding "s_736" and "hr_1024" costs about 5 h more.
RETRAIN = ["base_736", "v11_736", "st_n", "st_v11"]
TV_LABELS = "original"   # "corrected": train on the corrected validation labels (needs decisions_val.csv)
TV_EPOCHS = "auto"       # "auto" = the epoch validation chose for the same detector trained on train only

# the analysis: (experiment, setting) pairs from the STRATA repo
BASELINE  = ("base_736", "glance")   # one pass of one detector
COMMITTEE = ("strata", "strata")     # the STRATA committee
DIAGNOSE  = [BASELINE, COMMITTEE]
PAIRS = {"r_min": 0.97, "min_inliers": 80, "still_px": 15}   # near-duplicate frames: correlation of 64 x 64 grey images, RANSAC inliers

# the review
REVIEW_SPLITS = ["val", "test"]
REVIEW_MAX = None          # at most this many suggestions per split (the strongest); None = all
AUDIT_IMAGES = 50          # random images without any suggestion, per split
UNSUPPORTED_SCORE = 0.02   # a label is UNSUPPORTED when no detector scores above this on it (IoU >= 0.3)
DECISIONS = {"val": "auto", "test": "auto"}   # "auto": review/decisions_<split>.csv in CKPT_REPO, or a file
                                              # decisions_<split>.csv in /kaggle/input; or a path; None = not used

# training (the recipe of the earlier notebooks; no validation during training, see Section 12)
WORKERS, CACHE = 4, "ram"
SESSION_HOURS = 11.5
SYNC_MINUTES  = 10
BOOTSTRAP = 1000
INFER_BORDER = 0.01

# advanced
DEVICE = 0
DATA_DIR = "/tmp/rdd_data"
POOL_DIR = "/tmp/rdd_pool"
TV_DIR = "/tmp/clear_tv"
STOP_MARGIN_MIN = 20           # do not start training with less than this many minutes left
EVAL_MARGIN_MIN = 15           # do not start a long step with less than this many minutes left
ULTRALYTICS_VERSION = "8.4.223"
""")

code(r"""
import os, sys, json, time, shutil, zipfile, subprocess, gc, hashlib, csv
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
import clear_yolo as cl
import ultralytics, torch
GPU = torch.cuda.is_available() and DEVICE != "cpu"
print("ultralytics", ultralytics.__version__, "| torch", torch.__version__,
      "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
if not GPU:
    print("NOTE: no GPU. The analysis and the review package run on the CPU; the final training (Section 12) needs "
          "Settings > Accelerator > GPU T4 and is skipped in this run.")

# ---- Hugging Face: a write token is needed to save the results ----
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
STRATA_REPO, CKPT_REPO = auto(STRATA_REPO, "rdd-india-strata-yolo"), auto(CKPT_REPO, "rdd-india-clear-yolo")
api.create_repo(CKPT_REPO, repo_type="model", private=True, exist_ok=True)
print("reads the STRATA results from", STRATA_REPO, "| saves to the private repo", CKPT_REPO)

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
ITEMS = {s: yc.split_items(DATA, s) for s in ("train", "val", "test")}
for s, it in ITEMS.items():
    print(f"{s:5s} {len(it):5d} images, {sum(len(i['boxes']) for i in it):5d} boxes")
""")

md("""## 7. The STRATA results: every setting's cached predictions

The STRATA notebook saved the predictions of every setting on validation and test (`<run>/eval/<setting>/preds_*.json.gz`
in its repo). They are all evaluated here again, on the original labels and later on the corrected ones, with one
piece of code, so the comparison is fair. Nothing is trained in this section.""")
code(r"""
import numpy as np, cv2, pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
INK, INK2, BLUE, ORANGE, GRID = "#191919", "#666666", "#257de0", "#f47230", "#e6e6e6"
plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
FIG = W / "figures"; FIG.mkdir(exist_ok=True)
SMALL_PX2 = 0.01 * float(np.median([it["W"] * it["H"] for it in ITEMS["test"]]))

RUNS = W / "runs"
CRUN = f"clear_s{SEED}"                 # this notebook's results: runs/clear_s0/ (and the same folder on the hub)
OUT = RUNS / CRUN
SRUN = f"strata_s{SEED}"
sync = yc.HubSync(api, CKPT_REPO, W, every_min=SYNC_MINUTES)
SRC = yc.HubSync(api, STRATA_REPO, W / "_strata", every_min=1e9)

def src_get(rel):
    p = W / "_strata" / rel
    return p if (p.exists() or SRC.download(rel, p)) else None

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
    sync.push(OUT, CRUN, [rel], message, block=True)
    return p

def digest(obj):
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:12]

def label_key(items):
    return digest([[it["stem"], [[round(float(v), 1) for v in b] for b in it["boxes"]]] for it in items])

sel = src_get(f"{SRUN}/selection.json")
if sel is None:
    raise RuntimeError(f"The STRATA notebook's results ({SRUN}/selection.json) are not in {STRATA_REPO}. Run the "
                       "STRATA notebook to the end first, or set STRATA_REPO to its repo.")
SELECTION = json.loads(sel.read_text())
NAMES = {int(k): v for k, v in SELECTION["names"].items()}
PROPOSED = SELECTION["proposed"]

def settings_on_hub():
    files = SRC.files()
    out = []
    for f in sorted(files):
        p = f.split("/")
        if len(p) == 4 and p[1] == "eval" and p[3] == "preds_test.json.gz" and p[0].endswith(f"_s{SEED}") and \
                f"{p[0]}/eval/{p[2]}/preds_val.json.gz" in files:
            out.append((p[0][:-len(f"_s{SEED}")], p[2]))
    return out

KEYS = [k for k in settings_on_hub() if k[0] in set(MEMBERS) | {"strata"}]
PREDS, INFO = {}, {}

def preds_of(key):
    # {"val": ..., "test": ...} of a setting (cached predictions of the STRATA repo, or this notebook's own)
    if key not in PREDS:
        exp, sname = key
        run = f"{exp}_s{SEED}"
        PREDS[key] = {s: pf.load_preds(src_get(f"{run}/eval/{sname}/preds_{s}.json.gz")) for s in ("val", "test")}
        m = src_get(f"{run}/eval/{sname}/metrics.json")
        INFO[key] = json.loads(m.read_text()) if m else {}
    return PREDS[key]

NICE = {BASELINE: "baseline: YOLO26n, one pass", ("base_736", "pgz"): "PGZ: YOLO26n, zoom + flip",
        ("strata", "sparc_prev"): "SPARC committee (5 detectors)", COMMITTEE: f"STRATA committee ({len(PROPOSED['members'])} detectors)",
        ("strata", "strata_students"): "STRATA students alone", ("strata", "strata_lite"): "STRATA-lite"}

def nice(key):
    return NICE.get(key, f"{key[0]} {key[1]}")

for k in KEYS:
    preds_of(k)
print(f"{len(KEYS)} settings with cached predictions in {STRATA_REPO}:")
print(", ".join(f"{a}/{b}" for a, b in KEYS))
for k in (BASELINE, COMMITTEE):
    if k not in KEYS:
        raise RuntimeError(f"{k} is not in {STRATA_REPO}; check BASELINE and COMMITTEE in CONFIG")
print("\nthe committee (chosen on validation by the STRATA notebook):", sp.describe(PROPOSED))
""")

md("""## 8. Diagnosis: where the points are lost (CPU)

For the one-pass baseline and the STRATA committee, on the **test** split with the original labels:
* **Table D1 / Chart D1:** AP at IoU thresholds from 0.1 to 0.75. A large gap between AP@0.1 and AP@0.5 means the
  damage is found but its box is drawn differently from the label.
* **Table D2 / Chart D2:** the type of every false positive and every missed label at the F1-best confidence (chosen on
  validation).
* **Table D3 / Chart D3:** the oracle. AP50 when one type of error is taken out of the ranking, using the test labels.
  It shows where the points are, never a result.
* **Table D4:** how often labelled boxes are nested in other labelled boxes (a sign of mixed granularity).
* **Table D5:** standard F1 against the granularity-tolerant F1 (both at a confidence chosen on validation).""")
code(r"""
def diagnose():
    key = digest([DIAGNOSE, label_key(ITEMS["val"]), label_key(ITEMS["test"]), "v1"])
    d = hub_json(f"{CRUN}/analysis/diagnosis.json", OUT / "analysis" / "diagnosis.json")
    if d and d.get("key") == key:
        return d
    need_time("the diagnosis", 10)
    d = {"key": key, "settings": {}}
    for k in DIAGNOSE:
        P = preds_of(k)
        t = cl.f1_threshold(ITEMS["val"], P["val"])
        tt, _ = cl.best_tolerant_threshold(ITEMS["val"], P["val"])
        b = cl.error_breakdown(ITEMS["test"], P["test"], t, SMALL_PX2)
        d["settings"][f"{k[0]}/{k[1]}"] = {
            "name": nice(k), "t": t, "iou": cl.iou_sweep(ITEMS["test"], P["test"], NAMES, SMALL_PX2),
            "errors": b, "error_rows": cl.breakdown_rows(b),
            "oracle": cl.oracle_table(ITEMS["test"], P["test"], NAMES, SMALL_PX2),
            "tolerant_t": tt, "tolerant": cl.tolerant_scores(cl.tolerant_counts(ITEMS["test"], P["test"], tt,
                                                                                small_px2=SMALL_PX2))}
        print("diagnosed", nice(k))
    d["structure"] = {s: cl.gt_structure([i for i in ITEMS[s] if "_aug" not in i["stem"]])
                      for s in ("train", "val", "test")}
    save_json(d, "analysis/diagnosis.json", "CLEAR: diagnosis")
    return d

def chart_iou(d):
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for a, col_ap, title in ((ax[0], "AP", "all damage"), (ax[1], "AP small", "small damage (< 1 % of the image)")):
        a.grid(color=GRID, linewidth=0.8); a.set_axisbelow(True)
        for (name, s), color in zip(d["settings"].items(), (BLUE, ORANGE)):
            x = [r["IoU"] for r in s["iou"]]; y = [r[col_ap] for r in s["iou"]]
            a.plot(x, y, color=color, linewidth=2, marker="o", markersize=6, label=s["name"])
            a.annotate(f"{y[4]:.3f}", (x[4], y[4]), xytext=(6, 6), textcoords="offset points", color=INK, fontsize=8)
            a.annotate(f"{y[0]:.3f}", (x[0], y[0]), xytext=(6, -12), textcoords="offset points", color=INK, fontsize=8)
        a.set_xlabel("IoU needed to count a box as correct"); a.set_title(title, loc="left", color=INK)
        a.axvline(0.5, color=INK2, linewidth=1, linestyle=":")
    ax[0].set_ylabel("test AP"); ax[0].legend(frameon=False, loc="lower left", fontsize=9)
    fig.suptitle("Chart D1: the damage is found; its box is drawn differently from the label", x=0.01, ha="left",
                 color=INK)
    fig.tight_layout(); fig.savefig(FIG / "d1_ap_vs_iou.png", dpi=150, bbox_inches="tight"); plt.show()

def chart_errors(s):
    fp = sorted(s["errors"]["fp"].items(), key=lambda x: x[1])
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    ax.grid(axis="x", color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    y = np.arange(len(fp))
    ax.barh(y, [v for _, v in fp], height=0.6, color=BLUE)
    for i, (_, v) in enumerate(fp):
        ax.annotate(f"{v} ({100 * v / max(s['errors']['FP'], 1):.0f} %)", (v, i), xytext=(4, -3),
                    textcoords="offset points", color=INK, fontsize=8)
    ax.set_yticks(y); ax.set_yticklabels([cl.TYPE_LABELS[k] for k, _ in fp], fontsize=8)
    ax.set_xlabel(f"false positives at confidence {s['t']:.3f} (F1-best on validation)")
    ax.set_title(f"Chart D2: what the false positives of the {s['name']} are", loc="left", color=INK)
    ax.margins(x=0.18)
    fig.tight_layout(); fig.savefig(FIG / "d2_false_positive_types.png", dpi=150, bbox_inches="tight"); plt.show()

def chart_oracle(s):
    rows = [r for r in s["oracle"][1:] if not r["removed"].startswith("all")]
    rows = sorted(rows, key=lambda r: r["gain"])
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    y = np.arange(len(rows))
    for a, col, title in ((ax[0], "gain", "AP50, all damage"), (ax[1], "gain small", "AP50, small damage")):
        a.grid(axis="x", color=GRID, linewidth=0.8); a.set_axisbelow(True)
        v = [100 * r[col] for r in rows]
        a.barh(y, v, height=0.6, color=ORANGE if "small" in col else BLUE)
        for i, x in enumerate(v):
            a.annotate(f"+{x:.1f}", (x, i), xytext=(4, -3), textcoords="offset points", color=INK, fontsize=8)
        a.set_title(title, loc="left", color=INK); a.set_xlabel("points gained if this error type were removed")
        a.margins(x=0.2)
    ax[0].set_yticks(y); ax[0].set_yticklabels([r["removed"] for r in rows], fontsize=8)
    top = s["oracle"][-1]
    fig.suptitle(f"Chart D3: the oracle for the {s['name']} (all errors removed: AP50 {top['AP50']:.3f}, "
                 f"small {top['AP50 small']:.3f})", x=0.01, ha="left", color=INK)
    fig.tight_layout(); fig.savefig(FIG / "d3_oracle.png", dpi=150, bbox_inches="tight"); plt.show()

DIAG = None
try:
    DIAG = diagnose()
    t1 = pd.concat([pd.DataFrame(s["iou"]).assign(setting=s["name"]) for s in DIAG["settings"].values()])
    print("Table D1: AP and recall (top 100 boxes per image) at each IoU threshold, test split")
    display(t1.pivot_table(index="IoU", columns="setting", values=["AP", "AP small", "recall (top 100)",
                                                                   "recall small (top 100)"], sort=False).round(3))
    chart_iou(DIAG)
    for name, s in DIAG["settings"].items():
        e = s["errors"]
        print(f"\nTable D2 ({s['name']}): at confidence {s['t']:.3f}: TP {e['TP']}, FP {e['FP']}, missed {e['FN']}; "
              f"P {e['P']:.3f}  R {e['R']:.3f}  F1 {e['F1']:.3f}")
        display(pd.DataFrame(s["error_rows"]).round(3))
    chart_errors(DIAG["settings"][f"{COMMITTEE[0]}/{COMMITTEE[1]}"])
    t3 = pd.concat([pd.DataFrame(s["oracle"]).assign(setting=s["name"]) for s in DIAG["settings"].values()])
    print("\nTable D3: the oracle (test labels used: an upper bound, never a result)")
    display(t3.pivot_table(index="removed", columns="setting", values=["AP50", "AP50 small"], sort=False).round(3))
    chart_oracle(DIAG["settings"][f"{COMMITTEE[0]}/{COMMITTEE[1]}"])
    t4 = pd.DataFrame([{"split": s, "boxes": v["boxes"],
                        "nested in / holding a box of the same class": v["nested_same_class"],
                        "share": v["nested_same_class"] / max(v["boxes"], 1),
                        "nested with the other class": v["nested_other_class"],
                        "overlapping a box of the same class": v["overlap_same_class"],
                        **{f"{NAMES[int(c)]}: nested same class": f"{x['nested_same_class']} / {x['boxes']}"
                           for c, x in v["per_class"].items()}} for s, v in DIAG["structure"].items()])
    print("\nTable D4: how the labelled boxes nest (train without the _aug copies)")
    display(t4.round(3))
    t5 = pd.DataFrame([{"setting": s["name"], "standard F1": s["errors"]["F1"], "standard P": s["errors"]["P"],
                        "standard R": s["errors"]["R"], "tolerant F1": s["tolerant"]["F1"],
                        "tolerant P": s["tolerant"]["P"], "tolerant R": s["tolerant"]["R"],
                        "tolerant R small": s["tolerant"]["R small"], "merges": s["tolerant"]["merges"],
                        "splits": s["tolerant"]["splits"]} for s in DIAG["settings"].values()])
    print("\nTable D5: standard and granularity-tolerant F1 on test (confidences chosen on validation)")
    display(t5.round(3))
except yc.SessionLimit as ex:
    stopped(ex)
sync.wait()
""")

md("""## 9. How much do the labels agree with themselves? Frames of the same spot (CPU)

Many photos were taken a few metres apart, so the same damage appears in two frames. Pairs of frames whose small grey
copies correlate ≥ `PAIRS["r_min"]` are aligned with ORB features and a RANSAC homography (on a band of rows from 25 %
to 72 % of the height; the top of the sky and the car's bonnet are left out). A pair counts when it aligns with
≥ `PAIRS["min_inliers"]` inliers, its scale change is moderate and at least one frame has labels. The boxes visible in
both frames are compared in one frame: **agreement F1** = 2 × matched pairs / (boxes in frame a + boxes in frame b).
If the labelling were consistent this would be near 1.

One homography cannot align both the near road and the far background once the camera has moved forward, so over all
pairs the number mixes label noise with alignment error. The **nearly identical frames** (a point on the road moves
less than `PAIRS["still_px"]` pixels between them) measure the label noise almost alone: report that row.""")
code(r"""
def frame_pairs():
    allitems = [dict(it, split=s) for s in ("train", "val", "test") for it in ITEMS[s] if "_aug" not in it["stem"]]
    key = digest([PAIRS, [(it["stem"], len(it["boxes"])) for it in allitems], "v1"])
    d = hub_json(f"{CRUN}/analysis/frame_pairs.json", OUT / "analysis" / "frame_pairs.json")
    if d and d.get("key") == key:
        return d
    need_time("the frame-pair agreement", 10)
    t0 = time.time()
    sigs = st.signatures([it["file"] for it in allitems])
    r = cl.frame_pair_agreement(allitems, sigs, PAIRS["r_min"], PAIRS["min_inliers"], still_px=PAIRS["still_px"])
    d = {"key": key, **r, "seconds": round(time.time() - t0)}
    save_json(d, "analysis/frame_pairs.json", "CLEAR: frame-pair agreement")
    return d

def pair_figure(d, n=3):
    # pairs where the two frames disagree most: each frame with its own labels (green); frame a's labels carried into
    # frame b by the homography (orange)
    byname = {it["stem"]: it for s in ("train", "val", "test") for it in ITEMS[s]}
    still = [r for r in d["pairs"] if r["move"] < PAIRS["still_px"]]   # nearly identical frames: no alignment excuse
    rows = sorted(still, key=lambda r: (r["matched@0.5"] - max(r["boxes_a"], r["boxes_b"]),
                                        -(r["boxes_a"] + r["boxes_b"])))[:n]
    panels = []
    for r in rows:
        A, B = byname[r["a"]], byname[r["b"]]
        ga, gb = cv2.imread(A["file"]), cv2.imread(B["file"])
        Hm, _ = cl.align(cv2.cvtColor(ga, cv2.COLOR_BGR2GRAY), cv2.cvtColor(gb, cv2.COLOR_BGR2GRAY))
        for img, boxes in ((ga, A["boxes"]), (gb, B["boxes"])):
            for c, *b in boxes:
                cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (60, 170, 60), 3)
        if Hm is not None:
            for c, *b in cl.warp_boxes(A["boxes"], Hm, B["W"], B["H"]):
                cv2.rectangle(gb, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 140, 255), 2)
        h = 360
        rs = lambda im: cv2.resize(im, (int(im.shape[1] * h / im.shape[0]), h))
        panels.append((np.hstack([rs(ga), np.full((h, 10, 3), 255, np.uint8), rs(gb)]),
                       f"{r['a']} ({r['split_a']}, {r['boxes_a']} boxes)  |  {r['b']} ({r['split_b']}, "
                       f"{r['boxes_b']} boxes), matched {r['matched@0.5']}, a road point moves {r['move']:.0f} px"))
    if not panels:
        return
    fig, ax = plt.subplots(len(panels), 1, figsize=(12, 3.4 * len(panels)))
    for a, (p, title) in zip(np.atleast_1d(ax), panels):
        a.imshow(cv2.cvtColor(p, cv2.COLOR_BGR2RGB)); a.axis("off"); a.set_title(title, loc="left", fontsize=9)
    fig.suptitle("Two nearly identical frames of the same spot: green = each frame's own labels; orange = the left "
                 "frame's labels carried into the right frame", x=0.01, ha="left", color=INK, fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / "frame_pairs_examples.jpg", dpi=110, bbox_inches="tight"); plt.show()

FP_PAIRS = None
try:
    FP_PAIRS = frame_pairs()
    s = FP_PAIRS["summary"]
    print(f"near-duplicate pairs: {s['candidate_pairs']} ({s['cross_split_candidates']} of them across splits)")
    rows = []
    for tag, what in (("still_", f"nearly identical frames (road moves < {s['still_px']:g} px): label noise"),
                      ("", "all aligned pairs: label noise + alignment error")):
        rows.append({"pairs": what, "number": s[f"{tag}pairs"],
                     "boxes (frame a / b)": f"{s[f'{tag}boxes_a']} / {s[f'{tag}boxes_b']}",
                     "one frame labelled, the other not": s[f"{tag}one_frame_empty"],
                     **{f"agreement F1 @ IoU {t:g}": round(s[f"{tag}agreement_F1@{t:g}"], 3) for t in (0.5, 0.3, 0.1)}})
    print("Table P1: label agreement between frames of the same spot")
    display(pd.DataFrame(rows))
    print("Same-spot frames in different splits make the splits a little less independent: say so in the paper.")
    pair_figure(FP_PAIRS)
except yc.SessionLimit as ex:
    stopped(ex)
sync.wait()
""")

md("""## 10. The review package (CPU)

For each split in `REVIEW_SPLITS`, both detectors (`BASELINE` and `COMMITTEE`) at their F1-best confidences (chosen on
validation) suggest the places where a label may be wrong. The package is saved on Hugging Face as
`review/review_<split>.zip` (also in this notebook's output). It is made **once**: its suggestion numbers must not
change while you review. To make it again, delete the folder `review` in your repo.

Open `review.html` from the unzipped folder in a browser and answer each card. The answers stay in the browser; when
you are done, press **Save decisions_<split>.csv** and upload that file into the `review` folder of your repo.""")
code(r"""
REVIEW = {}

def review_package(split):
    folder = W / "review" / split
    sug = folder / "suggestions.csv"
    zname = f"review_{split}.zip"
    zpath = W / "review" / zname
    have_csv = sug.exists() or sync.download(f"review/{split}/suggestions.csv", sug)
    if have_csv and (zpath.exists() or f"review/{zname}" in sync.files()):
        with open(sug, newline="") as f:
            return list(csv.DictReader(f)), False
    need_time(f"the review package for {split}", 10)
    P = {"a": preds_of(BASELINE)[split], "b": preds_of(COMMITTEE)[split]}
    T = {"a": cl.f1_threshold(ITEMS["val"], preds_of(BASELINE)["val"]),
         "b": cl.f1_threshold(ITEMS["val"], preds_of(COMMITTEE)["val"])}
    rows = cl.suggestions(ITEMS[split], P, T, NAMES, split, low=UNSUPPORTED_SCORE, max_rows=REVIEW_MAX)
    rows += cl.audit_rows(ITEMS[split], {r["image"] for r in rows}, AUDIT_IMAGES, split, seed=SEED)
    if folder.exists():
        shutil.rmtree(folder)
    cl.write_review(rows, ITEMS[split], NAMES, folder, f"CLEAR review: {split} labels",
                    filename=f"decisions_{split}.csv")
    shutil.make_archive(str(zpath.with_suffix("")), "zip", root_dir=folder)
    sync.push(W / "review", "review", [f"{split}/suggestions.csv", zname], f"CLEAR: review package for {split}",
              block=True)
    return rows, True

try:
    sync.files(refresh=True)
    for split in REVIEW_SPLITS:
        rows, new = review_package(split)
        REVIEW[split] = rows
        n = pd.Series([r["kind"] for r in rows]).value_counts()
        print(f"{split}: {len(rows)} cards on {len({r['image'] for r in rows})} images "
              f"({', '.join(f'{k} {v}' for k, v in n.items())}){' - NEW' if new else ' (made earlier)'}")
    print(f"\nDownload: https://huggingface.co/{CKPT_REPO}/tree/main/review  (review_val.zip, review_test.zip), "
          "or from this notebook's output folder /kaggle/working/review")
except yc.SessionLimit as ex:
    stopped(ex)
""")

md("""## 11. The reviewer's decisions: corrected labels

A file `decisions_<split>.csv` (from the review page) is looked for in your repo's `review` folder and in
`/kaggle/input`. Each decision is checked against the labels it names; one that does not match is not applied and is
listed. The corrected labels are saved on Hugging Face (`clear_s0/labels_corrected/`), with a log of every change.
Without decisions, this section does nothing and the results use the original labels only.""")
code(r"""
CORR, CHANGES, ANSWERS = {}, {}, {}

def find_decisions(split):
    v = DECISIONS.get(split, "auto") if DECISIONS else None
    if v is None:
        return None
    if v != "auto":
        if not Path(v).exists():
            print(f"{split}: the DECISIONS file {v} is not there")
            return None
        return Path(v)
    inp = Path("/kaggle/input")
    found = sorted(inp.glob(f"**/decisions_{split}.csv")) if inp.exists() else []
    if found:
        return found[-1]
    p = W / "review" / f"decisions_{split}.csv"
    if p.exists():
        p.unlink()           # always take the newest copy from the hub
    return sync.download(f"review/decisions_{split}.csv", p)

def corrected_labels(split, path):
    rows, problems = cl.read_decisions(path, REVIEW[split])
    new, log, p2 = cl.apply_decisions(ITEMS[split], rows, NAMES)
    for p in problems + p2:
        print(f"  {split}: {p}")
    key = digest([Path(path).read_bytes().decode("utf-8", "replace"), label_key(new)])
    meta = hub_json(f"{CRUN}/labels_corrected/{split}/summary.json", OUT / "labels_corrected" / split / "summary.json")
    if not (meta and meta.get("key") == key):
        d = OUT / "labels_corrected" / split
        d.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(log).to_csv(d / "changes.csv", index=False)
        shutil.copy2(path, d / f"decisions_{split}.csv")
        lab = d / "labels"
        if lab.exists():
            shutil.rmtree(lab)
        lab.mkdir()
        for it in new:
            (lab / f"{it['stem']}.txt").write_text("".join(
                f"{int(c)} {(x1 + x2) / 2 / it['W']:.6f} {(y1 + y2) / 2 / it['H']:.6f} {(x2 - x1) / it['W']:.6f} "
                f"{(y2 - y1) / it['H']:.6f}\n" for c, x1, y1, x2, y2 in it["boxes"]))
        shutil.make_archive(str(d / f"labels_{split}_corrected"), "zip", root_dir=lab)
        meta = {"key": key, **cl.change_summary(ITEMS[split], new), "problems": problems + p2}
        (d / "summary.json").write_text(json.dumps(meta, indent=1))
        sync.push(OUT, CRUN, [f"labels_corrected/{split}/{f}" for f in
                              ("summary.json", "changes.csv", f"decisions_{split}.csv", f"labels_{split}_corrected.zip")],
                  f"CLEAR: corrected {split} labels", block=True)
    return new, log, rows, meta

try:
    sync.files(refresh=True)
    for split in ("val", "test"):
        if split not in REVIEW:
            continue
        path = find_decisions(split)
        if path is None:
            print(f"{split}: no decisions yet (review/decisions_{split}.csv in {CKPT_REPO}); the original labels are used")
            continue
        new, log, rows, meta = corrected_labels(split, path)
        CORR[split], CHANGES[split], ANSWERS[split] = new, log, rows
        answered = [r for r in rows if r.get("decision")]
        print(f"{split}: {len(answered)} of {len(rows)} cards answered; {len(log)} changes on {meta['images_changed']} "
              f"images; boxes {meta['boxes_before']} -> {meta['boxes_after']}")
        if answered:
            t = pd.crosstab(pd.Series([r["kind"] for r in answered], name="card"),
                            pd.Series([r["decision"] for r in answered], name="answer"))
            display(t)
        aud = [r for r in answered if r["kind"] == "AUDIT"]
        if aud:
            e = sum(r["decision"] == "errors" for r in aud)
            print(f"  random audit: {e} of {len(aud)} images without any suggestion have label errors "
                  f"({100 * e / len(aud):.0f} %): errors the detectors cannot point at")
except yc.SessionLimit as ex:
    stopped(ex)
""")

md("""## 12. The final committee: retrain its members on train + validation (GPU)

The STRATA committee is kept **exactly** as validation chose it in the STRATA notebook (members, views, fusion,
small-box IoU). The members in `RETRAIN` are trained again from the COCO weights on **train + validation** (the
students also on the pseudo-labelled pool, with the same STRATA pseudo-labels), with the recipe of the earlier runs
(image size, batch, seed), for a **fixed number of epochs**: the epoch validation chose for the same detector trained on
train only. There is no validation during training (validation is now training data) and the last epoch is kept.
The other members are used as trained on train only. The checkpoint goes to Hugging Face every `SYNC_MINUTES` minutes
and just before the session limit; run the notebook again and a half-trained detector continues from its last epoch.""")
code(r"""
WINDOWS = pgz.grid_windows(0.5)
TRAIN_ROWS = pf.read_yolo_labels(pf.label_dir(DATA, "train"))
PRIOR = pgz.window_prior(TRAIN_ROWS, WINDOWS)
PERSP = pr.PerspectivePrior(TRAIN_ROWS)
TV_TAG = "tvc" if TV_LABELS == "corrected" else "tv"
TV_WHAT = "corrected validation" if TV_LABELS == "corrected" else "validation"
TV_READY, POOL_FILES, PSEUDO = [], None, None

def tv_run(member):
    return f"{member}_{TV_TAG}_s{SEED}"

def pool_images():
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

def tv_data(member):
    val_images = None
    if TV_LABELS == "corrected":
        if "val" not in CORR:
            raise RuntimeError("TV_LABELS = 'corrected' needs the validation decisions (Section 11)")
        val_images = cl.write_split(CORR["val"], Path(TV_DIR) / "val_corrected")
    yml = cl.trainval_yaml(DATA, Path(TV_DIR) / f"data_{TV_TAG}.yaml", val_images)
    if MEMBERS[member]["kind"] == "student":
        pl = pseudo()
        yml = st.write_student_data(yml, pool_images(), pl["labels"], Path(TV_DIR) / f"student_{TV_TAG}",
                                    f"{pl['key']}|{TV_TAG}|{tv_val_key()}", pl["cfg"])
    return yml

def tv_epochs(member):
    if TV_EPOCHS != "auto":
        return int(TV_EPOCHS)
    p = src_get(f"{member}_s{SEED}/train_done.json")
    return cl.fixed_epochs(json.loads(p.read_text()) if p else None)

def ensure_info(run, info):
    f = RUNS / run / "run_info.json"
    if f.exists() or sync.download(f"{run}/run_info.json", f):
        old = json.loads(f.read_text())
        diff = [k for k in ("epochs", "labels", "val_labels", "pseudo_key") if old.get(k) != info.get(k)]
        if diff:
            print(f"WARNING {run}: it was started with other settings ({', '.join(diff)}). To train it again with the "
                  f"current ones, delete the folder {run} in {CKPT_REPO}.")
        return old
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(info, indent=1))
    sync.push(RUNS / run, run, ["run_info.json"], f"{run}: settings", block=True)
    return info

def cache_test(run, member):
    # the run's predictions on the test images: whole image, mirror image and the 9 windows (as in STRATA)
    p = RUNS / run / "eval" / "raw_test.npz"
    if not p.exists():
        sync.download(f"{run}/eval/raw_test.npz", p)
    if p.exists():
        try:
            r = pgz.load_raw(p)
            if r["stems"] == [it["stem"] for it in ITEMS["test"]] and r["meta"].get("imgsz") == MEMBERS[member]["imgsz"]:
                return r
        except Exception as ex:
            print(f"{run}: cannot read the cached test predictions ({type(ex).__name__}); making them again")
        p.unlink()
    need_time(f"the test predictions of {run}", 10)
    from ultralytics import YOLO
    print(f"{run}: predicting the test images at {MEMBERS[member]['imgsz']} px")
    raw = pgz.predict_raw(YOLO(str(RUNS / run / "weights" / "best.pt")), ITEMS["test"], MEMBERS[member]["imgsz"],
                          DEVICE, WINDOWS, flip=True, border=INFER_BORDER)
    pgz.save_raw(raw, p)
    sync.push(RUNS / run, run, ["eval/raw_test.npz"], f"{run}: test predictions cached", block=True)
    return raw

bad = [m for m in RETRAIN if m not in MEMBERS or MEMBERS[m]["kind"] == "zoom" or m not in PROPOSED["members"]]
if bad:
    print("left out of RETRAIN (not a member of the committee, or a zoom-trained member):", bad)
RETRAIN_OK = [m for m in RETRAIN if m not in bad]

if not GPU:
    print("no GPU in this session: the final training is skipped (Settings > Accelerator > GPU T4, then run again)")
    FINISHED = False
elif FINISHED:
    for member in RETRAIN_OK:
        e, run = MEMBERS[member], tv_run(member)
        try:
            epochs = tv_epochs(member)
            info = {"member": member, "seed": SEED, **e, "spec": MODELS[e["model"]], "epochs": epochs,
                    "labels": "train + validation", "val_labels": tv_val_key(),
                    "pseudo_key": pseudo()["key"] if e["kind"] == "student" else None}
            ensure_info(run, info)
            status = yc.run_status(run, RUNS / run, sync.files())
            yc.fetch_run(sync, run, RUNS / run, status)
            if status in ("new", "partial"):
                need_time(f"training {run}", STOP_MARGIN_MIN)
                yml = tv_data(member)
                print(f"{member}: {epochs} epochs on train + validation"
                      + (" + the pseudo-labelled pool" if e["kind"] == "student" else ""))
                cfg = {"runs": str(RUNS), "epochs": epochs, "workers": WORKERS, "device": DEVICE, "patience": epochs + 1,
                       "cache": CACHE, "extra_train_args": {"val": False}, "min_minutes": STOP_MARGIN_MIN,
                       "seed": SEED, "imgsz": e["imgsz"], "batch": e["batch"], "data": str(yml)}
                yc.train_run(run, MODELS[e["model"]], cfg, sync, deadline=DEADLINE)
            cache_test(run, member)
            TV_READY.append(member)
            print(f"{member}: ready")
        except yc.SessionLimit as ex:
            stopped(ex)
            break
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    sync.wait()
print("retrained on train + validation:", TV_READY or "none yet")
""")

md("""## 13. The final committee on the test images (CPU)

The committee's boxes on test are made from the cached predictions: the retrained members' new caches, the other
members' caches from the STRATA repo. The fusion is the frozen STRATA setting. Each retrained member alone (one pass)
is scored too, against the same detector trained on train only. Their confidence thresholds are carried over from the
train-only counterparts (chosen on validation), because validation is now training data.""")
code(r"""
TV_KEYS = {}    # (experiment, setting) of a train + validation result -> its train-only counterpart

def strata_raw_test(member):
    p = src_get(f"{member}_s{SEED}/eval/raw_test.npz")
    if p is None:
        raise RuntimeError(f"{member}: its cached test predictions are not in {STRATA_REPO}")
    r = pgz.load_raw(p)
    if r["stems"] != [it["stem"] for it in ITEMS["test"]]:
        raise RuntimeError(f"{member}: the cached test predictions in {STRATA_REPO} list other images")
    return r

def final_committee():
    raws = {m: cache_test(tv_run(m), m) if m in TV_READY else strata_raw_test(m) for m in PROPOSED["members"]}
    key = digest([sp.cfg_key(PROPOSED), TV_TAG, tv_val_key(), sorted(TV_READY), "v1"])
    p = OUT / "final" / f"committee_{TV_TAG}" / "preds_test.json.gz"
    meta = hub_json(f"{CRUN}/final/committee_{TV_TAG}/meta.json", p.parent / "meta.json")
    if not (meta and meta.get("key") == key and (p.exists() or sync.download(f"{CRUN}/final/committee_{TV_TAG}/preds_test.json.gz", p))):
        need_time("the final committee on test", 10)
        D = sp.build_split([raws[m] for m in PROPOSED["members"]], WINDOWS, PRIOR, PERSP, PROPOSED, None, NAMES, log=print)
        router = None
        if sp.sparc_cfg(PROPOSED)["fusion"] != "uniform":
            rp = src_get(f"{SRUN}/eval/strata/router.json")
            router = json.loads(rp.read_text()) if rp else None
        preds = pr.to_preds(D, sp.route_scores(D, router), sp.sparc_cfg(PROPOSED)["max_det"])
        pf.save_preds(preds, p)
        meta = {"key": key, "members": PROPOSED["members"], "retrained": TV_READY, "labels": TV_TAG,
                "describe": sp.describe(PROPOSED)}
        (p.parent / "meta.json").write_text(json.dumps(meta, indent=1))
        sync.push(OUT, CRUN, [f"final/committee_{TV_TAG}/preds_test.json.gz", f"final/committee_{TV_TAG}/meta.json"],
                  "CLEAR: the final committee on test", block=True)
    k = (f"strata_{TV_TAG}", "strata")
    PREDS[k] = {"val": None, "test": pf.load_preds(p)}
    TV_KEYS[k] = COMMITTEE
    NICE[k] = f"FINAL: STRATA committee, {len(TV_READY)} members retrained on train + {TV_WHAT}"
    for m in TV_READY:
        km = (f"{m}_{TV_TAG}", "glance")
        if (m, "glance") not in KEYS:
            continue
        glance = pgz.infer_cfg(INFO[(m, "glance")]["config"])    # exactly the one-pass setting of the STRATA notebook
        PREDS[km] = {"val": None, "test": pgz.infer(raws[m], PRIOR, glance)[0]}
        TV_KEYS[km] = (m, "glance")
        NICE[km] = f"{m} on train + {TV_WHAT}, one pass"

if TV_READY and set(TV_READY) == set(RETRAIN_OK):
    try:
        final_committee()
        print("the final committee's test predictions are ready:", sp.describe(PROPOSED))
    except yc.SessionLimit as ex:
        stopped(ex)
    sync.wait()
else:
    print("the retrained members are not all ready yet (Section 12); the final committee is scored next time")
""")

md("""## 14. Results on the original labels and on the corrected labels

* **Table 1 (original labels):** every setting of the STRATA repo and the final committee, test split. AP50, AP50-95 and
  AR on all damage and on small damage (< 1 % of the image area); P, R, F1 at the F1-best confidence on validation;
  the granularity-tolerant F1. The train + validation results use the confidence of their train-only counterpart.
* **Table 2 (corrected labels):** the same, when decisions exist. The confidence is chosen on the corrected validation
  labels when the validation decisions exist.
* **Table 3:** paired bootstrap on the test images (1000 resamples): is a gain real?""")
code(r"""
SHOW = ["setting", "AP50", "AP50 small", "AP50-95", "AP50-95 small", "AR100", "AR100 small", "P", "R", "F1",
        "R small", "tolerant F1", "tolerant R small", "conf"]

def label_sets():
    out = {"original": (ITEMS["val"], ITEMS["test"])}
    if CORR:
        out["corrected"] = (CORR.get("val", ITEMS["val"]), CORR.get("test", ITEMS["test"]))
    return out

def evaluate_all(name, val_items, test_items):
    keys = KEYS + list(TV_KEYS)
    key = digest([name, label_key(val_items), label_key(test_items), keys, sorted(TV_READY), TV_TAG, "v1"])
    d = hub_json(f"{CRUN}/results/{name}.json", OUT / "results" / f"{name}.json")
    if d and d.get("key") == key:
        for r in d["rows"]:     # names can change between versions of this notebook; the numbers cannot
            r["setting"] = nice((r["experiment"], r["setting_name"]))
        return d
    need_time(f"the results on the {name} labels", 10)
    thr, rows = {}, []
    for k in KEYS:
        thr[k] = cl.f1_threshold(val_items, preds_of(k)["val"])
    for k in keys:
        t = thr[TV_KEYS[k]] if k in TV_KEYS else thr[k]
        P = PREDS[k] if k in TV_KEYS else preds_of(k)
        rows.append({"experiment": k[0], "setting_name": k[1], "setting": nice(k),
                     **cl.evaluate_on(test_items, P["test"], NAMES, SMALL_PX2, t, name)})
    d = {"key": key, "rows": rows}
    save_json(d, f"results/{name}.json", f"CLEAR: results on the {name} labels")
    return d

def bootstrap(name, test_items, results_key):
    key = digest([results_key, BOOTSTRAP, SEED, "v1"])
    d = hub_json(f"{CRUN}/results/bootstrap_{name}.json", OUT / "results" / f"bootstrap_{name}.json")
    if d and d.get("key") == key:
        return d["rows"]
    need_time(f"the bootstrap on the {name} labels", 10)
    pairs = [(BASELINE, COMMITTEE, "STRATA committee vs baseline")]
    for k, base in TV_KEYS.items():
        pairs.append((base, k, f"train + validation vs train only: {base[0]} {base[1]}"))
    out = []
    for a, b, what in pairs:
        if (a in KEYS or a in TV_KEYS) and (b in KEYS or b in TV_KEYS):
            pa = (PREDS[a] if a in TV_KEYS else preds_of(a))["test"]
            pb = (PREDS[b] if b in TV_KEYS else preds_of(b))["test"]
            r = pf.paired_bootstrap(test_items, pa, pb, NAMES, SMALL_PX2, n=BOOTSTRAP, seed=SEED)
            for tag, v in r.items():
                out.append({"labels": name, "comparison": what, "metric": "AP50" + (" small" if "small" in tag else ""),
                            "A": round(v["A"], 4), "B": round(v["B"], 4), "gain B-A": round(v["diff"], 4),
                            "95% interval": f"[{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]",
                            "real gain?": "yes" if v["ci95"][0] > 0 else ("worse" if v["ci95"][1] < 0 else "not shown")})
    save_json({"key": key, "rows": out}, f"results/bootstrap_{name}.json", f"CLEAR: bootstrap on the {name} labels")
    return out

def chart_results(tabs):
    keys = [BASELINE, ("base_736", "pgz"), ("strata", "sparc_prev"), COMMITTEE] + \
           [k for k in TV_KEYS if k[0].startswith("strata_")]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for a, col, title in ((ax[0], "AP50", "AP50, all damage"), (ax[1], "AP50 small", "AP50, small damage")):
        a.grid(axis="y", color=GRID, linewidth=0.8); a.set_axisbelow(True)
        names = list(tabs)
        width = 0.8 / len(names)
        for j, (name, color) in enumerate(zip(names, (BLUE, ORANGE))):
            df = tabs[name].set_index(["experiment", "setting_name"])
            v = [df.loc[k, col] if k in df.index else np.nan for k in keys]
            x = np.arange(len(keys)) + (j - (len(names) - 1) / 2) * width
            a.bar(x, v, width * 0.92, color=color, label=f"{name} labels")
            for xi, vi in zip(x, v):
                if np.isfinite(vi):
                    a.annotate(f"{vi:.3f}", (xi, vi), xytext=(0, 3), textcoords="offset points", ha="center",
                               color=INK, fontsize=7)
        a.set_xticks(np.arange(len(keys)))
        a.set_xticklabels([nice(k).split(":")[0].replace(" committee", "\ncommittee") for k in keys], fontsize=8)
        a.set_title(title, loc="left", color=INK)
    ax[0].set_ylabel("test AP50"); ax[0].legend(frameon=False, loc="upper left", fontsize=9)
    fig.suptitle("The main settings on the original and the corrected labels", x=0.01, ha="left", color=INK)
    fig.tight_layout(); fig.savefig(FIG / "results_ap50.png", dpi=150, bbox_inches="tight"); plt.show()

TABLES, BOOT = {}, []
try:
    for name, (vi, ti) in label_sets().items():
        d = evaluate_all(name, vi, ti)
        df = pd.DataFrame(d["rows"])
        TABLES[name] = df
        print(f"\nTable {1 if name == 'original' else 2}: test split, {name} labels "
              f"({sum(len(i['boxes']) for i in ti)} boxes; small = under 1 % of the image area)")
        display(df.sort_values("AP50", ascending=False)[SHOW].round(3).reset_index(drop=True))
        BOOT += bootstrap(name, ti, d["key"])
    if BOOT:
        print("\nTable 3: paired bootstrap on the test images")
        display(pd.DataFrame(BOOT))
    chart_results(TABLES)
    OUTR = OUT / "results"; OUTR.mkdir(parents=True, exist_ok=True)
    for name, df in TABLES.items():
        df.to_csv(OUTR / f"table_{name}_labels.csv", index=False)
    if BOOT:
        pd.DataFrame(BOOT).to_csv(OUTR / "table_bootstrap.csv", index=False)
    for f in FIG.glob("*"):
        shutil.copy2(f, OUTR / f.name)
    sync.push(OUT, CRUN, ["results/*"], "CLEAR: results tables and charts", block=True)
    final = [k for k in TV_KEYS if k[0].startswith("strata_")]
    for name, df in TABLES.items():
        for k in [COMMITTEE] + final:
            r = df[(df.experiment == k[0]) & (df.setting_name == k[1])]
            if len(r):
                r = r.iloc[0]
                print(f"{name:9s} labels | {nice(k):74s} AP50 {r['AP50']:.3f}  small {r['AP50 small']:.3f}  "
                      f"F1 {r['F1']:.3f}  tolerant F1 {r['tolerant F1']:.3f}")
except yc.SessionLimit as ex:
    stopped(ex)
sync.wait()
done = FINISHED and bool(TV_KEYS)
print("\nALL DONE" + ("" if CORR else " (add the review decisions and run again for the corrected-label results)")
      if done else "\nNOT FINISHED YET: run the notebook again to continue")
""")

md(r"""
## 15. Reading the results and writing them up

* **The main, standard result** is Table 1, row `FINAL` (the STRATA committee with members retrained on train +
  validation), on the **original** labels. Compare it with the STRATA committee trained on train only (Table 3 says
  whether the gain is real). Report AP50, AP50-95, AR, P / R / F1, and the same on small damage.
* **The diagnosis** (Section 8) explains why every method ends near 0.52: report the AP-vs-IoU curve (Chart D1), the
  error types (Chart D2), the oracle ceiling (Chart D3, 0.916 / 0.844 for STRATA), the nesting of the labels (Table D4)
  and the frame-pair agreement (Section 9). These numbers support the claim that the benchmark's labels, not the
  detectors, limit the score.
* **The corrected labels** (Table 2) are a second benchmark, clearly named "RDD2022 India, labels reviewed with the
  CLEAR protocol". Report how many labels changed and why (Section 11), and the audit's error rate. Re-score **all**
  methods on them (this notebook does), so no method gets an advantage.
* **Bias, to state in the paper:** the suggestions came from two detectors, so a review could favour them. Three
  things limit this: the reviewer never sees which detector made a suggestion or its score; the decisions follow
  written rules (P1–P6); and the random audit measures what the detectors did not point at. Also report how many
  suggestions the reviewer rejected: a high share shows the review did not simply copy the detectors.
* **Same-spot frames across splits:** Section 9 lists near-duplicate frames that sit in different splits. Say so; the
  frame-pair agreement is also an honest estimate of how noisy the labels are.
* **Do not** report the oracle as a result, do not choose anything on the test split, and do not change the test
  labels without a person's decision.
* **Related work to cite and to check before you write "novel"** (search once more, for example in Consensus):
  * error-type breakdowns for detectors (TIDE, Bolya et al., ECCV 2020) — CLEAR adds granularity types;
  * many-to-one matching in text detection (DetEval, Wolf and Jolion, 2006) — the tolerant F1 borrows the idea;
  * label errors in test sets (Northcutt et al., NeurIPS 2021 Datasets and Benchmarks) — the review protocol follows
    the same logic: model-flagged candidates, human decisions, all models re-scored;
  * searches: "annotation inconsistency road damage dataset", "crack annotation granularity bounding box",
    "label noise object detection benchmark re-annotation".
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}, "accelerator": "GPU"},
      "nbformat": 4, "nbformat_minor": 5}
out = HERE / "CLEAR_YOLO_small_damage.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("wrote", out)

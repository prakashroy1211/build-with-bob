#!/usr/bin/env python3
"""Generate kaggle/PF_YOLO_small_damage.ipynb: PF-YOLO (perspective-foveated sampling) on the model chosen by the
comparison notebook, as an ablation study (baseline, PF-YOLO, y-only warp, native resolution), evaluated in original
image coordinates with general and small-object metrics and paired bootstrap tests. Resumable across Kaggle sessions
with checkpoints on Hugging Face.

Self-contained: the notebook carries scripts/yolo_compare.py and scripts/pf_yolo.py. Re-run this script after
changing them.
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
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})


md(r"""
# PF-YOLO: perspective-foveated YOLO for small road damage in Indian street-view images

**Base model: YOLO26n**, chosen from the finished comparison (`YOLO_lightweight_comparison.ipynb`, December
2026, one seed, T4). Validation mAP50-95 decides (never test):

| model | val mAP50-95 | GFLOPs | test mAP50 | test mAP50-95 | test AP small (<1%) |
|---|---:|---:|---:|---:|---:|
| YOLO11n | 0.174 | 6.4 | 0.416 | 0.168 | 0.087 |
| YOLOv9t | 0.173 | 8.1 | 0.416 | 0.169 | 0.090 |
| **YOLO26n** | 0.168 | **5.4** | 0.424 | 0.174 | 0.103 |
| YOLOv10n | 0.163 | 6.7 | 0.419 | 0.166 | 0.092 |
| YOLOv5nu | 0.160 | 7.6 | 0.409 | 0.160 | 0.098 |
| YOLOv8n | 0.159 | 8.6 | 0.426 | 0.168 | 0.096 |
| YOLO12n | 0.159 | 7.4 | 0.405 | 0.170 | 0.081 |

YOLO11n, YOLOv9t and YOLO26n are within one point on validation, which is a tie with one seed. The rule set before
the results were seen breaks a tie by compute, and YOLO26n has the fewest GFLOPs. This notebook shows the comparison
table again from Hugging Face, and `BASE = "auto"` applies the same rule.

Two facts from the comparison guide the next step. All seven models are within 1.5 points of each other. On every
model, small damage scores about half of the overall AP. The choice of network matters little; making small damage
visible matters more.

### Why a new method
A search of recent papers (2025–2026) found **no published method that meets all three conditions**: Indian
roads, street-level images, and small damage. The closest are an enhanced YOLOv11 crack detector trained on the
RDD2022 India subset (ISPRS Annals 2025; not about small damage), a patch-based classifier on the same subset (ISPRS
Annals 2025; classification, not detection), BharatPotHole / iWatchRoad (Indian dashcam video, potholes only), and
YOLO26-RD (arXiv 2026; road survey images, not India, and it argues that a stride-4 head does not help when few
objects are small). So this notebook tests a new method.

### The idea, in plain words
In the training labels of this data, the camera looks along the road, so:
* **99 % of the damage boxes start below 38 % of the image height**: the top third of every image (sky, trees,
  buildings) never holds damage, yet a normal detector spends a third of its pixels on it.
* **Small damage (under 1 % of the image area) is far from the camera**: it gathers in the band at 50–80 % of the
  image height, around the middle of the width (near the vanishing point). Near the bottom the damage is large.

**PF-YOLO** resamples every image before the detector with a fixed warp learnt from the training labels:
* rows and columns where small damage is common are **magnified** (up to 2× vertically and 1.5× horizontally);
* the sky and the image edges are **compressed**;
* the image keeps its size, so the detector (any YOLO model, unchanged) costs the same.

On the validation images, small damage becomes about **1.4× larger along each side**, the same as training at about
900 px, at the compute of 640 px. Because x and y are warped separately, a box stays a box. Labels are warped for
training, and predictions are mapped back exactly to the original image for evaluation. The warp has no trainable
parameters. It takes one image remap, which can replace the resize the detector does anyway.

### What is trained (an ablation study: each run trained, then evaluated, one after another)
| Experiment | What it is | Compute |
|---|---|---|
| `base` | the chosen model, unchanged (taken from the comparison if its settings match: no retraining) | 1× |
| `pf` | **PF-YOLO (proposed)**: perspective-foveated warp in x and y | 1× |
| `pf_y` | ablation: warp along y only (the perspective axis) | 1× |
| `base_736` | control: no warp, native resolution 736 px ("just use more pixels") | 1.32× |
| `pf_736` | PF-YOLO at native resolution | 1.32× |
| `base_p2` | the usual architecture fix for small objects: YOLO26n-P2 (an extra stride-4 detection head) | 1.32× |

**All accuracy numbers are computed in the original image** (the same pycocotools code for every run), so the
baseline and PF-YOLO are compared on exactly the same boxes: AP50, AP50-95, AP per class, AP / AP50 / AR for small
objects (under 1 % of the image area, and COCO under 32×32 px), precision / recall / F1 at the confidence chosen on
validation, the number of small objects found, parameters, GFLOPs and time per image (including the warp). For each
experiment, a **paired bootstrap** on the test images gives the 95 % interval of its gain over `base`.

### What to expect (honestly)
Scores near 0.9 are **not reachable** on RDD2022 India with an honest protocol (test images never seen in training,
no near-duplicate frames across splits). Published held-out India results are about **0.2–0.42 mAP50** with four
classes. This data has two classes, so the scores can be somewhat higher. Papers that report about 0.9 usually report
validation scores, or have copies of the same image in train and test. A gain of a few points in **small-object
AP**, with a bootstrap interval above zero and no extra compute, is a real and publishable result. If PF-YOLO does
not beat `base`, the table shows it and that is reported as it is.

### How to run
1. Settings: **Accelerator GPU** (T4 or P100), **Internet on**. (If GPU is greyed out, verify your phone number in
   your Kaggle account settings.)
2. Add-ons → Secrets: **`HF_TOKEN`** (a Hugging Face token with **write** access), switched on for this notebook.
3. **Save Version → Save & Run All**.

**Stopping and resuming:** the same as the comparison notebook. Checkpoints go to a private Hugging Face repo
(`<your HF user>/rdd-india-pf-yolo`) every `SYNC_MINUTES` and whenever training stops. Run the notebook again and it
skips finished runs, continues a half-trained one from its last epoch, and evaluates a trained one.

**Time:** about 1–2.5 h per experiment on a T4 (the 736 px and P2 runs about 30 % more). `base` is copied from the
comparison, so it only needs evaluation. In total about 7–14 hours, so 1–2 runs of the notebook.
""")

code(r"""
# ---------------- CONFIG ----------------
HF_DATASET   = "aiswarya9302/RDD2022_India_2class_balance"   # the same 2-class data as the comparison
DATA_ZIP     = "RDD2022_India_2class.zip"
COMPARE_REPO = "auto"   # the comparison notebook's repo; "auto" = <your HF user>/rdd-india-yolo-comparison
CKPT_REPO    = "auto"   # this notebook's private repo; "auto" = <your HF user>/rdd-india-pf-yolo

BASE       = "yolo26n"        # chosen from the comparison (see above); "auto" = apply the rule below again
SELECT_BY  = "val_mAP50_95"   # for "auto": the VALIDATION number that decides ("val_mAP50_95" or "val_AP_rel_small")
TIE_MARGIN = 0.01             # for "auto": models this close to the best count as tied; the fewest GFLOPs wins
MODELS = {   # the same names as in the comparison notebook
    "yolo11n": "yolo11n.pt", "yolov8n": "yolov8n.pt", "yolo26n": "yolo26n.pt", "yolov10n": "yolov10n.pt",
    "yolov9t": "yolov9t.pt", "yolo12n": "yolo12n.pt", "yolov5nu": "yolov5nu.pt",
    "yolo26n-p2": "yolo26n-p2.yaml:yolo26n.pt", "yolov8n-ghost": "yolov8n-ghost.yaml:yolov8n.pt", "yolo11s": "yolo11s.pt",
}

# PF warp: largest magnification along y (rows) and x (columns), and the smallest allowed anywhere
PF = {"max_mag_y": 2.0, "max_mag_x": 1.5, "min_mag": 0.35, "bandwidth": 0.04}

# trained and evaluated one after another, in this order
EXPERIMENTS = {
    "base":     {"warp": "none", "imgsz": 640},   # the chosen model as it is
    "pf":       {"warp": "xy",   "imgsz": 640},   # PROPOSED: PF-YOLO, same compute as base
    "pf_y":     {"warp": "y",    "imgsz": 640},   # ablation: warp rows only
    "base_736": {"warp": "none", "imgsz": 736},   # control: native resolution, 1.32x compute
    "pf_736":   {"warp": "xy",   "imgsz": 736},   # PF-YOLO at native resolution
    "base_p2":  {"warp": "none", "imgsz": 640, "model": "yolo26n-p2"},   # usual small-object fix: stride-4 head
    # sensitivity to the warp strength (remove the # to add):
    # "pf_m15": {"warp": "xy", "imgsz": 640, "max_mag_y": 1.5, "max_mag_x": 1.25},
    # "pf_m25": {"warp": "xy", "imgsz": 640, "max_mag_y": 2.5, "max_mag_x": 1.75},
}
SEEDS = [0]          # for the final paper table: [0, 1, 2] with EXPERIMENTS reduced to base and the best PF run

# training: keep these equal to the comparison notebook, so its base run can be reused
EPOCHS, PATIENCE, BATCH, WORKERS, CACHE = 100, 30, 32, 4, "ram"
EXTRA_TRAIN_ARGS = {}
REUSE_BASELINE = True   # copy the base model's run from the comparison repo when the settings match

SESSION_HOURS = 11.5
SYNC_MINUTES  = 10
LATENCY_GPU_IMAGES, LATENCY_CPU_IMAGES = 200, 30
BOOTSTRAP = 1000        # resamples for the paired bootstrap

# advanced
DEVICE = 0
DATA_DIR = "/tmp/rdd_data"     # the original data
WARP_DIR = "/tmp/rdd_pf"       # warped copies of the data (one per warp, about 0.6 GB each)
STOP_MARGIN_MIN = 20           # do not start training a run with less than this many minutes left
EVAL_MARGIN_MIN = 20           # do not start an evaluation with less than this many minutes left
ULTRALYTICS_VERSION = "8.4.223"
""")

code(r"""
import os, sys, json, time, shutil, zipfile, subprocess, gc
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
sys.path.insert(0, str(TOOLS))
import yolo_compare as yc
import pf_yolo as pf
import ultralytics, torch
print("ultralytics", ultralytics.__version__, "| torch", torch.__version__, "| GPU:",
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
if DEVICE != "cpu" and not torch.cuda.is_available():
    raise RuntimeError("No GPU. In the notebook editor: Settings > Accelerator > GPU T4 (or P100), then run again. "
                       "If GPU is greyed out, verify your phone number in your Kaggle account settings first.")

# ---- Hugging Face: a write token is needed to save checkpoints ----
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
if COMPARE_REPO == "auto":
    COMPARE_REPO = f"{me['name']}/rdd-india-yolo-comparison"
if CKPT_REPO == "auto":
    CKPT_REPO = f"{me['name']}/rdd-india-pf-yolo"
api.create_repo(CKPT_REPO, repo_type="model", private=True, exist_ok=True)
print("comparison results are read from", COMPARE_REPO, "| this notebook saves to the private repo", CKPT_REPO)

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
print(f"session started {(time.time() - START) / 60:.0f} min ago; training stops by "
      f"{time.strftime('%H:%M', time.localtime(DEADLINE))} (in {(DEADLINE - time.time()) / 3600:.1f} h)")
""")

md("## 1. Data")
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

md("""## 2. The base model (from the comparison)

The comparison's results are read from Hugging Face. The base model is the best one **on validation** (`SELECT_BY`),
never chosen on test.""")
code(r"""
import pandas as pd
from IPython.display import display

cmp_sync = yc.HubSync(api, COMPARE_REPO, W / "_compare", every_min=1e9)

def comparison_table():
    rows = []
    for f in sorted(cmp_sync.files(refresh=True)):
        if f.endswith("/eval/metrics.json"):
            p = cmp_sync.download(f, W / "_compare" / "metrics" / f)
            rows.append(yc.summary_row(json.loads(p.read_text())))
    if not rows:
        return None
    df = pd.DataFrame(rows)
    cols = ["val_mAP50_95", "val_AP_rel_small", "mAP50", "mAP50_95", "AP_rel_small", "params_M", "GFLOPs"]
    return df.groupby("name")[cols].mean().sort_values(SELECT_BY, ascending=False)

CMP = comparison_table()
if CMP is not None:
    display(CMP.round(3).rename(columns={"val_mAP50_95": "val mAP50-95", "val_AP_rel_small": "val AP small (<1%)",
                                         "mAP50": "test mAP50", "mAP50_95": "test mAP50-95",
                                         "AP_rel_small": "test AP small (<1%)"}))
if BASE == "auto":
    if CMP is None:
        raise RuntimeError(f"No finished comparison in {COMPARE_REPO}. Run YOLO_lightweight_comparison.ipynb first (with a "
                           "GPU), or set BASE to a model name in the CONFIG cell, for example BASE = 'yolo11n'.")
    ok = CMP[CMP.index.isin(list(MODELS))]
    if ok.empty:
        raise RuntimeError(f"none of the compared models ({list(CMP.index)}) is in MODELS; add the best one there")
    tied = ok[ok[SELECT_BY] >= ok[SELECT_BY].max() - TIE_MARGIN]
    BASE = tied["GFLOPs"].idxmin()
    print(f"\nbest {SELECT_BY}: {ok[SELECT_BY].idxmax()}; tied within {TIE_MARGIN}: {list(tied.index)}; "
          f"fewest GFLOPs among them: {BASE}")
else:
    print(f"\nbase model: {BASE} (set in CONFIG)")
if BASE not in MODELS:
    raise RuntimeError(f"{BASE} is not in MODELS; add it there with its weights file")
SPEC = MODELS[BASE]
""")

md("""## 3. The PF warp

Fitted on the **training** labels only (validation and test are never used to build it). The curves show how much
each row and column of the image is magnified (above 1) or compressed (below 1). The example images show the same
validation image before and after the warp, with its boxes.""")
code(r"""
import numpy as np, cv2
import matplotlib.pyplot as plt

RUNS = W / "runs"
sync = yc.HubSync(api, CKPT_REPO, W, every_min=SYNC_MINUTES)
TRAIN_LABELS = pf.label_dir(DATA, "train")

def warp_settings(e):
    return {**PF, **{k: v for k, v in e.items() if k in PF}}

def warp_for(run, e):
    # a run keeps the warp it was trained with (saved with the run, also on Hugging Face)
    local = RUNS / run / "warp.json"
    if not local.exists():
        sync.download(f"{run}/warp.json", local)
    if local.exists():
        return pf.SeparableWarp.from_json(local.read_text())
    s = warp_settings(e)
    w = pf.fit_warp(TRAIN_LABELS, e.get("warp", "none"), s["max_mag_y"], s["max_mag_x"], s["min_mag"], s["bandwidth"])
    local.parent.mkdir(parents=True, exist_ok=True)
    local.write_text(w.to_json())
    return w

def show_warp(w, n_examples=2):
    INK, INK2, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"
    plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.grid(color="#e6e6e6", linewidth=0.8); ax.set_axisbelow(True)
    for axis, color, label in (("y", BLUE, "rows (y: 0 = top of the image)"), ("x", ORANGE, "columns (x: 0 = left)")):
        t, m = w.magnification(axis)
        ax.plot(t, m, color=color, linewidth=2, label=label)
    ax.axhline(1, color=INK2, linewidth=1, linestyle=":")
    ax.set_xlabel("position in the original image"); ax.set_ylabel("magnification")
    ax.set_title("PF warp: above 1 = magnified, below 1 = compressed", color=INK, loc="left")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout(); fig.savefig(W / "figures" / "pf_warp_curves.png", dpi=150, bbox_inches="tight"); plt.show()

    val_lab = pf.label_dir(DATA, "val")
    cand = []
    for f in sorted(val_lab.glob("*.txt")):
        rows = [tuple(map(float, l.split())) for l in f.read_text().splitlines() if l.strip()]
        cand.append((sum(r[3] * r[4] < 0.01 for r in rows), f, rows))
    cand.sort(key=lambda c: -c[0])
    panels = []
    for _, f, rows in cand[:n_examples]:
        img = cv2.imread(str(next((DATA.parent / "val" / "images").glob(f.stem + ".*"))))
        H, Wd = img.shape[:2]
        a, b = img.copy(), w.warp_image(img)
        for im, rr in ((a, rows), (b, w.warp_yolo(rows))):
            for c, x, y, bw, bh in rr:
                cv2.rectangle(im, (int((x - bw / 2) * Wd), int((y - bh / 2) * H)), (int((x + bw / 2) * Wd), int((y + bh / 2) * H)),
                              (224, 125, 37) if int(c) == 0 else (48, 114, 244), 2)
        panels.append(np.hstack([a, np.full((H, 12, 3), 255, np.uint8), b]))
    grid = np.vstack(panels)
    plt.figure(figsize=(10, 5 * len(panels)))
    plt.imshow(cv2.cvtColor(grid, cv2.COLOR_BGR2RGB)); plt.axis("off")
    plt.title("left: original   right: PF warp (blue = crack, orange = pothole)", loc="left")
    cv2.imwrite(str(W / "figures" / "pf_warp_examples.jpg"), grid)
    plt.show()

(W / "figures").mkdir(exist_ok=True)
w_main = pf.fit_warp(TRAIN_LABELS, "xy", **{k: PF[k] for k in ("max_mag_y", "max_mag_x", "min_mag", "bandwidth")})
print(f"fitted on {w_main.meta['n_small_boxes']} small boxes ({w_main.meta['n_boxes']} boxes in all, oversampled copies left out)")
print(f"rows: magnification {w_main.meta['y']['min_mag']:.2f} to {w_main.meta['y']['max_mag']:.2f}, largest at "
      f"{w_main.meta['y']['peak_at']:.0%} of the height | columns: {w_main.meta['x']['min_mag']:.2f} to "
      f"{w_main.meta['x']['max_mag']:.2f}")
for split in ("val", "test"):
    bm = pf.box_magnification(w_main, pf.read_yolo_labels(pf.label_dir(DATA, split), skip_pattern=None))
    print(f"{split}: small boxes become {bm['small']['mean']:.2f}x larger along each side on average "
          f"(10-90 %: {bm['small']['p10']:.2f}-{bm['small']['p90']:.2f}); other boxes {bm['other']['mean']:.2f}x")
show_warp(w_main)
sync.push(W / "figures", "figures", ["*"], "PF warp figures")
""")

md("""## 4. Plan

`new`: not started; `partial`: continues from its last epoch; `trained`: needs evaluation; `evaluated`: done.""")
code(r"""
PLAN = [(f"{exp}_s{seed}", exp, e, seed) for seed in SEEDS for exp, e in EXPERIMENTS.items()]
hub = sync.files(refresh=True)
for run, exp, e, seed in PLAN:
    print(f"{run:16s} warp {e.get('warp', 'none'):5s} {e.get('imgsz', 640)} px   {yc.run_status(run, RUNS / run, hub)}")
""")

md("""## 5. Train and evaluate, one experiment after another

If time runs out, the cell stops with a message; everything is on Hugging Face. Run the notebook again to continue.""")
code(r"""
CFG = dict(runs=str(RUNS), epochs=EPOCHS, batch=BATCH, workers=WORKERS, device=DEVICE, patience=PATIENCE, cache=CACHE,
           extra_train_args=EXTRA_TRAIN_ARGS, min_minutes=STOP_MARGIN_MIN, data_orig=str(DATA),
           latency_gpu_images=LATENCY_GPU_IMAGES, latency_cpu_images=LATENCY_CPU_IMAGES)

def show(res):
    e = res["efficiency"]
    print(f"\n{res['run']}: {e['params_M']:.2f} M parameters, {e['GFLOPs']:.1f} GFLOPs at {e['imgsz']} px, warp "
          f"{e['warp_cpu_ms']:.1f} ms (CPU)")
    for split in ("val", "test"):
        c, r, a = res[split]["coco"]["coco"], res[split]["coco"]["relative"], res[split]["at_conf"]
        print(f"  {split:4s} AP50 {c['all']['AP50']:.3f}  AP50-95 {c['all']['AP']:.3f} | AP small (<1%) {r['small']['AP']:.3f}"
              f"  AP50 small {r['small']['AP50']:.3f}  AP small (COCO) {c['small']['AP']:.3f} | P {a['P']:.3f} R {a['R']:.3f}"
              f" @conf {a['conf']:.2f}, small found {a['detected_relative_small']}/{a['n_relative_small']}")

def prepare(run, exp, e, seed):
    # warp, data and settings of a run; writes run_info.json and warp.json and saves them to Hugging Face
    w = warp_for(run, e)
    data = DATA if w.is_identity else pf.warp_dataset(DATA, Path(WARP_DIR) / w.key(), w)
    cfg = {**CFG, "seed": seed, "imgsz": e.get("imgsz", 640), "data": str(data)}
    info = RUNS / run / "run_info.json"
    if not info.exists() and not sync.download(f"{run}/run_info.json", info):
        info.write_text(json.dumps({"experiment": exp, "base": BASE, "model": e.get("model", BASE),
                                    "spec": MODELS[e.get("model", BASE)], "seed": seed, "imgsz": cfg["imgsz"],
                                    "warp": w.meta, "warp_key": w.key()}, indent=1))
        sync.push(RUNS / run, run, ["run_info.json", "warp.json"], f"{run}: settings", block=True)
    return w, cfg

FINISHED = True
for run, exp, e, seed in PLAN:
    status = yc.run_status(run, RUNS / run, sync.files())
    if status == "evaluated":
        print(f"{run}: already done")
        continue
    try:
        w, cfg = prepare(run, exp, e, seed)
        if status == "new" and REUSE_BASELINE and w.is_identity and exp == "base" and "model" not in e:
            want = {"epochs": EPOCHS, "imgsz": cfg["imgsz"], "batch": BATCH, "seed": seed, "patience": PATIENCE}
            if pf.import_compare_run(cmp_sync, f"{BASE}_s{seed}", RUNS / run, want):
                sync.push(RUNS / run, run, yc.TRAIN_FILES + ("train_done.json",), f"{run}: copied from the comparison",
                          block=True)
                status = "trained"
        yc.fetch_run(sync, run, RUNS / run, status)
        if status in ("new", "partial"):
            yc.train_run(run, MODELS[e.get("model", BASE)], cfg, sync, deadline=DEADLINE)
        if time.time() > DEADLINE - EVAL_MARGIN_MIN * 60:
            raise yc.SessionLimit(f"less than {EVAL_MARGIN_MIN} minutes left; {run} is trained and will be evaluated next time")
        show(pf.evaluate_pf_run(run, cfg, sync, w))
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
print("\nALL EXPERIMENTS TRAINED AND EVALUATED" if FINISHED else "\nNOT FINISHED YET: run the notebook again")
""")

md("""## 6. Results

Every number is computed in the **original image**, with the same code for every experiment. Rows are in the order of
`EXPERIMENTS`. The second table is the paired bootstrap: the gain of each experiment over `base` on the same test
images, with its 95 % interval. A gain is real when the whole interval is above zero.""")
code(r"""
import matplotlib.pyplot as plt
from IPython.display import display

def results():
    rows, metrics = [], {}
    for run, exp, e, seed in PLAN:
        mp = RUNS / run / "eval" / "metrics.json"
        if not mp.exists():
            sync.download(f"{run}/eval/metrics.json", mp)
        if mp.exists():
            metrics[run] = json.loads(mp.read_text())
            rows.append(pf.summary_row(metrics[run]))
    if not rows:
        print("no experiment is evaluated yet")
        return
    df = pd.DataFrame(rows)
    OUT = W / "results"; OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / "results_all_columns.csv", index=False)
    MAIN = {"experiment": "experiment", "warp": "warp", "imgsz": "px", "params_M": "params (M)", "GFLOPs": "GFLOPs",
            "gpu_fp16_ms": "GPU FP16 ms/img (with warp)", "val_AP50_95": "val AP50-95", "AP50": "test AP50",
            "AP50_95": "test AP50-95", "AP50_crack": "AP50 crack", "AP50_pothole": "AP50 pothole",
            "AP_rel_small": "AP small (<1%)", "AP50_rel_small": "AP50 small (<1%)", "AP_coco_small": "AP small (COCO)",
            "AR100_rel_small": "AR100 small (<1%)", "detected_relative_small": "small found @conf",
            "F1@conf": "F1 @conf", "small_box_magnification": "small-box magnification"}
    order = {k: i for i, k in enumerate(EXPERIMENTS)}
    num = [c for c in MAIN if c in df and c not in ("experiment", "warp", "detected_relative_small")]
    if df["seed"].nunique() > 1:
        g = df.groupby("experiment")
        table = (g[num].mean().round(3).astype(str) + " (" + g[num].std().round(3).astype(str) + ")").reset_index()
        table.insert(1, "warp", g["warp"].first().reindex(table["experiment"]).values)
    else:
        table = df[[c for c in MAIN if c in df]].copy()
    table = table.sort_values("experiment", key=lambda s: s.map(order)).rename(columns=MAIN).round(3)
    table.to_csv(OUT / "ablation.csv", index=False)
    display(table.reset_index(drop=True))

    # paired bootstrap against base (same seed, test split)
    items = yc.split_items(DATA, "test")
    names = next(iter(metrics.values()))["names"]
    names = {int(k): v for k, v in names.items()}
    small_px2 = 0.01 * float(np.median([it["W"] * it["H"] for it in items]))
    def preds(run):
        p = RUNS / run / "eval" / "preds_test.json.gz"
        if not p.exists():
            sync.download(f"{run}/eval/preds_test.json.gz", p)
        return pf.load_preds(p) if p.exists() else None
    boot = []
    for run, exp, e, seed in PLAN:
        base_run = f"base_s{seed}"
        if exp == "base" or run not in metrics or base_run not in metrics:
            continue
        pa, pb = preds(base_run), preds(run)
        if pa is None or pb is None:
            continue
        r = pf.paired_bootstrap(items, pa, pb, names, small_px2, n=BOOTSTRAP, seed=seed)
        for tag, v in r.items():
            boot.append({"experiment": exp, "seed": seed, "metric": f"test {tag}" + (" (<1% area)" if "small" in tag else ""),
                         "base": round(v["A"], 4), "experiment value": round(v["B"], 4), "gain": round(v["diff"], 4),
                         "95% interval": f"[{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]",
                         "real gain?": "yes" if v["ci95"][0] > 0 else ("worse" if v["ci95"][1] < 0 else "not shown")})
    if boot:
        bt = pd.DataFrame(boot)
        bt.to_csv(OUT / "bootstrap_vs_base.csv", index=False)
        display(bt)

    # charts: AP50 overall and on small objects per experiment; small-object AP vs compute
    INK, INK2, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"
    plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
    mean = df.groupby("experiment").mean(numeric_only=True).reindex([k for k in EXPERIMENTS if k in set(df["experiment"])])
    x = np.arange(len(mean)); h = 0.38
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8); ax.set_axisbelow(True)
    ax.bar(x - h / 2 - 0.01, mean["AP50"], h, color=BLUE, label="all objects")
    ax.bar(x + h / 2 + 0.01, mean["AP50_rel_small"], h, color=ORANGE, label="small objects (under 1% of the image)")
    ax.set_xticks(x); ax.set_xticklabels(mean.index)
    ax.set_ylabel("test AP50"); ax.set_title("Ablation: AP50 overall and on small damage", color=INK, loc="left")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, -0.12), ncol=2, fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / "ablation_ap50.png", dpi=150, bbox_inches="tight"); plt.show()

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.grid(color="#e6e6e6", linewidth=0.8); ax.set_axisbelow(True)
    ax.scatter(mean["GFLOPs"], mean["AP_rel_small"], s=64, color=BLUE, edgecolor="white", linewidth=2, zorder=3)
    for n, r in mean.iterrows():
        ax.annotate(n, (r["GFLOPs"], r["AP_rel_small"]), xytext=(6, 4), textcoords="offset points", color=INK, fontsize=9)
    ax.margins(x=0.2, y=0.15)
    ax.set_xlabel("GFLOPs per image (lower = cheaper)"); ax.set_ylabel("test AP small (<1% area, IoU 0.50:0.95)")
    ax.set_title("Small-object accuracy vs compute", color=INK, loc="left")
    fig.tight_layout(); fig.savefig(OUT / "small_ap_vs_gflops.png", dpi=150, bbox_inches="tight"); plt.show()

    try:
        (OUT / "ablation.md").write_text(table.to_markdown(index=False))
    except ImportError:
        (OUT / "ablation.md").write_text(table.to_string(index=False))
    sync.push(OUT, "results", ["*"], "results tables and charts", block=True)
    print("saved in", OUT, "and on Hugging Face:", CKPT_REPO + "/results")

results()
""")

md(r"""
## 7. Reading the results and writing them up

* **Main comparison:** `pf` against `base`, same model and the same compute. Look at **AP small (<1%)** and **AP50
  small (<1%)** first (the aim of the method), then AP50 and AP50-95 overall (PF-YOLO must not lose on large damage).
* **The bootstrap table decides** whether a gain is real: "yes" only if the whole 95 % interval is above zero.
* **Ablations:** `pf_y` shows how much comes from the perspective axis alone; `base_736` shows what "just more
  pixels" gives at 1.32× compute. If `pf` (1×) matches or beats `base_736` (1.32×), PF-YOLO is the cheaper way to the
  same accuracy. `pf_736` shows whether the two add up. `base_p2` is the usual architecture answer to small objects
  (an extra stride-4 head, more compute); PF-YOLO should be compared with it in the paper.
* **Choose on validation, report test.** The settings to keep (for example the warp strength) are chosen with the
  `val` columns. The paper reports `test`.
* **For the final table:** set `SEEDS = [0, 1, 2]` and keep only `base` and the best PF experiment in `EXPERIMENTS`,
  then run again. Finished runs are skipped, so only the new seeds are trained. Report mean (std).
* **What to write:** data (two classes, grouped split, train-only oversampling); the warp (fitted on training labels
  only; equations in `pf_yolo.py`); settings (epochs, batch, image size, Ultralytics version); and the warp's own
  cost (`warp_ms`, which is included in the time per image).
* **If PF-YOLO does not help,** report that too. The perspective statistics of the data, and the honest evaluation
  in original image coordinates, are useful results on their own.
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}, "accelerator": "GPU"},
      "nbformat": 4, "nbformat_minor": 5}
out = HERE / "PF_YOLO_small_damage.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("wrote", out)

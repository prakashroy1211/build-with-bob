#!/usr/bin/env python3
"""Generate kaggle/YOLO_lightweight_comparison.ipynb: train small YOLO models one after another on the two-class
RDD2022 India data, evaluate each (general and small-object metrics, cost), and compare them. Resumable: checkpoints
are mirrored to a private Hugging Face repo, so Run All in a new session carries on where the last one stopped.

Self-contained: the notebook carries scripts/yolo_compare.py. Re-run this script after changing it.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
from nb_shared import HF_DOWNLOAD  # noqa: E402

MODULE = (REPO / "scripts" / "yolo_compare.py").read_text()
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})


md(r"""
# Lightweight YOLO comparison: small damage in Indian street-view images

Trains small YOLO models **one after another** on the two-class RDD2022 India data (crack, pothole), and evaluates
each one as soon as its training ends: model 1 train → model 1 evaluate → model 2 train → model 2 evaluate → …
At the end, one table compares them all.

**Only small models.** Every default model has 2–3 million parameters and needs 5.4–8.6 GFLOPs per 640×640 image.
Larger models (s, m, RT-DETR) need 3–15× the compute and are left out, as asked.

| Model | Parameters (M) | GFLOPs (640) | Why it is in the comparison |
|---|---:|---:|---|
| YOLO11n | 2.60 | 6.4 | the project's baseline; base of most 2025 road-damage papers (RS-YOLOv11n, Enhanced YOLOv11 on RDD2022 India, DMS-YOLO) |
| YOLOv8n | 3.13 | 8.6 | the base most road-damage papers improve on (YOLOv8-PD, SEA-YOLOv8, YOLO-ROC; RSDD uses YOLOv8s) |
| YOLO26n | 2.39 | **5.4** | newest; NMS-free; **least compute**; small-object loss changes |
| YOLOv10n | 2.28 | 6.7 | NMS-free; part of the YOLOv7–v10 comparison on RDD2022 |
| YOLOv9t | **2.08** | 8.1 | **fewest parameters** of the pretrained models |
| YOLO12n | 2.57 | 7.4 | attention-based |
| YOLOv5nu | 2.63 | 7.6 | the older baseline in many pothole papers |
| *optional:* YOLO26n-P2 | 2.45 | 7.1 | extra high-resolution (stride 4) head for small objects |
| *optional:* YOLOv8n-ghost | 1.84 | 5.6 | cheapest; GhostConv layers (only part of the pretrained weights fit) |
| *reference only:* YOLO11s | 9.41 | 21.4 | 3.6× the parameters of YOLO11n; not trained by default |

(Measured with Ultralytics 8.4.223, layers fused, as the models are after fine-tuning for 2 classes: starting from
COCO weights keeps the COCO-sized class layers, so they are slightly larger than a model built from scratch for 2
classes. The notebook measures every trained model again. Not included: YOLOv8n-P2, 3.32 M but 16.8 GFLOPs.)

**What you get for each model** (validation and test splits):
* **General:** precision, recall, mAP50, mAP75, mAP50-95, AP per class, F1.
* **Small objects:** AP, AP50, AP75 and AR100 for small / medium / large objects, by two definitions:
  * **COCO**: small < 32×32 px. In this data only about 40–60 boxes per split are this small, so the number is noisy.
  * **relative** (the project's definition): small < 1% of the image area (< 72×72 px on 720×720), medium 1–5%.
    About 320–340 boxes per split, so this is the more reliable small-object number.
  * How many small objects are actually found at the chosen confidence (for example `61/337`).
* **Cost:** parameters, GFLOPs, weight file size, time per image on the GPU (FP32, FP16) and on the CPU.

**How to run**
1. Settings: **Accelerator GPU** (T4 or P100; only one GPU is used), **Internet on**.
2. Add-ons → Secrets: a Hugging Face token named **`HF_TOKEN`** with **write** access, switched on for this notebook.
   Checkpoints and results are saved to a private model repo in your account (`CKPT_REPO`).
3. **Save Version → Save & Run All**. This runs in the background (up to 12 hours) even if you close the browser.

**Stopping and resuming.** If the session ends or you stop it, nothing is lost: training stops cleanly before Kaggle's
12-hour limit, and the latest checkpoint is copied to Hugging Face every `SYNC_MINUTES` and whenever training is
stopped. Just **run the notebook again** (Save & Run All, or Run All): finished models are skipped, a half-trained
model continues from its last epoch, and a trained but not yet evaluated model is evaluated.

**Time.** About 1–2.5 hours per model on a T4 (100 epochs or fewer if it stops improving), plus about 10 minutes of
evaluation. All 7 models take about 10–17 hours, so 1 or 2 runs of the notebook. Kaggle gives 30 GPU hours a week.
""")

code(r"""
# ---------------- CONFIG ----------------
HF_DATASET = "aiswarya9302/RDD2022_India_2class_balance"   # the 2-class data (output of RDD_India_2class_balance)
DATA_ZIP   = "RDD2022_India_2class.zip"
CKPT_REPO  = "auto"   # private HF model repo for checkpoints and results; "auto" = <your HF user>/rdd-india-yolo-comparison

# trained and evaluated one after another, in this order. "name": "weights", or "model.yaml:weights" to build a
# variant and copy the matching pretrained weights into it.
MODELS = {
    "yolo11n":  "yolo11n.pt",    # 2.60 M parameters, 6.4 GFLOPs: project baseline
    "yolov8n":  "yolov8n.pt",    # 3.13 M, 8.6
    "yolo26n":  "yolo26n.pt",    # 2.39 M, 5.4: least compute
    "yolov10n": "yolov10n.pt",   # 2.28 M, 6.7
    "yolov9t":  "yolov9t.pt",    # 2.08 M, 8.1: fewest parameters
    "yolo12n":  "yolo12n.pt",    # 2.57 M, 7.4
    "yolov5nu": "yolov5nu.pt",   # 2.63 M, 7.6
    # optional small-object / cheaper variants (remove the # to add them):
    # "yolo26n-p2":    "yolo26n-p2.yaml:yolo26n.pt",     # 2.45 M, 7.1: extra stride-4 head for small objects
    # "yolov8n-ghost": "yolov8n-ghost.yaml:yolov8n.pt",  # 1.84 M, 5.6: cheapest
    # reference only (3.6x the compute of yolo11n):
    # "yolo11s": "yolo11s.pt",   # 9.41 M, 21.4
}
SEEDS    = [0]      # e.g. [0, 1, 2] later for mean +- std; every seed is one more full run of every model
EPOCHS   = 100
PATIENCE = 30       # stop a model early if val mAP50-95 has not improved for this many epochs (0 = never stop early)
IMGSZ    = 640      # the images are 720x720; 736 keeps full resolution (can help small objects, ~30% slower)
BATCH    = 32
WORKERS  = 4
CACHE    = "ram"    # images kept in memory (fastest); use "disk" or False if memory runs out
EXTRA_TRAIN_ARGS = {}   # any other Ultralytics train setting, the same for every model, e.g. {"cos_lr": True}

SESSION_HOURS = 11.5    # Kaggle ends a session at 12 h; training stops cleanly before this and saves to HF
SYNC_MINUTES  = 10      # copy the latest checkpoint to HF at most this often (and always when a model stops or ends)
LATENCY_GPU_IMAGES, LATENCY_CPU_IMAGES = 200, 30   # images timed one by one for the speed numbers

# advanced
DEVICE        = 0       # one GPU (the stop/save hooks do not reach multi-GPU training)
DATA_DIR      = "/tmp/rdd_data"   # outside /kaggle/working, so the images are not copied into the notebook output
STOP_MARGIN_MIN = 20    # do not start a new model with less than this many minutes left in the session
ULTRALYTICS_VERSION = "8.4.223"   # fixed, so a checkpoint saved in one session resumes the same way in the next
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
(TOOLS / "yolo_compare.py").write_text(""" + repr(MODULE) + r""")
sys.path.insert(0, str(TOOLS))
import yolo_compare as yc
import ultralytics, torch
print("ultralytics", ultralytics.__version__, "| torch", torch.__version__, "| GPU:",
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
if DEVICE != "cpu" and not torch.cuda.is_available():
    raise RuntimeError("No GPU. Settings > Accelerator: choose GPU T4 or P100, then run again.")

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
if CKPT_REPO == "auto":
    CKPT_REPO = f"{me['name']}/rdd-india-yolo-comparison"
api.create_repo(CKPT_REPO, repo_type="model", private=True, exist_ok=True)
print("checkpoints and results go to the private repo", CKPT_REPO)

# ---- session clock: when did this session start? ----
def session_start():
    try:
        import psutil
        t = psutil.Process(1).create_time()   # the container's first process starts with the session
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
    # attached as a Kaggle input (unpacked or the zip), unpacked earlier in this session, or downloaded from HF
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
        os.remove(z)   # free disk
    return dd / "data.yaml"

DATA = find_data()
print(DATA.read_text())
for sp in ("train", "val", "test"):
    imgs = list((DATA.parent / sp / "images").glob("*"))
    print(f"{sp:5s} {len(imgs):5d} images")
""")

md("""## 2. Plan

What is already done (here or on Hugging Face from an earlier session). `new`: not started; `partial`: training
stopped part way and continues from its last epoch; `trained`: needs evaluation; `evaluated`: done.""")
code(r"""
RUNS = W / "runs"
sync = yc.HubSync(api, CKPT_REPO, W, every_min=SYNC_MINUTES)
PLAN = [(f"{name}_s{seed}", name, spec, seed) for seed in SEEDS for name, spec in MODELS.items()]
hub = sync.files(refresh=True)
for run, name, spec, seed in PLAN:
    print(f"{run:22s} {spec:32s} {yc.run_status(run, RUNS / run, hub)}")
""")

md("""## 3. Train and evaluate, one model after another

Each model is trained and then evaluated before the next one starts. The log shows Ultralytics' training output; after
each evaluation a short summary is printed. If time runs out, the cell stops with a message and the latest checkpoint
is on Hugging Face: run the notebook again to continue.""")
code(r"""
CFG = dict(data=str(DATA), runs=str(RUNS), epochs=EPOCHS, imgsz=IMGSZ, batch=BATCH, workers=WORKERS, device=DEVICE,
           patience=PATIENCE, cache=CACHE, extra_train_args=EXTRA_TRAIN_ARGS, min_minutes=STOP_MARGIN_MIN,
           latency_gpu_images=LATENCY_GPU_IMAGES, latency_cpu_images=LATENCY_CPU_IMAGES)

def show(res):
    e = res["efficiency"]
    print(f"\n{res['run']}: {e['params_M']:.2f} M parameters, {e['GFLOPs']:.1f} GFLOPs, "
          + ", ".join(f"{k.replace('_total_ms', '')} {e[k]:.1f} ms" for k in e if k.endswith("_total_ms")))
    for split in ("val", "test"):
        u, c, r, a = (res[split]["ultralytics"], res[split]["coco"]["coco"], res[split]["coco"]["relative"],
                      res[split]["at_conf"])
        print(f"  {split:4s} P {u['P']:.3f}  R {u['R']:.3f}  mAP50 {u['mAP50']:.3f}  mAP50-95 {u['mAP50_95']:.3f} | "
              f"AP small: COCO {c['small']['AP']:.3f} ({c['small']['n_gt']} boxes), relative {r['small']['AP']:.3f} "
              f"({r['small']['n_gt']}) | found at conf {a['conf']:.2f}: {a['detected_relative_small']}/"
              f"{a['n_relative_small']} small")

FINISHED = True
for run, name, spec, seed in PLAN:
    status = yc.run_status(run, RUNS / run, sync.files())
    if status == "evaluated":
        print(f"{run}: already done")
        continue
    yc.fetch_run(sync, run, RUNS / run, status)
    cfg = {**CFG, "seed": seed}
    try:
        if status in ("new", "partial"):
            yc.train_run(run, spec, cfg, sync, deadline=DEADLINE)
        if time.time() > DEADLINE - 15 * 60:
            raise yc.SessionLimit(f"less than 15 minutes left; {run} is trained and will be evaluated next time")
        show(yc.evaluate_run(run, cfg, sync))
    except yc.SessionLimit as e:
        FINISHED = False
        print(f"\nSTOPPED: {e}\nEverything so far is saved on Hugging Face ({CKPT_REPO}). "
              "Run the notebook again (Save & Run All) to continue from here.")
        break
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
sync.wait()
print("\nALL MODELS TRAINED AND EVALUATED" if FINISHED else "\nNOT FINISHED YET: run the notebook again")
""")

md("""## 4. Comparison

Sorted by **validation** mAP50-95: choose the model on validation, and report its **test** numbers (choosing by
test would make the test score optimistic). The table is also saved to `comparison/` here and on Hugging Face.""")
code(r"""
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown

def compare():
    rows, sizes = [], []
    for run, name, spec, seed in PLAN:
        mp = RUNS / run / "eval" / "metrics.json"
        if not mp.exists():
            sync.download(f"{run}/eval/metrics.json", mp)
        if not mp.exists():
            continue
        m = json.loads(mp.read_text())
        rows.append(yc.summary_row(m))
        for split in ("val", "test"):
            for scheme in ("coco", "relative"):
                for size, v in m[split]["coco"][scheme].items():
                    if isinstance(v, dict):
                        sizes.append({"model": name, "seed": seed, "split": split, "definition": scheme, "size": size,
                                      "boxes": v["n_gt"], "AP": v["AP"], "AP50": v["AP50"], "AP75": v["AP75"],
                                      "AR100": v["AR100"], **{f"AP50_{k}": pc["AP50"] for k, pc in v["per_class"].items()}})
    if not rows:
        print("no model is evaluated yet: nothing to compare")
        return
    df = pd.DataFrame(rows)
    OUT = W / "comparison"; OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / "comparison_all_columns.csv", index=False)
    pd.DataFrame(sizes).to_csv(OUT / "size_metrics.csv", index=False)

    MAIN = {"name": "model", "params_M": "params (M)", "GFLOPs": "GFLOPs", "gpu_fp16_ms": "GPU FP16 ms/img",
            "cpu_ms": "CPU ms/img", "val_mAP50_95": "val mAP50-95", "mAP50": "test mAP50", "mAP50_95": "test mAP50-95",
            "AP50_crack": "test AP50 crack", "AP50_pothole": "test AP50 pothole", "AP_coco_small": "test AP small (COCO)",
            "AP_rel_small": "test AP small (<1% area)", "AP50_rel_small": "test AP50 small (<1% area)",
            "detected_relative_small": "small found @conf", "F1@conf": "test F1 @conf"}
    num = [c for c in MAIN if c not in ("name", "detected_relative_small") and c in df]
    if df["seed"].nunique() > 1:   # several seeds: mean (std) per model
        g = df.groupby("name")[num]
        table = g.mean().round(3).astype(str) + " (" + g.std().round(3).astype(str) + ")"
        table = table.reset_index().assign(order=lambda t: g.mean()["val_mAP50_95"].reindex(t["name"]).values)
        table = table.sort_values("order", ascending=False).drop(columns="order").rename(columns=MAIN)
    else:
        table = df.sort_values("val_mAP50_95", ascending=False)[[c for c in MAIN if c in df]].rename(columns=MAIN)
        table = table.round(3).reset_index(drop=True)
    table.to_csv(OUT / "comparison.csv", index=False)
    try:
        (OUT / "comparison.md").write_text(table.to_markdown(index=False))
    except ImportError:   # to_markdown needs the tabulate package
        (OUT / "comparison.md").write_text(table.to_string(index=False))
    display(table)

    # ---- charts (one hue for one series; two hues + legend for two) ----
    INK, INK2, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"
    plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
    best = df.groupby("name").mean(numeric_only=True)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.grid(color="#e6e6e6", linewidth=0.8); ax.set_axisbelow(True)
    ax.scatter(best["GFLOPs"], best["mAP50_95"], s=64, color=BLUE, edgecolor="white", linewidth=2, zorder=3)
    for n, r in best.iterrows():
        ax.annotate(n, (r["GFLOPs"], r["mAP50_95"]), xytext=(6, 4), textcoords="offset points", color=INK, fontsize=9)
    ax.margins(x=0.15, y=0.12)
    ax.set_xlabel(f"GFLOPs per {IMGSZ}x{IMGSZ} image (lower = cheaper)")
    ax.set_ylabel("test mAP50-95")
    ax.set_title("Accuracy vs compute", color=INK, loc="left")
    fig.tight_layout(); fig.savefig(OUT / "accuracy_vs_gflops.png", dpi=150, bbox_inches="tight"); plt.show()

    order = best.sort_values("AP_rel_small").index
    y = range(len(order)); h = 0.38
    fig, ax = plt.subplots(figsize=(7, 0.55 * len(order) + 1.4))
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.8); ax.set_axisbelow(True)
    ax.barh([i + h / 2 + 0.01 for i in y], best.loc[order, "AP_rel_small"], height=h, color=BLUE,
            label="small = under 1% of the image area")
    ax.barh([i - h / 2 - 0.01 for i in y], best.loc[order, "AP_coco_small"], height=h, color=ORANGE,
            label="small = under 32x32 px (COCO; few boxes, noisy)")
    ax.set_yticks(list(y)); ax.set_yticklabels(order)
    ax.set_xlabel("test AP (IoU 0.50:0.95) on small objects")
    ax.set_title("Small-object AP", color=INK, loc="left")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, -0.16 - 0.4 / len(order)), fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / "small_object_ap.png", dpi=150, bbox_inches="tight"); plt.show()

    sync.push(OUT, "comparison", ["*"], "comparison table", block=True)
    print("saved in", OUT, "and on Hugging Face:", CKPT_REPO + "/comparison")

compare()
""")

md(r"""
## 5. Reading the results

* **Pick on validation, report test.** The table is sorted by validation mAP50-95. If two models are within about
  one point, they are effectively tied with one seed; prefer the cheaper one (fewer GFLOPs, faster) or add seeds
  (`SEEDS = [0, 1, 2]`) to check.
* **Small objects:** look first at *AP small (<1% area)*: it rests on about 330 boxes per split. *AP small (COCO)* uses
  under 32×32 px and has only about 40–60 boxes per split, so a difference of a few points there can be chance.
  `small found @conf` says how many small objects the model really reports at the confidence chosen on validation.
* **Speed** depends on the GPU (the name is in `metrics.json`); parameters and GFLOPs do not, so they are the
  numbers to compare with papers.
* **The COCO-style numbers** (AP small, AP medium, …) come from this notebook's own predictions with pycocotools, so
  they can differ slightly from Ultralytics' mAP column. Compare models within one column, not across columns.
* `size_metrics.csv` has every split × definition × size, with per-class AP50, for the thesis tables.
* **For the thesis:** report the data version (two classes, grouped split, train pothole images oversampled, val and
  test unchanged), the settings above (epochs, image size, batch, seed), and the Ultralytics version. Results from
  earlier experiments on the previous version of the data (different labels and split) cannot be put in the same table.

**Next step after choosing a model:** use it as the base for the small-object improvements (for example a P2 head,
or the improvements from the papers) and compare each change with this baseline under the same settings.
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}, "accelerator": "GPU"},
      "nbformat": 4, "nbformat_minor": 5}
out = HERE / "YOLO_lightweight_comparison.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("wrote", out)

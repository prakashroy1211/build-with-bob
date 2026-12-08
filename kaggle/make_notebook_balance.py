#!/usr/bin/env python3
"""Generate kaggle/RDD_India_2class_balance.ipynb: merge the three crack classes into one and balance crack vs
pothole by augmenting pothole images (train split only).

Self-contained: the notebook carries data_tools/rdd_balance.py, data_tools/rdd_official_fix.py and the reviewed
decision CSVs. It uses the rectify notebook's output if that is attached as input, otherwise it rebuilds the
rectified data itself from the official zip. Re-run this script after changing any of those files.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
from nb_shared import FETCH_OFFICIAL, HF_SETUP  # noqa: E402

FILES = {"rdd_official_fix.py": REPO / "data_tools" / "rdd_official_fix.py",
         "rdd_balance.py": REPO / "data_tools" / "rdd_balance.py"}
FILES.update({n: REPO / "data_tools" / "audit_results" / n
              for n in ("label_decisions_v2.csv", "official_conflict_decisions.csv", "official_reviewed_keeps.csv")})

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})


md(r"""
# RDD2022 India: one crack class, and more pothole images

What it does:
1. **Rectified 4-class data:** uses the output of the rectify notebook if you attached it, or rebuilds it here from
   the official zip (same fixes, about 5 minutes).
2. **Merge:** D00 (longitudinal), D10 (transverse) and D20 (alligator) become one class, **crack**. D40 stays as
   **pothole**. Crack boxes that now cover the same region are merged into one.
3. **Balance, train split only:** augmented copies of pothole images are added (flip and/or zoom, plus brightness,
   contrast, colour, blur or noise). Only images that hold potholes and **no cracks** are copied, so the crack count
   does not grow. **val and test are never augmented**, so their scores are honest and comparable.

Counts on the rectified data (grouped split, train):

| | images with a crack | images with a pothole | crack boxes | pothole boxes | images with no damage |
|---|---:|---:|---:|---:|---:|
| after merging | 1,629 | 1,080 (ratio 0.66) | 2,431 | 2,223 (ratio 0.91) | 3,224 of 5,394 (60%) |
| + `BALANCE_BY = "images"` (default): 405 copies | 1,629 | 1,485 (0.91) | 2,431 | 3,038 (1.25) | 3,224 of 5,799 (56%) |
| + `BALANCE_BY = "boxes"`: 95 copies | 1,629 | 1,175 (0.72) | 2,431 | 2,431 (1.00) | 3,224 of 5,489 (59%) |

So after the merge the classes are already close in **boxes** (potholes come about 2 per image). The gap is in
**images**: fewer images show a pothole. Balancing images fully would make potholes outnumber cracks in boxes, so
copying stops when pothole boxes reach `MAX_BOX_RATIO` (1.25) x crack boxes. The exact numbers are printed below.

The larger imbalance is **damage vs no damage**: 60% of the images have no damage at all. They teach the model what
is *not* damage (fewer false alarms), so they are kept by default. `MAX_BG_FRACTION` can drop some of them; test that
as an experiment rather than assuming it helps.

**How to run:** Internet on, CPU is enough (about 10 minutes), then Save Version so the output is kept.
""")

code(r"""
# ---------------- CONFIG ----------------
WORK          = "/kaggle/working"
SOURCE        = "auto"    # "auto": the rectify notebook's output if attached (a folder holding yolo4/data.yaml, or
                          #         RDD2022_India_rectified.zip), otherwise rebuild it here from the official zip
                          # "rebuild": always rebuild; or a path to a yolo4 folder or to RDD2022_India_rectified.zip
# used only when rebuilding (same meaning as in the rectify notebook)
HF_DATASET    = "aiswarya9302/RDD_Official_Dataset"
ZIP_NAME      = "RDD2022_India_Official.zip"
SPLIT         = "grouped" # "grouped" (near-duplicate frames kept together) or "hf" (split of HF_SPLIT_FROM)
HF_SPLIT_FROM = "aiswarya9302/RDD_2022India_balanced_augmented"
LEAK_POLICY   = "move"
MY_DECISIONS  = []        # your filled review_template.csv files from the rectify notebook

# merge
CLASS_MAP     = {"D00": "crack", "D10": "crack", "D20": "crack", "D40": "pothole"}   # None drops a class
DEDUP_IOU     = 0.7       # crack boxes that now cover the same region (IoU >= this) become one box

# balance (train split only)
AUGMENT_CLASS = "pothole" # or "auto": the class with fewer images (or boxes) in train
BALANCE_BY    = "images"  # "images": images with a pothole -> as many as images with a crack
                          # "boxes":  pothole boxes -> as many as crack boxes
TARGET_RATIO  = 1.0
MAX_BOX_RATIO = 1.25      # stop before pothole boxes exceed this x crack boxes (None = no limit)
MAX_COPIES    = 2         # augmented copies per source image at most
MAX_BG_FRACTION = None    # e.g. 0.3: drop train images without damage until they are <= 30% of train; None keeps all
SEED          = 0

UPLOAD_TO     = None      # e.g. "your-name/RDD2022_India_2class": private HF dataset (needs a write HF_TOKEN)
""")

code("import os, sys, json, csv, shutil, subprocess, zipfile\nfrom pathlib import Path\n"
     "W = Path(WORK); TOOLS = W / 'tools'; TOOLS.mkdir(parents=True, exist_ok=True)\n"
     + "".join(f"(TOOLS / {n!r}).write_text({p.read_text()!r})\n" for n, p in FILES.items()) + HF_SETUP + r"""
sys.path.insert(0, str(TOOLS))
import rdd_official_fix as rf
from IPython.display import Markdown, Image as ShowImage, display

def tool(script, *args, echo=True):
    cmd = [sys.executable, str(TOOLS / script), *map(str, args)]
    print("$", script, args[0] if args else "", "...")
    r = subprocess.run(cmd, capture_output=True, text=True)
    if echo or r.returncode: print(r.stdout[-3000:])
    if r.stderr.strip(): print(r.stderr[-3000:], file=sys.stderr)
    r.check_returncode()
print("tools written to", TOOLS)
""" + FETCH_OFFICIAL)

md("## 1. Rectified 4-class data")
code(r"""
def unpack_rectified(z):
    d = W / "rectified_in"
    if not (d / "yolo4" / "data.yaml").exists():
        with zipfile.ZipFile(z) as zf:
            zf.extractall(d, members=[m for m in zf.namelist() if m.startswith("yolo4/")])
    return d / "yolo4"

def find_rectified():
    if SOURCE not in ("auto", "rebuild"):
        p = Path(SOURCE)
        return unpack_rectified(p) if p.suffix == ".zip" else (p if (p / "data.yaml").exists() else p / "yolo4")
    if SOURCE == "auto" and Path("/kaggle/input").exists():
        for y in sorted(Path("/kaggle/input").glob("**/yolo4/data.yaml")):
            print("using the rectified data attached in", y.parent)
            return y.parent
        for z in sorted(Path("/kaggle/input").glob("**/RDD2022_India_rectified.zip")):
            print("using the attached", z)
            return unpack_rectified(z)
    return None

Y4 = find_rectified()
if Y4 is None:
    print("no rectified data attached: rebuilding it from the official release")
    OUT4 = W / "rectified"
    if not (OUT4 / "yolo4" / "data.yaml").exists():
        ROOT = fetch_official()
        AUD = W / "audit"
        tool("rdd_official_fix.py", "audit", "--root", ROOT, "--out", AUD, "--workers", os.cpu_count() or 4, echo=False)
        dec = [TOOLS / "label_decisions_v2.csv", TOOLS / "official_conflict_decisions.csv"] + list(MY_DECISIONS)
        args = ["fix", "--root", ROOT, "--audit", AUD, "--out", OUT4, "--decisions", *dec]
        if SPLIT == "hf":
            from huggingface_hub import HfApi
            files = HfApi(token=os.environ.get("HF_TOKEN") or None).list_repo_files(HF_SPLIT_FROM, repo_type="dataset")
            sm = {}
            for f in files:
                p = f.split("/")
                if len(p) >= 3 and p[-2] == "images" and p[-1].endswith(".jpg") and "_aug" not in p[-1]:
                    sm[p[-1][:-4]] = p[-3]
            with open(W / "split_map.csv", "w") as fh:
                fh.write("image,split\n" + "".join(f"{k},{v}\n" for k, v in sorted(sm.items())))
            args += ["--split-map", W / "split_map.csv", "--leak-policy", LEAK_POLICY]
        tool("rdd_official_fix.py", *args, echo=False)
    Y4 = OUT4 / "yolo4"
print("4-class data:", Y4, {sp: len(list((Y4 / sp / "images").glob("*"))) for sp in ("train", "val", "test")})
""")

md("""## 2. Merge the cracks, balance the train split

`stats.md` (shown below) gives every count before and after; `augment_log.csv` lists each new image with its
source image and the changes applied; `samples_aug.jpg` shows originals next to their copies with the boxes drawn,
so you can check that the boxes still sit on the potholes.""")
code(r"""
OUT2 = W / "rdd_2class"
args = ["--src", Y4, "--out", OUT2, "--map", json.dumps(CLASS_MAP), "--dedup-iou", DEDUP_IOU,
        "--augment", AUGMENT_CLASS, "--balance-by", BALANCE_BY, "--target-ratio", TARGET_RATIO,
        "--max-box-ratio", MAX_BOX_RATIO or 0, "--max-copies", MAX_COPIES, "--seed", SEED]
if MAX_BG_FRACTION is not None:
    args += ["--max-bg-fraction", MAX_BG_FRACTION]
tool("rdd_balance.py", *args, echo=False)
display(Markdown((OUT2 / "stats.md").read_text()))
if (OUT2 / "samples_aug.jpg").exists():
    display(ShowImage(filename=str(OUT2 / "samples_aug.jpg"), width=1000))
""")

md("## 3. Package (and optionally upload)")
code(r"""
zpath = W / "RDD2022_India_2class.zip"
with zipfile.ZipFile(zpath, "w", zipfile.ZIP_STORED) as zf:   # JPEGs do not compress; storing is faster
    for f in sorted(OUT2.rglob("*")):
        if f.is_file():
            zf.write(f, f.relative_to(OUT2).as_posix())
print("wrote", zpath, round(zpath.stat().st_size / 1e6), "MB")
shutil.rmtree(W / "official", ignore_errors=True)   # the unpacked official zip is not needed any more
if UPLOAD_TO:
    from huggingface_hub import HfApi
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(UPLOAD_TO, repo_type="dataset", private=True, exist_ok=True)
    api.upload_file(path_or_fileobj=str(zpath), path_in_repo=zpath.name, repo_id=UPLOAD_TO, repo_type="dataset",
                    commit_message="RDD2022 India, crack/pothole, train balanced")
    print("uploaded to", UPLOAD_TO)
""")

md("""## Training on it, and notes for the paper

* Train with `data=/kaggle/working/rdd_2class/data.yaml` (2 classes: crack, pothole), e.g.
  `python scripts/run_experiment.py --data /kaggle/working/rdd_2class/data.yaml ...` from the repository, or
  `YOLO("yolo11n.pt").train(data=".../data.yaml")`. In another notebook, attach this notebook's output and point to
  `/kaggle/input/<this notebook>/rdd_2class/data.yaml`.
* **Show that balancing helps; do not assume it.** Train once on the merged data without copies (`MAX_COPIES = 0`)
  and once with them, same split and seeds, and compare pothole AP and crack AP on the same test set.
* Ultralytics already augments every batch on the fly (mosaic, flips, colour). The copies here add more pothole
  examples per epoch on top of that; say so in the paper.
* Write in the paper: the three crack classes were merged; pothole images in train were oversampled with
  augmentation (how many, which operations, from `stats.md`); val and test were not changed.
* Results with 2 classes cannot be compared directly with 4-class RDD2022 results from other papers.
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = HERE / "RDD_India_2class_balance.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("wrote", out)

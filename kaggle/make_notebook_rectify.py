#!/usr/bin/env python3
"""Generate kaggle/RDD_India_rectify.ipynb: audit and rectify the official RDD2022 India release.

The notebook is self-contained: it carries data_tools/rdd_official_fix.py and the reviewed decision CSVs, so it needs
neither the repository nor any attached dataset (only Internet). Re-run this script after changing any of them.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
TOOL = (REPO / "data_tools" / "rdd_official_fix.py").read_text()
DEC = {name: (REPO / "data_tools" / "audit_results" / name).read_text()
       for name in ("label_decisions_v2.csv", "official_conflict_decisions.csv", "official_reviewed_keeps.csv")}

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})


md(r"""
# RDD2022 India (official release): find and fix the dataset problems

Input: `RDD2022_India_Official.zip` from the Hugging Face dataset `aiswarya9302/RDD_Official_Dataset` (the official
release: 7,706 annotated training images in Pascal VOC, 1,959 test images without labels). Its annotations are
identical, box for box, to the official RDD2022 India annotations.

**What the audit found** (every image and every box was checked by the code below; the judgement calls were checked
by eye):

| problem | how many | what this notebook does |
|---|---:|---|
| unreadable, truncated, blank or wrong-size images; XML parse errors; XML/image mismatches | 0 | checked again on every run |
| exact duplicate images | 0 | checked again |
| images stored rotated (EXIF orientation tag 3, 6 or 8; no boxes on them) | 3 (2 train, 1 test) | pixels turned upright, tag removed |
| invalid class code `D0w0` | 1 box | dropped (set `CODE_MAP` to keep it as another class) |
| image annotated twice (`India_000575`) | 1 pair | merged into one box |
| same region labelled with two of D00/D10/D20/D40 | 19 pairs | 10 decided from close-ups (a pothole box drawn on a crack, a manhole or a joint; a crack box on a crosswalk), 2 already in the earlier review, 10 left for you |
| same region labelled with two other codes (D44 + D01 ...) | 14 pairs | reported only (these codes are not in the 4-class protocol) |
| D20 "road band" boxes over plain asphalt, D20 boxes without cracks, zebra crossings, duplicates, paint (earlier box-by-box review) | 172 boxes | dropped |
| near-duplicate frames (the same spot seconds apart, grey correlation >= 0.98) | 98 pairs, 134 images | kept together in one split; 33 pairs straddle the official train/test, 27 val/test images of your current split have a near-duplicate in another split |
| pothole boxes with white paint inside | 37 left | review sheets |
| wide "group" boxes | 94 | 33 dropped, 61 kept in the earlier review |

**Outputs** (`/kaggle/working/rectified`): `voc/` (Pascal VOC, every official class, corrected), `yolo4/` (D00, D10,
D20, D40 with `data.yaml`), `split.csv`, `changes.csv` (one row per change, for the paper), `README.md`; plus
`audit/` and `review/` (sheets and `review_template.csv`). Nothing in the source dataset is modified.

**How to run:** Internet on; CPU is enough (about 5 minutes). A GPU is needed only for `MODEL_CHECK`.

**Your part (the review loop):** open the sheets in `review/` (each case has an id such as `CLA3`, the same id as in
`review_template.csv`). For each row fill `action`:
`keep` (label is right) · `drop` (not damage) · `relabel` + `new_class` (e.g. D40 -> D20) · `adjust` + `new_xmin..new_ymax`
(pixels) · `add` (a predicted box from the model check that really is missing damage; `new_class` if the class is
different). Leave `action` empty if unsure. Upload the file as a Kaggle dataset, list it in `MY_DECISIONS`, run again:
answered cases are applied, logged in `changes.csv`, and not asked again.
""")

code(r"""
# ---------------- CONFIG ----------------
HF_DATASET    = "aiswarya9302/RDD_Official_Dataset"
ZIP_NAME      = "RDD2022_India_Official.zip"
WORK          = "/kaggle/working"
NEAR_DUP_R    = 0.98      # near-duplicate frames: 64x64 grey correlation (checked by eye: >= 0.98 is the same spot)
SPLIT         = "grouped" # "grouped": new 70/15/15 split, near-duplicate frames kept together
                          # "hf": keep the split of HF_SPLIT_FROM (your current experiments) and handle leaks (LEAK_POLICY)
HF_SPLIT_FROM = "aiswarya9302/RDD_2022India_balanced_augmented"
LEAK_POLICY   = "move"    # SPLIT="hf": "move" val/test frames that have a near-duplicate in another split to train, or "report"
APPLY_REVIEWED= True      # apply the decisions shipped with this notebook (earlier review + class conflicts)
MY_DECISIONS  = []        # your filled review_template.csv files, e.g. ["/kaggle/input/my-rdd-review/review_template.csv"]
CODE_MAP      = {"D0w0": None}   # invalid class codes: None = drop, or a code such as "D00"
MODEL_CHECK   = "off"     # "off" | "2fold": train YOLO11n on each half, predict the other half (GPU, ~2 h)
                          #       | "weights": predict with MODEL_WEIGHTS (biased if that model was trained on these images)
MODEL_WEIGHTS = None
MC_EPOCHS     = 60
MC_IMGSZ      = 640
MC_LIMIT      = None      # max images per fold (quick test); None = all
ZIP_VOC_IMAGES= False     # the VOC train images are the same files as yolo4/*/images; True adds them again (~+500 MB)
UPLOAD_TO     = None      # e.g. "your-name/RDD2022_India_rectified": private HF dataset (needs a write HF_TOKEN)
""")

code("import os, sys, json, csv, shutil, subprocess, zipfile\nfrom pathlib import Path\n"
     "W = Path(WORK); TOOLS = W / 'tools'; TOOLS.mkdir(parents=True, exist_ok=True)\n"
     f"(TOOLS / 'rdd_official_fix.py').write_text({TOOL!r})\n"
     + "".join(f"(TOOLS / {n!r}).write_text({t!r})\n" for n, t in DEC.items()) + r"""
try:
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
except Exception:
    pass   # the official dataset is public; a token is only needed for UPLOAD_TO
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
sys.path.insert(0, str(TOOLS))
import rdd_official_fix as rf
from IPython.display import Markdown, Image as ShowImage, display

def tool(*args, echo=True):
    cmd = [sys.executable, str(TOOLS / "rdd_official_fix.py"), *map(str, args)]
    print("$", args[0], "...")
    r = subprocess.run(cmd, capture_output=True, text=True)
    if echo or r.returncode: print(r.stdout[-3000:])
    if r.stderr.strip(): print(r.stderr[-3000:], file=sys.stderr)
    r.check_returncode()
print("tool and decision files written to", TOOLS)
""")

md("## 1. Download and unpack the official release")
code(r"""
SRC = W / "official"
if not any(SRC.glob("**/train/annotations/xmls")):
    from huggingface_hub import hf_hub_download
    z = hf_hub_download(HF_DATASET, ZIP_NAME, repo_type="dataset", token=os.environ.get("HF_TOKEN") or None,
                        local_dir=str(W / "download"))
    with zipfile.ZipFile(z) as zf:
        zf.extractall(SRC)
    os.remove(z)   # free disk
ROOT = rf.find_layout(SRC)
print("dataset folder:", ROOT, {d.name: len(list((d / "images").glob("*"))) for d in sorted(ROOT.iterdir()) if (d / "images").is_dir()})
""")

md("## 2. Audit every image and every box (read-only)")
code(r"""
AUD = W / "audit"
tool("audit", "--root", ROOT, "--out", AUD, "--near-dup-r", NEAR_DUP_R, "--workers", os.cpu_count() or 4, echo=False)
display(Markdown((AUD / "summary.md").read_text()))
""")

md("""## 3. Rectify

Order: invalid class codes, boxes outside the image, reviewed decisions (shipped, then yours), exact duplicates,
doubled annotations, same-class duplicates (IoU >= 0.85), upright pixels for EXIF-rotated images. Then the split.""")
code(r"""
OUT = W / "rectified"
if OUT.exists(): shutil.rmtree(OUT)
dec = ([TOOLS / "label_decisions_v2.csv", TOOLS / "official_conflict_decisions.csv"] if APPLY_REVIEWED else []) + list(MY_DECISIONS)
args = ["fix", "--root", ROOT, "--audit", AUD, "--out", OUT, "--near-dup-r", NEAR_DUP_R, "--code-map", json.dumps(CODE_MAP)]
if dec: args += ["--decisions", *dec]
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
    print(f"split of {HF_SPLIT_FROM}:", {s: list(sm.values()).count(s) for s in ("train", "val", "test")})
    args += ["--split-map", W / "split_map.csv", "--leak-policy", LEAK_POLICY]
tool(*args, echo=False)
display(Markdown((OUT / "README.md").read_text()))
""")

md("""## 4. Review sheets for what needs a person

Each tile: the whole image with every box (boxes under review drawn thick) and a close-up. Boxes already decided
(shipped decisions and yours) are not asked again. Fill `review/review_template.csv` and feed it back via
`MY_DECISIONS`.""")
code(r"""
REV = W / "review"
if REV.exists(): shutil.rmtree(REV)
decided = [TOOLS / n for n in ("label_decisions_v2.csv", "official_conflict_decisions.csv", "official_reviewed_keeps.csv")] + list(MY_DECISIONS)
tool("sheets", "--root", ROOT, "--audit", AUD, "--out", REV, "--decided", *decided)
for f in sorted(REV.glob("*_01.jpg")):
    print(f.name); display(ShowImage(filename=str(f), width=900))
""")

md("""## 5. Optional: model check (likely missing labels, false labels, wrong classes)

A person cannot look at 7,706 images box by box in reasonable time. This step lets a detector point at the images
worth looking at. With `"2fold"`, two YOLO11n models are trained, each on one half of the training images (near-duplicate
frames kept in the same half), and each predicts the half it never saw, so every image gets an unbiased prediction.
Flags: `MODEL_MISSING` (confident prediction where nothing is labelled), `MODEL_FALSE` (a label no prediction
overlaps), `MODEL_CLASS` (labelled one class, confidently predicted another). They are suggestions for review, never
applied automatically.""")
code(r"""
if MODEL_CHECK != "off":
    try:
        import ultralytics
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "-q", "install", "ultralytics==8.4.223"], check=True)
    from ultralytics import YOLO
    import random, torch
    dev = 0 if torch.cuda.is_available() else "cpu"
    Y = OUT / "yolo4"
    imgs = {p.stem: p for p in Y.glob("*/images/*.jpg")}
    groups = {r["image"]: (r["dup_group"] or r["image"]) for r in csv.DictReader(open(OUT / "split.csv"))}

    def predict(model, stems):
        res = {}
        for k in range(0, len(stems), 64):
            batch = stems[k:k + 64]
            for s, r in zip(batch, model.predict([str(imgs[s]) for s in batch], conf=0.05, iou=0.5, imgsz=MC_IMGSZ,
                                                  device=dev, verbose=False)):
                res[s] = [[model.names[int(c)].split("_")[0], round(float(p), 3), [round(float(v), 1) for v in b]]
                          for c, p, b in zip(r.boxes.cls, r.boxes.conf, r.boxes.xyxy)]
        return res

    preds = {}
    if MODEL_CHECK == "weights":
        stems = sorted(imgs)[:MC_LIMIT]
        preds = predict(YOLO(MODEL_WEIGHTS), stems)
    else:
        gl = sorted(set(groups.values())); random.Random(0).shuffle(gl)
        half = {g: k % 2 for k, g in enumerate(gl)}
        folds = [[s for s in sorted(imgs) if half[groups.get(s, s)] == f][:MC_LIMIT] for f in (0, 1)]
        for f in (0, 1):
            d = W / f"fold{f}"
            if d.exists(): shutil.rmtree(d)
            tr = folds[f]; rng = random.Random(f); va = set(rng.sample(tr, max(1, len(tr) // 10)))
            for s in tr:
                sp = "val" if s in va else "train"
                (d / sp / "images").mkdir(parents=True, exist_ok=True); (d / sp / "labels").mkdir(parents=True, exist_ok=True)
                os.symlink(imgs[s], d / sp / "images" / f"{s}.jpg")
                shutil.copy(imgs[s].parent.parent / "labels" / f"{s}.txt", d / sp / "labels" / f"{s}.txt")
            (d / "data.yaml").write_text(f"path: {d}\ntrain: train/images\nval: val/images\nnc: 4\nnames:\n"
                                         + "".join(f"  {k}: {v}\n" for k, v in rf.NAMES4.items()))
            m = YOLO("yolo11n.pt")
            m.train(data=str(d / "data.yaml"), epochs=MC_EPOCHS, imgsz=MC_IMGSZ, batch=32 if dev == 0 else 8, device=dev,
                    project=str(W / "modelcheck"), name=f"fold{f}", exist_ok=True, plots=False, verbose=False)
            best = W / "modelcheck" / f"fold{f}" / "weights" / "best.pt"
            preds.update(predict(YOLO(str(best)), folds[1 - f]))   # predict the half this model never saw
    (W / "preds.json").write_text(json.dumps(preds))
    tool("modelcheck", "--root", ROOT, "--pred", W / "preds.json", "--out", W / "model_flags.csv")
    tool("sheets", "--root", ROOT, "--audit", AUD, "--out", W / "review_model", "--extra-flags", W / "model_flags.csv",
         "--decided", *decided, "--max-per-issue", 120,
         "--issues", "MODEL_MISSING", "MODEL_FALSE", "MODEL_CLASS")
    for f in sorted((W / "review_model").glob("MODEL_*_01.jpg")):
        print(f.name); display(ShowImage(filename=str(f), width=900))
else:
    print("MODEL_CHECK is off")
""")

md("## 6. Package (and optionally upload)")
code(r"""
for d in (AUD, REV):
    shutil.copytree(d, OUT / d.name, dirs_exist_ok=True)
if (W / "review_model").exists():
    shutil.copytree(W / "review_model", OUT / "review_model", dirs_exist_ok=True)
zpath = W / "RDD2022_India_rectified.zip"
with zipfile.ZipFile(zpath, "w", zipfile.ZIP_STORED) as zf:   # JPEGs do not compress; storing is faster
    for f in sorted(OUT.rglob("*")):
        rel = f.relative_to(OUT)
        if f.is_file() and (ZIP_VOC_IMAGES or rel.parts[:3] != ("voc", "train", "images")):
            zf.write(f, rel.as_posix())
    if not ZIP_VOC_IMAGES:
        zf.writestr("voc/train/images/README.txt", "The VOC train images are the same files as yolo4/{train,val,test}/images "
                    "(same names, same pixels). Copy them here to use the VOC layout.\n")
print("wrote", zpath, round(zpath.stat().st_size / 1e6), "MB")
if UPLOAD_TO:
    from huggingface_hub import HfApi
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(UPLOAD_TO, repo_type="dataset", private=True, exist_ok=True)
    api.upload_file(path_or_fileobj=str(zpath), path_in_repo="RDD2022_India_rectified.zip",
                    repo_id=UPLOAD_TO, repo_type="dataset", commit_message="rectified RDD2022 India")
    print("uploaded to", UPLOAD_TO)
""")

md("""## Notes for the paper

* Say which changes were made and why: `changes.csv` lists every one (image, box, rule, reason), `README.md` counts them.
* The decisions were proposed from the images (close-ups at full resolution), not by a road engineer. Spot-check them
  before submitting, and say in the paper that a person checked the labels.
* Near-duplicate frames: report results on a split that keeps them together (`SPLIT = "grouped"`), or on the current
  split with `LEAK_POLICY = "move"`; say which.
* The 1,959 official test images have no labels (RDD2022 never released them), so they cannot be used for evaluation.
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = HERE / "RDD_India_rectify.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("wrote", out)

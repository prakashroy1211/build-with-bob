# RDD2022-India (targeted D10 augmentation): label audit

> **Read `LABEL_FIX_V2.md` first.** This audit was run on the Hugging Face labels. Their class 3 "D40_pothole" turned
> out to be the official D44/D01/D43/D11/D50 classes, not potholes, so every D40 statistic and "paint labelled as
> pothole" finding below describes those non-pothole boxes. The D00/D10/D20 findings still hold. Labels v2 uses the
> official classes.

All numbers below were computed from the dataset files
(`aiswarya9302/RDD_2022India_balanced_augmented`, revision `13a0760`) with
`data_tools/rdd_audit.py`. Raw outputs: `data_tools/audit_results/`. The counts reproduce the project's own
audit notebook (images, objects, per-class counts, COCO size bins, 107 sub-pixel boxes); duplicate and overlap
counts differ only through the thresholds (same-class IoU ≥ 0.85 here vs ≥ 0.90 there, and cross-class pairs
are counted separately here).

The augmented release is the original release (`aiswarya9302/RDD_2022India`) plus 88 `_aug` training images:
80 randomly sampled shared label files are byte-identical in both repositories.

## 1. Composition

| split | images | positive | background | objects | D00 | D10 | D20 | D40 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 5,456 | 2,290 | 3,166 | 3,750 | 1,171 | 150 | 1,452 | 977 |
| val | 1,172 | 465 | 707 | 743 | 223 | 11 | 307 | 202 |
| test | 1,166 | 441 | 725 | 723 | 229 | 7 | 286 | 201 |

All 7,794 images are 720 × 720. 58–62 % of every split are background images (empty label files are
intentional negatives, not errors).

## 2. "Small" depends on the definition

| definition | small (train / val / test) | share |
|---|---|---:|
| COCO absolute area at 640 px (< 32²) | 60 / 11 / 10 | 1.4–1.6 % |
| **relative area (< 1 % of the image)** | **762 / 134 / 134** | **≈ 19–20 %** |

Under COCO bins the test split has 10 small objects, so COCO AP-small cannot support any claim. The paper should
define small damage by **relative area** (the project's earlier definition) and report object counts per
stratum. 96 % of the relative-small test objects are D00 (68) or D40 (61).

**Geometry by class** (all splits; native pixels):

| class | median box w × h | wider than tall | compact (< 2:1) | elongated (2–4) | thin (≥ 4:1) |
|---|---|---:|---:|---:|---:|
| D00 longitudinal | 80 × 120 | 27 % | 1,088 | 442 | 93 |
| D10 transverse | 238 × 47 | 93 % | 19 | 27 | 122 |
| D20 alligator | 290 × 164 | 88 % | 1,131 | 823 | 91 |
| D40 pothole | 88 × 87 | 46 % | 1,028 | 256 | 96 |

Most D00 boxes are *compact* although the cracks are thin: a crack that runs diagonally in perspective gets an
axis-aligned box that is mostly road. Hence the method uses diagonal as well as horizontal/vertical line
kernels.

## 3. Label problems found

| issue | train | val | test | images | handling |
|---|---:|---:|---:|---:|---|
| **Doubled annotation**: the label file repeats its own box list (two annotation passes kept) | 6 pairs | 2 | 2 | 5 | **auto-merged** |
| same-class duplicate, IoU ≥ 0.85 (subset of the above) | 4 | 2 | 2 | 5 | auto-merged |
| **Cross-class conflict**: same region labelled with two classes, IoU ≥ 0.70 | 3 pairs | 0 | 2 | 5 | review |
| **Painted marking labelled as pothole** (≥ 10 % paint-like pixels in a D40 box) | 11 | 0 | 5 | 16 | review |
| **Group / road-band box** (≥ 90 % of image width or ≥ 40 % of its area) | 76 | 18 | 19 | 110 | review |
| **Orientation mismatch** (D00 box ≥ 3× wider than tall, or D10 ≥ 2× taller than wide) | 6 | 2 | 1 | 9 | review |
| loose-box heuristic (top 3 % per class, black-hat response concentrated in a small part of the box) | 117 | 22 | 20 | 151 | optional review |
| box exceeds the image by < 0.5 px (rounding) | 85 | 10 | 12 | 103 | auto-clipped |

Visual checks (contact sheets in `docs/figures/`):

* **Cross-class conflicts are real label mismatches.** `India_002991` labels a zebra crossing as both D40 and D20;
  `India_005830` puts D20 and D00 on one diagonal crack; two of the five conflicts are in **test**
  (`India_000285`, `India_007377`). See `audit_CROSS_CLASS_01.jpg`.
* **Painted lane and edge lines are labelled D40.** 9 of the 10 highest-scoring D40 boxes enclose paint
  (`test/India_004675`, `train/India_006327`, `test/India_006787`, `test/India_007543`, `train/India_008655`,
  ...); the tenth (`train/India_001118`) is a crack labelled as a pothole. See `audit_PAINT_IN_POTHOLE_01.jpg`.
* **Road-band boxes ("poor localisation")**: mostly D20 boxes spanning the full road width just above the bonnet,
  sometimes over ordinary asphalt. They are easy to match at IoU 0.5 and may inflate D20 AP while teaching
  "lower road band = D20". See `audit_GROUP_BOX_01.jpg`.
* **Doubled annotations** (`audit_DOUBLED_ANNOTATION_01.jpg`) are in the source labels, not caused by the D10
  augmentation (identical in the original release).
* **No duplicated frames across splits.** A 256-bit perceptual-hash search found no near-identical images across
  train/val/test; the closest pairs (`audit_closest_cross_split_frames.jpg`) are different places photographed
  from the same vehicle (same bonnet, same road type). The split is therefore leak-free at frame level but shares
  capture routes: report results as within-campaign generalisation.

## 4. Annotation noise, measured

> **Correction (labels v2).** The official annotations show that these 10 pairs are not two annotation passes over potholes: each pair is one D01 construction-joint box and one D44 white-line box drawn over the same painted strip (two different official objects). Their disagreement is at best a rough proxy for box-placement noise, measured on non-damage classes, and must not be described as measured pothole annotation noise. Treat ρ = 0.046 and τ_s = 0.05 as hyperparameters (sensitivity in the tolerance phase), or measure the noise properly: have a person re-draw about 100 boxes per class without seeing the originals and compare.

The five doubled-annotation files contain 10 boxes annotated twice (see the correction above). Their disagreement:

| quantity | value |
|---|---|
| boxes (median size) | 86 × 102 px at 720 |
| edge disagreement between the two passes | median 2 px, mean 3.7 px, max 31 px |
| implied per-edge noise σ (σ_diff / √2) | 5.1 px = **4.6 % of the box side** |
| IoU between the two passes | mean **0.87**, min 0.55 |

Even a perfect detector therefore reaches only IoU ≈ 0.87 against these labels on compact potholes. Small and
elongated boxes have a lower ceiling (`figures/label_noise_ceiling.png`). This calibrates the method's
short-axis tolerance τ_s = 0.05.

## 5. Cleaning protocol used for the experiments

1. **Automatic, unambiguous fixes on all splits:** merge doubled annotation sets and same-class duplicates
   (IoU ≥ 0.85), clip boxes to the image. Result: 10 merges (train 6, val 2, test 2); test objects 723 → 721.
2. **Manual review (recommended, ~2–3 hours):** `data_tools/audit_results/review_decisions_template.csv` lists
   all 301 flagged boxes with a suggested action. Fill `action` (keep / drop / relabel / adjust); apply with
   `rdd_audit.py clean --decisions <csv>`. By default decisions change **train and val only**; evaluate test
   with original labels for comparability and, separately, with `--decision-splits train,val,test`.
   Ideally two people review independently and you report agreement (Cohen's κ) for the paper.
3. Every change is logged in `changes.csv` (split, image, action, old and new lines, reason) and should be
   published with the paper.

# Labels v2: the pothole class was wrong, and how it is fixed

## What was wrong

Every box in the source dataset (`aiswarya9302/RDD_2022India`, and the augmented copy
`aiswarya9302/RDD_2022India_balanced_augmented` built from it) was matched against the official RDD India Pascal-VOC
annotations (7,706 images; the RDD2020 and RDD2022 India releases contain the same images and boxes). Every box
matched an official box with IoU ≥ 0.9, so the class each box came from is known exactly:

| class in the dataset | official classes it actually holds | boxes |
|---|---|---:|
| 0 `D00_longitudinal_crack` | D00 longitudinal crack | 1,555 (all of them) |
| 1 `D10_transverse_crack` | D10 transverse crack | 68 (all) |
| 2 `D20_alligator_crack` | D20 alligator crack | 2,021 (all) |
| 3 `D40_pothole` | **D44 white-line blur 1,062 + D01 longitudinal construction joint 179 + D43 crosswalk blur 57 + D11 transverse joint 45 + D50 manhole 28 + "D0w0" 1** | 1,372 |
| — (missing) | **D40 pothole** | **3,187 official potholes are not in the dataset** |

So the "pothole" class contains no potholes; it is mostly faded lane markings. The standard RDD/CRDDC 4-class
protocol keeps D00, D10, D20 and D40 and drops D01, D11, D43, D44 and D50. The dataset kept the wrong group.
`docs/figures/label_fix_v2_examples.jpg` shows three validation images, with the old labels on the left and v2 on the right.

**Consequence:** every model trained so far (Phase A0, `docs/RESULTS_PHASE_A0.md`) learned and was scored on
lane-marking boxes as "potholes". Those numbers are not comparable with any published RDD result, and all
experiments have to be re-run on labels v2. Many "paint labelled as pothole" findings in the earlier audit
(`docs/LABEL_REVIEW.md`) were this same error.

## What labels v2 is

1. **Official classes.** All labels are rebuilt from the official XML with the standard mapping
   (D00→0, D10→1, D20→2, D40→3; the other codes are dropped). The images, the train/val/test split and the 88
   augmented copies stay those of `RDD_2022India_balanced_augmented`, so nothing else changes.
2. **Augmented copies.** The 88 `*_aug1/_aug2` images are small affine warps of 44 training images. Their warp is
   recovered by image registration (OpenCV ECC). On the classes that were already correct it reproduces the
   existing augmented boxes almost exactly: 191 of 192 boxes at IoU ≥ 0.9, the last at 0.79. The official
   potholes are carried into the augmented copies through the same warp (86 boxes).
3. **Reviewed decisions** (`data_tools/audit_results/label_decisions_v2.csv`, one row per box, keyed by
   coordinates; 172 removals plus one reversed decision kept for the record). They are applied to **train and val only**, so the main test set stays exactly the official one.

| source of the decision | train | val | test (only in the "relabelled test" copy) |
|---|---:|---:|---:|
| D20 "road band" boxes over plain asphalt or windscreen reflections (group-box review) | 21 | 3 | 5 |
| D20 boxes with no crack texture (texture screening, then a visual check of every candidate: 173 train/val and 32 test candidates, 137 dropped) | 96 | 23 | 18 |
| D20 zebra crossing or duplicate, D00 full-width duplicate (earlier flagged-box review) | 4 | 0 | 1 |
| D40 box on a white painted mark (pothole review) | 1 (+2 augmented copies) | 0 | 0 |
| **boxes changed** | **124** | **26** | **24** |

On top of this, the automatic fixes of `rdd_audit.py clean` merge one doubled annotation (val).

### Box counts (after the automatic fixes)

| split | images | D00 | D10 | D20 | D40 | images without boxes |
|---|---:|---:|---:|---:|---:|---:|
| old train | 5,456 | 1,171 | 150 | 1,452 | 977 *(not potholes)* | 3,166 |
| **v2 train** | 5,456 | 1,170 | 150 | 1,332 | 2,319 | 3,179 |
| old val | 1,172 | 223 | 11 | 307 | 202 *(not potholes)* | 707 |
| **v2 val** | 1,172 | 223 | 11 | 281 | 505 | 704 |
| old test | 1,166 | 229 | 7 | 286 | 201 *(not potholes)* | 725 |
| **v2 test** (official) | 1,166 | 229 | 7 | 286 | 445 | 711 |

D40 is now the largest class and mostly small (242 of 445 test potholes are under 1 % of the image). D10 still has
only 7 test objects, so its AP stays noisy. Report it, but do not draw conclusions from it.

## What was checked, and what was not

- Checked: the class mapping (every box against the official XML); the augmented warps; the D00/D10/D20 boxes
  (identical to the old labels except for the decisions above); pothole boxes on 16 images, including 6 source/augmented
  pairs; the 42 pothole boxes with the most "paint" pixels (mostly real potholes on pale, dusty roads; one dropped);
  4 full-width pothole boxes (badly broken road; kept); `rdd_audit.py audit` on the result.
- **Not done:** boxes are not tightened. The audit still lists 211 boxes as loose, and a box can't be tightened
  reliably without a person drawing it. Of the 3,270 official pothole boxes, only the ones listed above were looked at.
- **Please verify:** the decisions were made by Claude from the images, not by a road engineer. They are
  conservative (a box is kept when in doubt), but spot-check the CSV and the review sheets before submitting, and
  say in the paper that the labels were checked by a person. Phase `PL` of the Kaggle notebook measures the
  effect of the review (official vs reviewed train labels, same official test set).

## How to use it

On Kaggle both notebooks do this automatically. By hand:

```bash
# images from the Hugging Face dataset, labels from the repository
python data_tools/rebuild_from_official.py apply --root DATA/augmented \
    --labels-zip data_tools/fixed_labels/india_labels_v2_official.zip \
    --decisions data_tools/audit_results/label_decisions_v2.csv --out DATA/rdd_v2
python data_tools/rdd_audit.py clean --root DATA/rdd_v2 --out DATA/clean_v2      # automatic fixes
# official labels only (no review):   omit --decisions
# supplementary "relabelled test":     add --decision-splits train,val,test
```

To change a decision, edit `label_decisions_v2.csv` (`action` = `drop`, `relabel` + `new_class`, or `keep`) and
re-run `apply`. Every change is logged in `changes_vs_official.csv` next to the labels.

To rebuild the zip from the official XML (RDD2020 `train.zip` → `India/annotations/xmls`, or the RDD2022 India
release):

```bash
python data_tools/rebuild_from_official.py build --xml-dir RDD2020/India/annotations/xmls \
    --root DATA/augmented --labels-zip data_tools/fixed_labels/india_labels_v2_official.zip
```

## For the paper

- Describe the dataset as "RDD2022 India, four classes (D00, D10, D20, D40) following the CRDDC protocol",
  with the split and augmentation of the balanced dataset, and the label review above. Cite Arya et al.
  (RDD2020 / RDD2022). The labels in `fixed_labels/` are derived from their annotations, so keep the attribution
  and licence of the original data when sharing them.
- Do not use any Phase A0 number.
- If the Hugging Face dataset is shared publicly, its class 3 should be fixed there too (or the dataset card should
  say so). This repository does not change it.

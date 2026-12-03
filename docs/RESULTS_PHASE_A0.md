# Phase A0 results and error analysis (seed 0) — WITHDRAWN

> **Do not use these numbers.** These models were trained and evaluated on the Hugging Face labels, whose class 3
> "D40_pothole" contains no potholes (it is official D44 white-line blur, D01/D11 joints, D43, D50; the 3,187
> official potholes are missing). See `LABEL_FIX_V2.md`. The protocol conclusions below (NMS IoU 0.5, threshold on
> validation, paired bootstrap) are about evaluation, not about the labels, and are kept; every model comparison
> must be re-done on labels v2.

Four models trained on Kaggle (T4 × 2, 150 epochs, 640 px, cleaned labels, seed 0), then re-analysed on CPU from
the saved checkpoints with `scripts/analyze_errors.py`. Raw numbers: `docs/results/phaseA0_error_analysis.json`.

**Status: one seed.** Treat every difference as provisional until seeds 1 and 2 are run (Phase 2, P1).

## 1. Headline metrics (Ultralytics `val`, default NMS IoU 0.7, from the Kaggle notebook)

| Model | val P | val R | val mAP50 | val mAP50-95 | test P | test R | test mAP50 | test mAP50-95 |
|---|---|---|---|---|---|---|---|---|
| YOLO11n + TAL (baseline) | 0.513 | 0.382 | 0.397 | 0.193 | 0.391 | 0.338 | 0.332 | 0.155 |
| YOLO11n + NT-TAL | 0.463 | 0.411 | 0.380 | 0.174 | 0.362 | 0.345 | 0.325 | 0.140 |
| **LiNT + TAL** | 0.491 | 0.391 | **0.404** | **0.204** | 0.371 | 0.363 | **0.348** | **0.159** |
| LiNT + NT-TAL | 0.512 | 0.390 | 0.394 | 0.177 | 0.382 | 0.332 | 0.334 | 0.148 |

Relative-small test objects found at confidence ≥ 0.25: 37 / 49 / 43 / 49 of 134; "found but low confidence":
63 / 51 / 57 / 46 (from the notebook).

Ultralytics "P" is the mean over the four classes, and D10 (7 test objects) scores 0. That alone caps mean
precision at about 0.75 × the other classes' precision. Report micro precision at a validation-chosen threshold
as well (§4).

## 2. Free improvement: NMS IoU 0.5 (no retraining)

pycocotools AP on test (same checkpoints, same predictions, only NMS changed):

| Model | NMS 0.7 mAP50 | NMS 0.5 mAP50 | without D10 (NMS 0.5) | mAP50-95 (NMS 0.5) |
|---|---|---|---|---|
| YOLO11n + TAL | 0.322 | **0.335** | 0.445 | 0.149 |
| YOLO11n + NT-TAL | 0.317 | 0.322 | 0.427 | 0.134 |
| LiNT + TAL | 0.347 | **0.358** | 0.477 | 0.149 |
| LiNT + NT-TAL | 0.321 | 0.332 | 0.442 | 0.141 |

Validation mAP50 rises the same way (LiNT + TAL 0.385 → 0.399), so 0.5 is a validation-justified choice. Use it for
**every** model in the paper (`--nms-iou 0.5`, now the default in `run_experiment.py`). Class-agnostic NMS, per-class
thresholds and two-model ensembles (WBF) gave no consistent extra gain.

## 3. Where the false positives come from (test, threshold chosen on val)

| FP type | YOLO11n + TAL, NMS 0.7 | YOLO11n + TAL, NMS 0.5 | LiNT + TAL, NMS 0.5 |
|---|---|---|---|
| duplicate (same object twice) | 38 (13 %) | 5 (2 %) | 7 (3 %) |
| class confusion | 10 (3 %) | 9 (4 %) | 11 (4 %) |
| localisation (IoU 0.1–0.5 with a same-class label) | 102 (36 %) | 85 (37 %) | 87 (35 %) |
| on an image without damage | 64 (22 %) | 63 (27 %) | 78 (32 %) |
| on a damaged image, away from any label | 72 (25 %) | 69 (30 %) | 64 (26 %) |
| total FP / TP | 286 / 326 | 231 / 324 | 247 / 341 |

* **Localisation** false positives are mostly D20 (51–58), consistent with the road-band / group-box labels found in
  the audit: the model draws a different box granularity than the annotator. Cleaning those labels (manual review of
  the 113 group boxes) targets this directly.
* **About half** of the false positives are hallucinations on road texture (no overlap with any label).
* A fixed "bonnet" region filter does **not** help: 25–28 % of labelled damage has its centre in the bottom 15 % of
  the image, and every cutoff tested lowered mAP50.
* **Class confusion is rare** (≤ 4 %). The classifier distinguishes the classes; the hard part is *whether* damage is
  present.

## 4. Precision–recall at a validation-chosen precision target (NMS 0.5, test)

| Target precision (chosen on val) | YOLO11n + TAL: test P / R | LiNT + TAL: test P / R |
|---|---|---|
| 0.60 | 0.597 / 0.434 | 0.612 / 0.447 |
| 0.70 | 0.720 / 0.322 | 0.715 / **0.372** |
| 0.80 | 0.808 / 0.227 | 0.792 / **0.301** |

Thresholds chosen on val transfer to test within about 0.02 precision. At equal precision, LiNT finds 5–7 points
more damage.

## 5. Small, thin and large damage (test, NMS 0.5, AP50)

| Model | small (< 1 %, n = 134) | medium (n = 318) | large (n = 271) | compact | elongated | thin (≥ 4:1, n = 41) |
|---|---|---|---|---|---|---|
| YOLO11n + TAL | 0.170 | 0.244 | 0.462 | 0.305 | 0.384 | 0.303 |
| YOLO11n + NT-TAL | 0.196 | 0.251 | 0.364 | 0.291 | 0.365 | 0.344 |
| **LiNT + TAL** | **0.245** | **0.286** | 0.397 | **0.325** | **0.396** | **0.390** |
| LiNT + NT-TAL | 0.218 | 0.269 | 0.360 | 0.310 | 0.349 | 0.333 |

LiNT + TAL minus YOLO11n + TAL (point estimate; 95 % CI from a paired bootstrap over test images, 1,000
resamples): overall **+0.023** (+0.001 to +0.041); small **+0.075** (−0.004 to +0.182); medium **+0.042** (+0.013 to
+0.069); large −0.065 (−0.242 to +0.008, not significant). The architecture helps small, medium and thin damage, which is
the paper's claim. Large-object AP may suffer; check with more seeds.

## 6. What did not help (and why)

* **NT-TAL (ET-IoU targets):** more small objects cross the 0.25 threshold (37 → 49), but precision and mAP50-95 fall
  and large-object AP drops. ET-IoU saturates at 1 for every prediction inside the tolerance, so confidence stops
  ranking boxes by quality. Follow-ups implemented: **NC-TAL** (`--assign nctal`, IoU divided by the measured
  label-noise ceiling; monotone, so a better box never gets a lower target) and the decoupled **`ntta_nc`** (tolerant
  IoU chooses positives; calibrated IoU sets the target).
* **Higher inference resolution with a 640-trained model** (736 / 800 px): worse (mAP50 0.331 / 0.328 vs 0.358). Train
  at the higher resolution if you want to test it (Phase 2, P3).
* **Test-time augmentation:** mAP50 0.360 vs 0.358, mAP50-95 0.157 vs 0.149, precision 0.636 vs 0.580 at lower
  recall, for about 2.5× the inference cost. Report only as an "offline accuracy" setting.
* **D10:** the model has not learned transverse cracks (test scores ≤ 0.05 on all 7 objects). Only 50 real D10
  instances exist for training. Multi-country pretraining (Phase 2, P5) is the principled fix; class weighting
  (`--cls-pw 0.5`) is a cheap partial one.

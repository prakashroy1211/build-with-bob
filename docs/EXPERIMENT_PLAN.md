# Experiment plan (paper-grade protocol)

## Phase 2 (current) — on labels v2

**Labels v2.** The Hugging Face labels' class 3 holds no potholes (`LABEL_FIX_V2.md`), so Phase A0 is withdrawn and
every run below is (re-)trained on labels v2: official 4-class annotations, reviewed decisions on train/val
(`label_decisions_v2.csv`), official test labels. Runs go to a new folder, `runs_v2`; nothing from `runs_lint` is
merged. The model choices below came from Phase A0. They are kept as the starting plan, but the P1/P3 results on
labels v2 decide them again.

Decisions taken from Phase A0 (`RESULTS_PHASE_A0.md`):

* **Evaluation protocol:** NMS IoU **0.5** for every model (raised validation and test mAP50 of all four models by
  1.1–1.3 points and removed ~85 % of duplicate false positives). `run_experiment.py --nms-iou 0.5` is the default.
* **Main model:** LiNT architecture + standard TAL (best mAP50 / mAP50-95; +2.3 test AP50 over YOLO11n with a 95 %
  bootstrap CI above zero; small +7.5, medium +4.2, thin +8.7 AP50).
* **NT-TAL is not used as is:** it raised small-object recall at the 0.25 threshold but lowered precision, mAP50-95 and
  large-object AP. Its successors **NC-TAL** (`nctal`) and **`ntta_nc`** are tested in P3.
* Run order and budget (`kaggle/LiNT_YOLO_phase2.ipynb`, set `PHASE`):

| PHASE | runs | question | ≈ GPU-h |
|---|---|---|---:|
| P1 | YOLO11n+TAL, LiNT+TAL, seeds 0, 1 and 2 (two Kaggle sessions) | is the LiNT gain larger than seed noise? | 15 |
| P5a, P5b | YOLO11m teacher; LiNT+TAL and YOLO11n+TAL distilled from it (Ultralytics `distill_model`, `dis=6`) | precision/accuracy at zero inference cost | 15 |
| P3 | NT-TAL on YOLO11n and LiNT; LiNT + `nctal`, + `ntta_nc`, + `nctal` with `nc_power=0.5` | assigner table; keep NT-TAL's recall gain without its precision loss | 13 |
| P4 | LiNT+TAL and YOLO11n+TAL **trained** at 800 px | small damage (inference-only upscaling hurt) | 8 |
| P6 | pretrain on RDD2022 without India (40 ep), fine-tune on India (3 seeds) | D10 and small damage have too few examples | 12 |
| P2 | dlrb_plain / dlrb_acnet / dlrb / sdi / lint_plus (+TAL) | which block matters | 12 |
| P7 | LiNT+TAL with `cls_pw=0.5` | rare D10 | 2.5 |
| PL | YOLO11n+TAL and LiNT+TAL (seed 0) on the official labels without the review | does the label review help? (same official test) | 5 |
| P8 | RF-DETR-S at 704 px (`scripts/rfdetr_baseline.py`) | transformer baseline / teacher | 5 |
| PC | final model = LiNT + every change that helped on **validation**, seeds 0-2; YOLO11n+TAL with the same recipe, seeds 0-2 | the paper's final model and its fair baseline | 15-20 |

**PC selection rule** (`scripts/select_components.py`, decided before any test score is read): each candidate from
P3/P4/P5b/P6/P7 is "LiNT + TAL + one change" at seed 0. A change is kept if its best validation mAP50 exceeds
LiNT + TAL (seed 0) by more than max(0.005, seed-to-seed std of LiNT + TAL over seeds 0-2); of the assigners only the
best is kept. The same-recipe baseline gets everything that is not LiNT's own (labels, resolution, teacher, class
weights, pretraining), so the remaining gap is the architecture plus the assigner. Both use labels v2, like every
other phase. PC also evaluates them on a supplementary "relabelled test" (the same review applied to test). Report the final model
against both the same-recipe YOLO11n and plain LiNT + TAL (paired bootstrap per seed), and state in the paper that
the changes were combined for the first time in PC (interactions are not guaranteed to be additive).

Runs from earlier Kaggle versions on labels v2 are merged via `PREV_OUT` (only their `runs_v2` folders).

Report precision at validation-chosen precision targets (0.7 / 0.8) in addition to mAP, as in
`RESULTS_PHASE_A0.md` §4.

---

## Phase 1 plan (kept for reference)

Status legend: **DONE** = run and verified in this repository; **TO RUN** = needs a GPU (Kaggle T4).

## 0. What is already verified (DONE, CPU)

| Check | Result |
|---|---|
| DLRepConv re-parameterisation (all branch presets, k = 5, 7) | fused output equals multi-branch output (max abs diff ~1e-6) |
| Every architecture preset at initialisation | output **identical** to pretrained YOLO11n (diff = 0.0) |
| Pretrained transfer in real training | 493/499 tensors transferred (only the 4-class output layer is new) |
| Ultralytics `fuse()` / `is_fused()` / validation / ONNX export | DLRepConv folded automatically; ONNX export runs |
| NT-TAL assigner inside Ultralytics training | used by the saved checkpoint (`LiNTDetectionModel`, mode `ntta`) |
| Evaluator | AP = 1 for perfect detections; fast bootstrap AP equals pycocotools to 5 decimals |
| End-to-end runner | train, then official val, stratified eval, efficiency, results row (smoke run, 1 epoch) |
| Unit tests | `python -m pytest -q tests` → 17 passed |

Measured complexity (fused, deployment form, 640 × 640):

| Model | Params (M) | GFLOPs | Note |
|---|---:|---:|---|
| YOLO11n (baseline) | 2.598 | 6.44 | matches the project's recorded YOLO11n |
| + DLRB only (`dlrb`, `dlrb_plain`, `dlrb_acnet`) | 2.635 | 7.19 | identical deployed graph for all three |
| + SDI only (`sdi`) | 2.614 | 6.65 | |
| **LiNT-YOLO (`lint`)** | **2.652** | **7.40** | +2.1 % params, +15 % FLOPs |
| `lint_plus` (DLRB also at P4/C4) | 2.692 | 7.53 | |
| YOLO11n + P2 head (project's earlier N2, from notes) | 2.66 | 10.3 | +60 % FLOPs |

CPU latency in this container (ONNX Runtime, 4 cores, batch 1, 640): YOLO11n 42 ms, LiNT 48 ms. These numbers
are only indicative; measure on the T4 with `scripts/benchmark.py`.

## 1. Fixed protocol (identical for every run)

* Data: `RDD2022-India (targeted D10 augmentation)` after **automatic cleaning** (`data_tools/rdd_audit.py clean`):
  10 doubled-annotation pairs merged (train 6, val 2, test 2), sub-pixel boxes clipped. Test objects 723 → 721.
  Manual review decisions (if you make them) are applied to **train and val only** in the main experiments;
  the test labels change only through the automatic, unambiguous fixes. Report every change (`changes.csv`).
* Initialisation: COCO-pretrained `yolo11n.pt` for every model (new blocks start as identity).
* Schedule: 150 epochs, patience 50, batch 32, SGD/AdamW chosen by Ultralytics `optimizer=auto`, default
  augmentation (mosaic, close_mosaic = 10), `imgsz = 640`, `deterministic=True`, seeds {0, 1, 2}.
* Model selection: best epoch by **validation** fitness (Ultralytics default). Test is evaluated once per run.
* Headline metrics: Ultralytics `val` on test (P, R, mAP50, mAP50-95, per-class AP50).
* Stratified metrics (`lint_yolo/evaluate.py`, pycocotools engine):
  * relative area: small < 1 %, medium 1–5 %, large ≥ 5 % of the image (test: 134 / 318 / 271 objects);
  * elongation: compact < 2, elongated 2–4, thin ≥ 4 (test: 454 / 228 / 41);
  * COCO absolute at 640 px, **only for reference** (test has 10 COCO-small objects).
* Operating point: best-F1 threshold chosen on **val**, applied to test; failure taxonomy (detected / low-conf
  / mislocalised / missed) for every stratum, the same categories as the project's earlier error analysis.
* Significance: 3 seeds (mean ± std) **and** paired bootstrap over test images (1,000 resamples, 95 % CI) for the
  difference to the baseline (`python -m lint_yolo.evaluate compare`).
* Efficiency: fused params, GFLOPs, T4 FP16 latency (batch 1), ONNX Runtime CPU latency.

**A gain counts only if** (i) the 3-seed mean improves by more than ~2 × the seed std, (ii) the paired
bootstrap 95 % CI excludes 0, and (iii) overall mAP50 does not drop. Report per-class AP for D10 but never
judge on it (7 test objects).

## 2. Phases (run in this order; Kaggle notebook `kaggle/LiNT_YOLO_kaggle.ipynb`)

Estimated cost: about 1.5–2.5 GPU-hours per run on one T4 (less with T4 × 2 DDP). Kaggle gives ~30 GPU-h/week.

| Phase | Runs | Question it answers | Seeds | ≈ GPU-h |
|---|---|---|---|---:|
| **A** | `yolo11+tal`, `yolo11+ntta`, `lint+tal`, `lint+ntta` | 2 × 2: does each contribution help alone, and together? | 3 | 24 |
| **C** | `lint` + `iou` / `nwd` / `inner` / `ntta_iso` | is NT-TAL better than prior tiny-object similarities, and does anisotropy matter? | 3 | 24 |
| **B** | `dlrb_plain`, `dlrb_acnet`, `dlrb`, `sdi`, `lint_plus` (all `+ntta`) | which architectural piece matters? `dlrb_plain` vs `dlrb` isolates re-parameterisation at **identical inference cost** | 2–3 | 20–30 |
| **D** | `lint+ntta`, τ_l ∈ {0.10, 0.30}, τ_s = 0.02 | sensitivity of the tolerance | 1 | 6 |
| **E** | `yolo11+tal`, `lint+ntta` on **original** labels | effect of the label cleaning | 3 | 12 |
| **F** | YOLOv8n ± NT-TAL, YOLO11s ± NT-TAL, YOLO26n | generality of NT-TAL; placement among detectors | 1–3 | 10–20 |
| **G** (recommended for a journal) | best model on a 2nd Indian dataset (N-RDD2024) | does it transfer beyond RDD2022-India? | 3 | 10 |
| **H** (optional) | baseline and best model at `imgsz=736` | native-resolution gain vs cost | 1–3 | 8 |

Run Phase A seed 0 first (`PHASE="A0"` in the notebook, ~8 GPU-h) to get an early signal before committing
the full budget.

## 3. Decision rules after Phase A

| Outcome | Interpretation | Next step |
|---|---|---|
| `yolo11+ntta` > baseline, small-object low-conf share falls | the diagnosis holds: supervision, not resolution, was the bottleneck | full plan |
| `lint+tal` > baseline, `ntta` adds nothing | architecture is the contribution; reframe the paper around DLRep/SDI | run B, C anyway |
| neither helps beyond noise | report as a rigorous negative/benchmark paper (dataset audit + protocol are still publishable), and try `imgsz=736`, `tau_l` sweep | D, H |
| `ntta` raises mAP50 but lowers mAP50-95 | expected trade-off (targets less IoU-ranked); report both, discuss | D (smaller τ) |

## 4. Threats to validity (write these into the paper)

* **Single random split from one capture campaign.** Train and test share routes and the same vehicle (the
  bonnet is visible in every image). A perceptual-hash search found no duplicated frames across splits
  (closest pair verified visually as different scenes), but results measure within-campaign generalisation.
  Phase G addresses this.
* **Label noise remains in test** (group boxes, painted markings, cross-class duplicates). Report results on
  both the original and the cleaned test labels; the ranking of methods should not depend on it.
* **Few objects in some strata** (D10: 7, COCO-small: 10, thin: 41). Always print n next to AP.
* **Operating threshold** chosen on val; never tune on test.

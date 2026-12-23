# Project hand-off: small road damage detection in Indian street-view images

This file is a full summary of one long working session (30 Nov – 23 Dec 2026) with an AI assistant. Give it to a new
chat so it knows everything done so far. Every number below was measured in a real Kaggle run unless it says
otherwise.

---

## 0. For the new assistant: read this first

* The student is doing an M.Tech final-year project and wants to **publish a journal paper**.
* **Topic:** detecting small road and infrastructure damage (cracks, potholes) in Indian street-view images.
* **The model must be lightweight** (few parameters, real-time inference).
* **The student works on Kaggle** (GPU T4 x2, 12-hour sessions) and saves everything to **Hugging Face** (user
  `aiswarya9302`).
* All code is in the GitHub repo **`prakashroy1211/build-with-bob`**, branch **`claude/upbeat-hypatia-67vcos`**.
  This repo is **public**.
  * Each method has:
    * a notebook generator `kaggle/make_notebook_<name>.py`;
    * the generated notebook `kaggle/<NAME>_small_damage.ipynb`;
    * a module `scripts/<name>.py`;
    * tests `tests/test_<name>.py`;
    * a write-up `docs/<NAME>.md`.
* **The latest step is KITE** (section 6). Its notebook is made and tested on the CPU, but it has **not yet been run
  on Kaggle**. The next thing the student will probably send is the KITE output notebook.

### How the student wants answers

1. **Simple English.** Point-wise, step by step, short sentences.
2. **Be honest.** The student keeps asking for "0.9 on every metric". On these labels that is **not reachable by any
   detector** (section 7). Say so kindly, every time. Never claim a result that was not trained and measured.
3. **Every notebook must:**
   * save checkpoints and finished results to the student's private Hugging Face repos;
   * **resume by itself on "Run All"** after a session ends, the connection drops, or the student presses Stop
     (same or new session, same or new machine). Finished steps are read back, and a half-trained run continues
     from its last finished epoch;
   * **use both Kaggle T4 GPUs at the same time** (`GPUS = "auto"`);
   * stop itself cleanly before Kaggle's 12-hour limit.
4. Give sources as markdown links.
5. Use a paired bootstrap (95 % interval) for every "A is better than B" claim. Choose everything on the validation
   split, and use the test split only once.
6. Never change test labels using a model's output. The CLEAR label review (section 5, stage 11) is done by a
   person in `review.html`.
7. Destructive Hugging Face operations (deleting repos or files) are for the student to run.

---

## 1. The project

| item | value |
|---|---|
| Problem statement (from the student's project file) | "Object detection using urban street view images to detect waste hotspots and infrastructure damage from them (detection of relatively small road damage in Indian street-level imagery)" |
| Metrics the student cares about | precision, recall, mAP50, mAP50-95, and the same for **small** objects |
| "Small" in this project | a box covering **under 1 % of the image area** (about 315–337 small boxes in the test split) |
| Platform | Kaggle, GPU T4 x2, 12-hour sessions, Internet on, `HF_TOKEN` secret (write access) |
| Hugging Face user | `aiswarya9302` |
| Ultralytics version used | **8.4.223** (pinned in the notebooks) |
| Code repo | `github.com/prakashroy1211/build-with-bob`, branch `claude/upbeat-hypatia-67vcos` |

### What the student had done before this session (from the project file)

* **Base paper:** YOLOv11-ATL (PLOS ONE 2025): a tiny-object layer (P2), GAM attention and CrossConv on YOLO11s,
  tested on RDD2022 China.
* **The student's own experiments on RDD2022 India:**
  * YOLO11s;
  * YOLO11s + Tiny (P2) layer;
  * + GAM;
  * + C3k2CrossConv.
* **What happened:** GAM and CrossConv **lowered** small-object recall (32.09 % → 29.10 %).
* **Their failure analysis:** 63.6 % of the missed small objects were found but with low confidence.
* **Other papers noted:** RSDD (Sci Rep 2025), FAD (Nat. Commun. 2026), YOLO small-object reviews. A proposed design,
  "IRD-YOLO11", was never run.

---

## 2. The data: everything that happened

### 2.1 The first dataset was broken

* The student's dataset: `aiswarya9302/RDD_2022India_balanced_augmented`, built from `aiswarya9302/RDD_2022India`.
  It has 4 classes: D00, D10, D20, "D40_pothole".
* **Problem found (labels v2, `docs/LABEL_FIX_V2.md`):**
  * Its "D40_pothole" class held **no potholes**. It held 1,062 white-line blur (D44), 179 construction joints
    (D01), 57 crosswalk blur (D43), 45 transverse joints (D11) and 28 manholes (D50).
  * **All 3,187 official potholes were missing.**
* **Labels v2:**
  * every label rebuilt from the official RDD XML with the standard mapping (D00→0, D10→1, D20→2, D40→3);
  * a reviewed list of 172 box removals (mostly D20 boxes over plain road), applied to train and val only;
  * the student's private upload of this is `aiswarya9302/RDD_2022India_clean_v2` (byte-identical to what the
    notebook builds).
* **Phase A0 results are withdrawn:** they were trained on the wrong pothole class.
* Other label problems documented (`docs/DATASET_AUDIT.md`):
  * doubled annotations;
  * cross-class conflicts;
  * paint labelled as potholes;
  * very wide "road band" boxes.
* A picture sheet of the removed boxes was made for checking.

### 2.2 Audit and rectification of the official zip

* **Source:** `RDD2022_India_Official.zip` in `aiswarya9302/RDD_Official_Dataset`.
  * `India/train`: 7,706 annotated images, all 720×720.
  * `India/test/images`: 1,959 images with **no labels**. RDD never released them.
* **Tool:** `data_tools/rdd_official_fix.py`. **Notebook:** `kaggle/RDD_India_rectify.ipynb`.
* **Findings:**
  * 0 broken images, 0 XML errors, 0 exact duplicates;
  * 3 images stored rotated (EXIF), fixed;
  * 1 invalid class code `D0w0`, dropped;
  * 1 image annotated twice, merged;
  * 19 same-region two-class pairs (10 dropped by eye, 10 left for a person);
  * 173 earlier box decisions applied;
  * **98 near-duplicate frame pairs** (51 groups, 134 images), kept in one split (`SPLIT = "grouped"`).
* **Result:** a new grouped 70/15/15 split with 5,394 / 1,156 / 1,156 images and 187 logged changes.

### 2.3 The two-class balanced dataset (the one used since 8 Dec)

* **Notebook:** `kaggle/RDD_India_2class_balance.ipynb`. **Tool:** `data_tools/rdd_balance.py`.
* **Merge:** D00 + D10 + D20 became **crack**; D40 stayed **pothole**.
* **Balance (train only):** 405 augmented copies of pothole-only images (flip or zoom, plus colour, blur and JPEG
  changes). Val and test are untouched.
* **Uploaded by the student as `aiswarya9302/RDD2022_India_2class_balance`, file `RDD2022_India_2class.zip`.**

| split | images | boxes |
|---|---:|---:|
| train | 5,799 | 5,469 (2,431 crack, 3,038 pothole) |
| val | 1,156 | 997 |
| test | 1,156 | 997 |

* About 56–60 % of the images have no damage.
* The **1,959 unlabelled official test images** are the "pool" used for pseudo-labels from STRATA on. Near-duplicates
  of val and test frames are left out.

### 2.4 Datasets for pretraining (Phase 2, P6)

* **The other RDD2022 countries** are allowed in a paper. They come from the same published release; cite RDD2022 and
  RDD2020 (Arya et al.). Licence: CC BY-SA 4.0.
* The GitHub repo `sekilab/RoadDamageDetector` has no zips. Its README links to S3, and those links return "Access
  Denied".
* **Sources used:**
  * the Kaggle copy `aliabdelmenam/rdd-2022`;
  * the Hugging Face copy `ShixuanAn/RDD2020` (Japan + Czech).
* **Never India** (its test images must stay unseen) and **never China_Drone** (top-down images).
* **Result:** pretraining did **not** help (section 5, stage 3).

---

## 3. The project's main results (seed 0, test split, original labels)

Two-class data from 8 Dec on. AP50 = COCO AP at IoU 0.5. Small = under 1 % of the image area.

| method (notebook) | what it is | detectors per image | test AP50 | AP50 small | F1 |
|---|---|---:|---:|---:|---:|
| YOLO26n, 640 px (comparison) | the chosen base model | 1 | 0.424 | | |
| YOLO26n, 736 px (PF / PGZ) | native resolution | 1 | 0.455–0.456 | 0.345–0.346 | 0.487–0.488 |
| PGZ: YOLO26n zoom + mirror | guided zoom windows + flip at inference | 1 (4 passes) | 0.480 | 0.366 | 0.494 |
| PRISM: plain fusion of 2 detectors | YOLO26s + zoom-trained YOLO26n, flip | 2 | 0.493 | 0.367 | 0.512 |
| SPARC: 5-detector committee | image + mirror, plain mean fusion | 5 | 0.520 | 0.404 | 0.533 |
| STRATA: 7-detector committee | + 2 students trained with pseudo-labels | 7 | 0.527 | 0.400 | 0.543 |
| **CLEAR final** | STRATA committee, 4 members retrained on train + val | 7 | 0.549 | 0.445 | 0.561 |
| RF-DETR Small 640 px, one pass (HYDRA) | transformer detector | 1 | 0.502 | 0.361 | 0.529 |
| **HYDRA final** | 7 YOLO + RF-DETR, reliability alignment | 8 | 0.573 | 0.468 | 0.574 |
| RF-DETR 896 px, one pass (GRANITE) | refined at higher resolution | 1 | 0.492 | 0.345 | |
| **GRANITE final (best so far)** | + RF-DETR 896, size-routed weights, nesting suppression; st_v11 left out | 8 | **0.580** | **0.459** | 0.577 (tolerant 0.618) |
| **KITE** (next, not run yet) | one YOLO26n distilled from the committee | 1 | expected ~0.48–0.51 | | |

Significant gains (paired bootstrap):
* SPARC vs one pass: +6.4 AP50, +5.8 small AP50.
* CLEAR final vs STRATA: +2.2 AP50 [+0.8, +3.5]; small +4.6 [+1.4, +8.2].
* HYDRA final vs CLEAR final: +2.4 AP50 [+1.1, +3.7]; small +2.3 [−0.1, +4.3], **not shown**.
* GRANITE vs HYDRA: +0.7 AP50 [−0.4, +1.7], **not a real gain**.

---

## 4. Lessons learned (the most important part)

**What has worked:**
1. **Committees of different detectors:** about +11 AP50 over one detector. Difference matters more than size.
2. **The mirror-image view at test time:** +1 to +4 points.
3. **Native resolution (736 px instead of 640 px):** about +1 to +2.
4. **Pseudo-labels on the 1,959 unlabelled photos:** about +1 for a single student.
5. **Retraining the final members on train + validation:** +2.2 for CLEAR.
6. **A transformer member (RF-DETR):** +2.4 for HYDRA.

**What has NOT worked (do not suggest again without new evidence):**
1. **New layers:** LiNT blocks (DLRB, SDI), P2 / stride-4 head, GAM, CrossConv. LiNT was about 2–4 points
   **below** YOLO11n over 3 seeds.
2. **Perspective warping of the input** (PF-YOLO).
3. **Training on zoom crops:** −3.9 AP50, −8.2 small.
4. **Higher resolution beyond 736 px:** YOLO26n at 1024 px was worse; RF-DETR at 896 px was worse than at 640 px.
5. **Bigger backbones:** YOLO26s ≈ YOLO26n; YOLO11s was no help.
6. **Multi-country pretraining** (P6): −1.4 points.
7. **Learned re-scorers and fitted fusion weights:** validation has only about 900 true detections, so they
   over-fit.
8. **Adding more committee members after about 7:** the committee is saturated.
9. **Assigner changes** (NT-TAL): partly negative.

---

## 5. Timeline: everything done, in order

1. **30 Nov – LiNT-YOLO.**
   * The student shared their project package (problem statement, literature survey, base papers) and asked for a
     novel, efficient architecture.
   * Built **LiNT-YOLO** on YOLO11n:
     * **NT-TAL:** a noise-tolerant assigner with an edge-tolerant IoU;
     * **DLRepConv/DLRB:** line-shaped re-parameterised kernels;
     * **SDI:** stride-4 detail injection.
   * Size: 2.65 M parameters, 7.4 GFLOPs.
   * Also built a dataset audit and cleaning toolkit (`data_tools/rdd_audit.py`), a paper skeleton
     (`paper/manuscript_draft.md`) and the Phase A0 Kaggle notebook (`kaggle/LiNT_YOLO_kaggle.ipynb`).
2. **2–3 Dec – Phase A0 analysis.**
   * Error analysis of 4 trained checkpoints.
   * Free gain from NMS IoU 0.5.
   * Added an RF-DETR baseline path, distillation, NC-TAL and the Phase-2 notebook (`kaggle/LiNT_YOLO_phase2.ipynb`,
     phases P1–P9 + PC "combine winners").
   * Label review: 12 unsure cases, 113 group boxes, a picture sheet of the removed boxes.
   * Then the **wrong pothole class** was found and labels v2 built (section 2.1).
   * Phase A0 withdrawn.
3. **5–6 Dec – Phase 2 results.**
   * **P1:** YOLO11n 0.347 ± 0.008 test mAP50 vs LiNT 0.310 ± 0.014 (fair re-evaluation about 0.327), 3 seeds, 4
     classes. **LiNT does not beat YOLO11n.**
   * **P6:** pretraining on other RDD countries then fine-tuning gave 0.333 (no gain).
   * Fixed the notebook's stuck points and added auto-resume across the 12-hour limit (checkpoints backed up every
     20 minutes to `aiswarya9302/lint-yolo-checkpoints` / `lint-yolo-session-backups`).
   * Checked the student's Phase-2 config (correct).
   * The later phases (P6b, B, P9, P4, P5, P3, P7, PC) were planned, but their results were never brought back: the
     project moved to the official dataset.
4. **8 Dec – official dataset.**
   * Audit and rectification notebook (section 2.2).
   * Two-class merge and pothole augmentation notebook (section 2.3).
5. **8–13 Dec – model comparison.**
   * Surveyed which YOLO models road-damage papers use.
   * Built `kaggle/YOLO_lightweight_comparison.ipynb`: 7 small models trained one after another, each evaluated
     (mAP, small AP, parameters, GFLOPs, latency), resumable from Hugging Face (repo `rdd-india-yolo-comparison`).
   * The student's first upload had an error after 14 s (no GPU selected). They re-ran it and sent a Colab PDF.

| model | params (M) | GFLOPs | test mAP50 | test mAP50-95 | AP small (<1 %) |
|---|---:|---:|---:|---:|---:|
| YOLO11n | 2.60 | 6.4 | 0.416 | 0.168 | 0.087 |
| YOLOv9t | 2.08 | 8.1 | 0.416 | 0.169 | 0.090 |
| **YOLO26n (chosen)** | 2.39 | **5.4** | 0.424 | 0.174 | 0.103 |
| YOLOv10n | 2.28 | 6.7 | 0.419 | 0.166 | 0.092 |
| YOLOv5nu | 2.63 | 7.6 | 0.409 | 0.160 | 0.098 |
| YOLOv8n | 3.13 | 8.6 | 0.426 | 0.168 | 0.096 |
| YOLO12n | 2.57 | 7.4 | 0.405 | 0.170 | 0.081 |

   * All 7 models were within 1.5 points on validation. YOLO26n was chosen as the cheapest; test numbers were not
     used to choose.
   * **Literature check:** no published paper meets all three conditions (Indian roads, street-level, small damage).
     A search prompt for Consensus was given to the student.
6. **13–15 Dec – PF-YOLO** (perspective-foveated sampling).
   * Notebook `PF_YOLO_small_damage.ipynb`, repo `rdd-india-pf-yolo`.
   * Results:
     * the warp did **not** help (small AP50 −4.5 with the x-warp);
     * the P2 head did not help;
     * **native 736 px helped** (0.447 / 0.339 vs 0.436 / 0.320).
7. **15 Dec – PGZ-YOLO** (perspective-guided zoom).
   * Notebook `PGZ_YOLO_small_damage.ipynb`, repo `rdd-india-pgz-yolo`.
   * Zoom-crop training **hurt**. Zoom + flip inference **helped**: 0.480 / 0.366, 4 passes.
8. **16 Dec – PRISM-YOLO** (re-scoring multi-view detections).
   * Notebook `PRISM_YOLO_small_damage.ipynb`, repo `rdd-india-prism-yolo`.
   * Two different detectors with plain fusion gave 0.493 / 0.367.
   * The learned re-scorer over-fitted (−0.8). YOLO26s alone was no better than YOLO26n.
9. **16 Dec – SPARC-YOLO** (scale-specialist committee).
   * Notebook `SPARC_YOLO_small_damage.ipynb`, repo `rdd-india-sparc-yolo`.
   * Members: YOLO26n 736, YOLO26s 736, zoom-trained YOLO26n, YOLO26n 1024, YOLO11n.
   * Plain mean, image + mirror: **0.520 / 0.404** (+6.4 / +5.8, significant).
   * The fitted perspective routing lost on test. The committee is saturated.
10. **17 Dec – STRATA-YOLO** (committee self-training).
    * Notebook `STRATA_YOLO_small_damage.ipynb`, repo `rdd-india-strata-yolo`.
    * The SPARC committee pseudo-labelled the 1,959 unlabelled photos, with per-class and per-size thresholds chosen
      on validation. Pseudo-labels are at `strata_s0/pseudo/strata.json`.
    * Students `st_n` (YOLO26n) and `st_v11` (YOLO11n) joined the committee: **0.527 / 0.400**. Not significantly
      better than SPARC.
11. **17–18 Dec – CLEAR-YOLO** (why everything stops near 0.52).
    * Notebook `CLEAR_YOLO_small_damage.ipynb`, repo `rdd-india-clear-yolo`. Diagnosis:
      * the detectors **find** 92 % of the labelled damage (85 % of small damage) at IoU ≥ 0.5 among their top 100
        boxes;
      * **49 % of confident false positives are granularity errors** (one box over a crack network labelled as
        several boxes, or the other way round);
      * **near-identical frames of the same spot, labelled separately, agree at only F1 0.543**;
      * an oracle (perfect ranking) gives 0.916 / 0.844: the ceiling of these labels.
    * It also made a **label review package** (`review.html`, box rules written down, the model's source hidden).
      The student has **not** filled in `review/decisions_val.csv` / `decisions_test.csv` yet, so the
      "corrected labels" tables (Table 2) are empty.
    * It retrained 4 members on train + validation: **CLEAR final 0.549 / 0.445**.
    * The student's connection dropped during the run. Two output notebooks were checked: **the resume worked
      correctly and the results are valid.**
12. **18 Dec – HYDRA** (CNN + transformer committee).
    * Notebook `HYDRA_small_damage.ipynb`, repo `rdd-india-hydra-yolo`, code `scripts/hydra_detr.py`.
    * RF-DETR Small 640 px joins the 7 YOLOs. Each member's scores go through Platt scaling before fusion.
    * Then edited (on the student's request) to train RF-DETR **on both T4s at once** (`scripts/hydra_rf_worker.py`).
    * Result: **HYDRA final 0.573 / 0.468**.
    * RF-DETR helped less on small damage (about 7 tokens per small box at 640 px), and its learning rate never
      decayed.
13. **19 Dec – GRANITE** (granularity-aware, resolution-graded committee).
    * Notebook `GRANITE_small_damage.ipynb`, repo `rdd-india-granite`, code `scripts/granite.py`.
    * A second RF-DETR refined at 896 px with a cosine learning rate, size-routed member weights, and a learned
      nesting-aware suppression.
    * Result: **0.580 / 0.459**, 8 detectors; +0.7 over HYDRA, **not significant**.
    * Note: the student ran it with **`GPUS = 1`** (only one GPU).
14. **19–20 Dec – KITE** (current step, section 6). Diagnosis given to the student (point-wise):
    1. the committee is saturated;
    2. resolution is not the limit;
    3. model size is not the limit;
    4. run-to-run noise is as large as the gains;
    5. the labels cap the scores (self-agreement F1 0.54 vs GRANITE 0.577);
    6. there are few small test boxes, so a gain must be 3–4 points to be shown real;
    7. `GPUS = 1` was set.

    The solution: **distil the committee into one lightweight YOLO26n** (KITE).

---

## 6. Current step: KITE (not yet run on Kaggle)

**KITE = committee Knowledge Into a Tiny dEtector.**
* **Files:**
  * `docs/KITE.md`;
  * notebook `kaggle/KITE_small_damage.ipynb` (made by `kaggle/make_notebook_kite.py`);
  * code `scripts/kite_yolo.py` and `scripts/kite_worker.py`;
  * tests `tests/test_kite_yolo.py`.
* Commit `b83bea3` on the branch.
* **The deployed model:** a plain **YOLO26n** (2.4 M parameters, one pass per image). Nothing is added at inference.
* **During training only:** 4 frozen teachers run on every batch. They are the committee's YOLO members `base_736`
  and `st_n` (YOLO26n) and `v11_736` and `st_v11` (YOLO11n), all on the same anchor grid (strides 8/16/32). The
  student learns from their **average**:
  1. **dense score distillation:** Bernoulli KL to the teachers' mean probability at every anchor and class
     (weight 1.0);
  2. **box distillation:** GIoU to the confidence-weighted mean box where the committee is confident (> 0.3)
     (weight 2.5);
  3. **feature distillation:** a 1×1 projector per teacher; Ultralytics' own loss averaged over the teachers
     (weight 6.0);
  4. **small-damage emphasis:** anchors whose committee box is under 1 % of the image get twice the weight.
* It also trains on the 1,959 pseudo-labelled photos.
* **It plugs into Ultralytics' own distillation** (`distill_model`, `dis`) by replacing its `DistillationModel`
  class. So `best.pt` stays a plain YOLO26n, and resumed runs rebuild the committee.
* **Runs (private HF repo `rdd-india-kite`):**

| run | what it is |
|---|---|
| `kite_s0` | the method |
| `kite_tv_s0` | the final model, train + validation |
| `kite_1t_s0` | one teacher (st_n) |
| `kite_nosmall_s0` | no small-damage emphasis |
| `kd_ultra_s0` | Ultralytics' distillation from YOLO26s |

* Each run takes about 2.5–3.5 h on T4 x2. `kite` + `kite_tv` fit in one session (about 6 h); the ablations need a
  second session.
* **It reads** the STRATA, CLEAR, HYDRA and GRANITE repos (read only).
* **Two GPUs:** each run trains on both GPUs with `torchrun` (each GPU takes half of every batch of 32). It stops
  itself before the session limit, pushes the checkpoint, and resumes on Run All.
* **Tables:**
  * Table 1: original labels;
  * Table 2: corrected labels (needs the review CSVs);
  * Table 3: paired bootstrap for each question;
  * Table 4: size and speed.
* **Checked on the CPU only** (fake Hugging Face, tiny images, 2 processes in place of 2 GPUs):
  * 20 KITE tests pass; the full suite is 189 passed;
  * stop at epoch 18 → resume on a new machine with 1 GPU from epoch 19 → "ALL DONE" → a rerun recomputes nothing.
* **Accuracy is unknown until the Kaggle run.** Honest expectation: +1 to +4 AP50 over YOLO26n (about 0.48–0.51),
  still below the 8-detector committee (0.58).

**How to run it:**
1. In Kaggle, choose GPU T4 x2, turn Internet on and switch on the `HF_TOKEN` secret.
2. Leave **`GPUS = "auto"`**.
3. Click Save & Run All.
4. If the session stops, click Run All again.

**When the student sends the KITE output, check:**
1. that both GPUs were used;
2. the minutes per epoch;
3. that every run finished;
4. Table 1 (KITE vs YOLO26n vs the student without distillation);
5. Table 3 (which gains are real);
6. Table 4 (cost).

Then advise on more seeds (1, 2) for the paper.

---

## 7. Why 0.9 on every metric is not reachable (say this kindly)

1. **Two labellings of the same spot agree at only F1 0.54** (near-identical frames). The best model already reaches
   F1 0.577. A model cannot agree with one labeller much more than a second careful labeller would.
2. **A perfect ranking of the committee's own boxes** (an oracle that knows the test labels) gives 0.916 AP50 / 0.844
   small. That is the ceiling of the test set, not a target.
3. **Half of the confident "false positives" are correct damage boxed at another granularity.**
4. **Only about 315 small test boxes:** a small-AP50 difference must be 3–4 points to be shown real.
5. What can still move the numbers:
   * **corrected labels** (the CLEAR review, reported as a second benchmark next to the original one);
   * **more seeds** for firmer claims;
   * **distillation** (KITE) for a lightweight model.

---

## 8. Publication advice given

* **Yes, it can be published** as an applied paper on a lightweight model with honest numbers. Suggested framing:
  1. **Data contribution:** the public dataset's "pothole" class held no potholes; the official-zip audit and
     rectification; the two-class balanced split with near-duplicates grouped.
  2. **A measured label ceiling:** frame-pair self-agreement F1 0.54, the granularity error analysis, the oracle,
     a granularity-tolerant F1.
  3. **The method:** a committee (GRANITE / HYDRA) as the accuracy reference, and **KITE** as one lightweight
     detector that keeps part of the committee's accuracy at YOLO26n cost.
  4. **Negative results reported honestly:** LiNT layers, P2, GAM, CrossConv, warping, zoom-crop training, higher
     resolution, bigger backbones, pretraining.
* **Needed before submission:**
  * at least 3 seeds (`SEED = 0, 1, 2`) for the main runs;
  * paired bootstrap intervals;
  * ideally the corrected-label benchmark (the student must fill in the review CSVs);
  * speed (GFLOPs and measured ms) next to accuracy.
* Check every "novel" claim against the related work listed in each `docs/*.md` before writing it.

---

## 9. Code and storage map

**Repo `prakashroy1211/build-with-bob`, branch `claude/upbeat-hypatia-67vcos`:**

| commit | what it added |
|---|---|
| `74d231f` | LiNT-YOLO, label audit, paper materials |
| `9d273b3` | Phase A0 analysis, NC-TAL, distillation and RF-DETR paths, Phase-2 notebook |
| `197aa5f`, `6255058` | labels v2 |
| `39cd44a` … `014253c` | Phase 2 fixes, P6 pretraining, resume after the 12-hour limit |
| `8809eb1` | official India audit and rectify notebook |
| `1b52bd8` | two-class balance notebook |
| `7184ac6` | the lightweight YOLO comparison notebook |
| `b354b44`, `8cadc52` | PF-YOLO |
| `b5b60e5` | PGZ-YOLO |
| `fafff00` | PRISM-YOLO |
| `7259c44` | SPARC-YOLO |
| `346f34e` | STRATA-YOLO |
| `0d6b8bf` | CLEAR-YOLO |
| `3db37b4`, `6e03b62` | HYDRA (+ two-GPU RF-DETR) |
| `c92f60c` | GRANITE |
| `b83bea3` | KITE |

**Important folders:**
* `lint_yolo/`: the LiNT modules.
* `data_tools/`: label rebuild, audits, rectify and balance tools, decision CSVs.
* `scripts/`: one module per method. Shared tools:
  * `yolo_compare.py`: Hugging Face sync, resume, training, efficiency;
  * `pf_yolo.py`: bootstrap, label reading;
  * `pgz_yolo.py`: cached predictions, mirror and zoom inference, fusion;
  * `clear_yolo.py`: evaluation, F1 threshold, review package.
* `kaggle/`: the notebooks and their generators. To change a notebook, edit `make_notebook_<name>.py` and
  regenerate. The tool scripts are embedded in the notebook when it is generated.
* `docs/`: one write-up per method, with results, method, how to run, checks done and related work.
* `tests/`: about 189 unit and integration tests (`python -m pytest -q tests`).

**Hugging Face (user `aiswarya9302`):**
* **Datasets:**
  * `RDD_2022India` and `RDD_2022India_balanced_augmented` (old, wrong pothole class);
  * `RDD_2022India_clean_v2` (labels v2);
  * `RDD_Official_Dataset` (official zip);
  * **`RDD2022_India_2class_balance`** (current data).
* **Private model repos, one per notebook:**
  * `lint-yolo-checkpoints`, `lint-yolo-session-backups` (Phase 2);
  * `rdd-india-yolo-comparison`;
  * `rdd-india-pf-yolo`, `rdd-india-pgz-yolo`, `rdd-india-prism-yolo`, `rdd-india-sparc-yolo`,
    `rdd-india-strata-yolo`, `rdd-india-clear-yolo`, `rdd-india-hydra-yolo`, `rdd-india-granite`;
  * **`rdd-india-kite`** (next).
* Each later notebook **reads** the earlier repos (never changes them) and reuses their trained members and cached
  predictions. So the order matters: STRATA and CLEAR must have finished before HYDRA, GRANITE and KITE.
* **Member names used across repos:**
  * `base_736` (YOLO26n 736 px), `s_736` (YOLO26s), `v11_736` (YOLO11n), the zoom-trained YOLO26n, the 1024 px
    YOLO26n, `st_n` and `st_v11` (students);
  * the `_tv` versions are retrained on train + validation;
  * RF-DETR 640 (HYDRA) and `rfhr` (RF-DETR 896, GRANITE).

**Notebook conventions (keep them in any new notebook):**
* A CONFIG cell at the top: repos `"auto"`, `SEED`, `GPUS = "auto"`, `SESSION_HOURS = 11.5`, `SYNC_MINUTES = 15`,
  `BOOTSTRAP = 1000`.
* A setup cell: pins Ultralytics 8.4.223, checks for a write `HF_TOKEN`, creates the private repo, starts the session
  clock.
* Every step: if its result is on Hugging Face (with a matching settings key), read it back; otherwise compute it,
  save it and push it.
* Training: checkpoint pushed every `SYNC_MINUTES` and just before the session limit; resume from `last.pt`; a run
  stops itself when the next epoch would cross the deadline.
* The end prints "ALL DONE", or "NOT FINISHED YET: run the notebook again".

---

## 10. All requests the student made in this session (short)

1. Publish a journal paper on small infrastructure damage in Indian street-view images. Fix the dataset (label
   mismatch, poor localisation). Lightweight, real-time, novel architecture.
2. Where are the files saved? (In the GitHub repo branch.)
3. Phase-1 notebook results: increase precision; will RF-DETR help?
4. "What precision did you get?" / "I need ~0.9" / "How to raise precision and recall with this dataset?"
5. Pre-fill the label fixes and add a combine phase; fix the labels; explain simply; make a picture sheet of the
   removed boxes.
6. Phase-2 results are bad: what to do; is there a better dataset?
7. What to do next, step by step; are the other RDD countries usable in a paper?
8. The notebook got stuck: give a corrected notebook. Phase-2 results: how to improve? Why `balanced_augmented`
   and not `clean_v2`; check the config.
9. The Kaggle session ended before training finished: how to resume.
10. Audit the official India zip (defects, duplicates, labels) and give a rectification notebook.
11. Merge the 3 crack classes into one, then augment pothole images to balance the classes.
12. Survey which YOLO models papers use; a resumable comparison notebook (HF checkpoints, Run All resume, models
    trained one after another, small-object metrics).
13. The comparison output: pick the best model; find a paper on Indian street-view small damage (Consensus);
    otherwise a novel architecture with ~0.9. Why run it again? (The upload had only an error.) Colab PDF of the
    real run. A Consensus search prompt.
14. PF, PGZ, PRISM, SPARC, STRATA outputs, each time: "create a new novel architecture, use the lessons, raise
    overall and small metrics to 0.9".
15. STRATA: why are the results not increasing? Find the reasons and the solution.
16. CLEAR: two output notebooks because the connection dropped; check that training was done properly.
17. "I don't have the decisions CSVs": what experiment next for better results?
18. HYDRA: use both Kaggle GPUs in parallel ("only edit that").
19. HYDRA output: why not increasing; a new method.
20. GRANITE output: list the reasons point-wise; the solution; **choose a lightweight model**; a novel lightweight
    architecture; can I publish; HF checkpoints, Run All resume, both GPUs. **(→ KITE)**
21. This file.

---

## 11. Open items / next steps

1. **Run KITE on Kaggle** (T4 x2, `GPUS = "auto"`) and send the output notebook.
2. **Fill in the CLEAR label review** (`review.html` → `review/decisions_val.csv` and `review/decisions_test.csv`),
   upload them to the CLEAR repo's `review` folder, and run again. This gives the corrected-label benchmark in every
   later notebook.
3. **Seeds 1 and 2** for the final runs (at least KITE and the baseline) before writing the paper.
4. Write the paper with honest numbers and the framing in section 8.

---

## 12. Sources

* [Arya et al., RDD2022 dataset](https://arxiv.org/abs/2209.08538) (Geoscience Data Journal 2024);
  [RDD2020, Data in Brief 2021](https://doi.org/10.1016/j.dib.2021.107133).
* [Ultralytics YOLO26 docs](https://docs.ultralytics.com/models/yolo26/).
* [RF-DETR (Roboflow)](https://github.com/roboflow/rf-detr).
* [Hinton et al. 2015, Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531).
* [Allen-Zhu & Li, ensemble distillation](https://arxiv.org/abs/2012.09816).
* [Zheng et al., Localization Distillation](https://arxiv.org/abs/2102.12252).
* [Li et al. 2020, Generalized Focal Loss](https://arxiv.org/abs/2006.04388).
* [Xie et al. 2020, Noisy Student](https://arxiv.org/abs/1911.04252).
* [Touvron et al. 2019, FixRes](https://arxiv.org/abs/1906.06423) (used in GRANITE's high-resolution refinement).
* More related work, method by method: the "Related work" section of each `docs/*.md` in the repo.

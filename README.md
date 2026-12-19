# build-with-bob: small road-damage detection on Indian street-view images

Code, data audit and paper materials for a journal paper on real-time detection of **small road damage**
(D00 longitudinal, D10 transverse, D20 alligator cracks, D40 potholes) in **RDD2022-India**.

The proposed detector, **LiNT-YOLO** (Line-aware, Noise-Tolerant), builds on YOLO11n:

| part | what it does | inference cost |
|---|---|---|
| **NT-TAL** (training) | replaces IoU in task-aligned assignment by an anisotropic *edge-tolerant IoU*, so noisy or thin crack boxes stop capping the confidence target (the "found but not confident" failure seen in the project's error analysis) | none |
| **DLRepConv / DLRB** | depth-wise conv trained with square, 3 × 3, horizontal, vertical, diagonal and anti-diagonal line branches, folded into **one** k × k kernel after training; added as zero-initialised residual blocks | +0.75 GFLOPs |
| **SDI** | stride-4 detail injected into the P3 head by pixel-unshuffle (no P2 head) | +0.2 GFLOPs |

Measured (fused, 640 px): **2.65 M parameters, 7.4 GFLOPs** vs YOLO11n 2.60 M / 6.4 GFLOPs
(project's P2 variant: 10.3 GFLOPs). Every new block starts as the identity, so all COCO-pretrained YOLO11n
weights are reused (verified: output identical to YOLO11n at initialisation).

## Labels v2 (important)

The Hugging Face dataset's class 3 "D40_pothole" holds **no potholes**: it is the official D44 white-line blur,
D01/D11 construction joints, D43 crosswalk blur and D50 manholes, and all 3,187 official potholes are missing
(checked box by box against the official RDD annotations). Labels v2 rebuilds every label from the official
annotations (standard 4-class mapping), keeps the dataset's images, split and augmented copies, and applies a
reviewed list of decisions to train/val (mostly D20 boxes over plain road). Both Kaggle notebooks use it.
Details, counts and what is still to verify: `docs/LABEL_FIX_V2.md`.

**The Phase A0 results (`docs/RESULTS_PHASE_A0.md`) were trained and scored on the wrong pothole class and are
withdrawn.** Everything is re-run on labels v2 with `kaggle/LiNT_YOLO_phase2.ipynb` (P1 first: YOLO11n + TAL and
LiNT + TAL, seeds 0-2; then distillation, assigners, 800 px, pretraining, the label-review ablation, RF-DETR, and
`PC`, which combines the changes that helped on validation into the final model and trains YOLO11n with the same
recipe).

## Read first

* `docs/LABEL_FIX_V2.md`: the class-mapping error, labels v2 and the reviewed decisions.
* `docs/RESULTS_PHASE2_P1.md`: Phase-2 results: P1 (YOLO11n vs LiNT, 3 seeds), P6 (multi-country pretraining), problems in those comparisons, and what to run next.
* `docs/DATASET_AUDIT.md`: label problems found in RDD2022-India (doubled annotations, cross-class conflicts,
  painted markings labelled as potholes, road-band boxes) and measured annotation noise.
* `docs/OFFICIAL_INDIA_AUDIT.md`: audit of the official `RDD2022_India_Official.zip` (integrity, near-duplicate
  frames, label conflicts), the Kaggle notebook `kaggle/RDD_India_rectify.ipynb` that rectifies it, and
  `kaggle/RDD_India_2class_balance.ipynb` (crack/pothole classes, pothole images oversampled in train only).
  `kaggle/YOLO_lightweight_comparison.ipynb` trains small YOLO models (YOLO11n, YOLOv8n, YOLO26n, YOLOv10n,
  YOLOv9t, YOLO12n, YOLOv5nu) one after another on that data, evaluates each (mAP, AP for small objects,
  parameters, GFLOPs, latency) and resumes across Kaggle sessions from checkpoints kept on Hugging Face.
* `docs/PF_YOLO.md`: PF-YOLO (perspective-foveated sampling): the literature check, the perspective evidence in the
  data, the method, and the ablation plan. `kaggle/PF_YOLO_small_damage.ipynb` runs it on the model chosen by the
  comparison notebook, resumable via Hugging Face (`scripts/pf_yolo.py`). Result: the warp did not help; native
  resolution (736 px) did.
* `docs/PGZ_YOLO.md`: PGZ-YOLO (perspective-guided zoom): the PF-YOLO results, and the method built on them. It
  glances at the whole image, zooms into the windows chosen by the road prior and the uncertain small detections,
  fuses with coverage-aware box fusion, and trains with zoom crops. `kaggle/PGZ_YOLO_small_damage.ipynb` runs it,
  resumable via Hugging Face (`scripts/pgz_yolo.py`). Result: zoom-crop training hurt; zoom and flip inference
  helped (0.480 test AP50, 0.366 on small damage).
* `docs/PRISM_YOLO.md`: PRISM-YOLO (perspective-aware re-scoring of integrated multi-view detections): several plain
  detectors (YOLO26n reused, YOLO26s new), each on the whole image, its mirror and guided zoom windows; clusters with
  coverage; a re-scorer fitted out-of-fold on validation with agreement, perspective and context features.
  `kaggle/PRISM_YOLO_small_damage.ipynb` runs it, resumable via Hugging Face (`scripts/prism_yolo.py`). Result: two
  members with plain fusion gave the best so far (0.493 test AP50, 0.367 on small damage); the learnt re-scorer
  over-fitted (−0.8 points) and YOLO26s alone was no better than YOLO26n.
* `docs/SPARC_YOLO.md`: SPARC-YOLO (scale-specialist, perspective-routed committee): the PRISM
  members plus two new specialists (YOLO26n at 1024 px, YOLO11n), and a fusion whose member weights depend on each
  box's size relative to the damage the training labels show at that image row; 18 parameters, fitted out-of-fold
  on validation. `kaggle/SPARC_YOLO_small_damage.ipynb` runs it, resumable via Hugging Face
  (`scripts/sparc_yolo.py`). Result: five detectors (image + mirror) with the plain mean gave the best so far
  (0.520 test AP50, 0.404 on small damage; +6.4 / +5.8 points over one pass, significant); the fitted routing did
  not beat the plain mean, and the committee is saturated.
* `docs/STRATA_YOLO.md`: STRATA-YOLO (committee self-training with perspective-stratified
  pseudo-labels): the SPARC committee labels the 1,959 unlabelled official RDD2022 India test images (near-duplicates
  of validation and test frames left out), with one confidence threshold per class and perspective-normalised size
  stratum, each chosen on validation; YOLO26n and YOLO11n students are trained on train + these images and join the
  committee, whose fusion groups small boxes at a lower IoU. `kaggle/STRATA_YOLO_small_damage.ipynb` runs it,
  resumable via Hugging Face (`scripts/strata_yolo.py`). Result: 0.527 test AP50, 0.400 on small damage; not
  significantly better than SPARC.
* `docs/CLEAR_YOLO.md`: CLEAR-YOLO (consistency-aware labels, evaluation and retraining): why five
  methods in a row ended near 0.52 AP50. Half of the confident false positives are the same damage boxed at another
  granularity; nearly identical frames of the same spot have boxes that agree only 54 % of the time; a perfect
  ranking would reach 0.916 / 0.844, the ceiling of these labels. The notebook `kaggle/CLEAR_YOLO_small_damage.ipynb`
  (`scripts/clear_yolo.py`) measures this, builds a review page for the validation and test labels (written box
  rules, the detector's source hidden), re-scores every earlier method on the original and the corrected labels, and
  trains the final STRATA committee on train + validation, resumable via Hugging Face. Result (original labels):
  0.549 test AP50, 0.445 on small damage, F1 0.561; significantly better than STRATA (+2.2 AP50 [+0.8, +3.5], +4.6
  small AP50 [+1.4, +8.2]). The corrected-label results need the review answers (`review/decisions_<split>.csv`).
* `docs/HYDRA.md`: HYDRA (hybrid detector committee with reliability alignment): a transformer
  detector (RF-DETR, no NMS, one prediction per labelled box) joins the seven YOLO members; each member's scores are
  mapped to "probability the box is correct" (Platt scaling per class, fitted on validation) before fusion; the
  committee is chosen on validation, then RF-DETR is retrained on train + validation.
  `kaggle/HYDRA_small_damage.ipynb` (`scripts/hydra_detr.py`) runs it; RF-DETR trains on both Kaggle T4 GPUs at once
  (`scripts/hydra_rf_worker.py`), its checkpoint goes to Hugging Face and Run All continues from the last finished
  epoch. Result (original labels): 0.573 test AP50, 0.468 on small damage, F1 0.574; significantly better than CLEAR
  final (+2.4 AP50 [+1.1, +3.7]; small +2.3 [−0.1, +4.3], not shown).
* `docs/GRANITE.md`: GRANITE (granularity-aware, resolution-graded transformer + CNN committee). Why
  HYDRA's gains were small (label self-agreement F1 0.54; about 7 transformer tokens per small box at 640 px; a
  learning rate that never decayed; boxes drawn at another granularity) and what answers each: a second RF-DETR
  refined from HYDRA's at 896 px with a cosine schedule, size-routed member weights, and a learned nesting-aware
  suppression (pilot: +0.2 to +0.8 AP50 on single detectors). `kaggle/GRANITE_small_damage.ipynb`
  (`scripts/granite.py`) runs it on both Kaggle T4 GPUs, falls back by itself when GPU memory runs out, and resumes
  from Hugging Face. Result (original labels): 0.580 test AP50, 0.459 on small damage (8 detectors); vs HYDRA final
  +0.7 AP50 [−0.4, +1.7], not a real gain: the committee is saturated.
* `docs/KITE.md`: **next step.** KITE (committee Knowledge Into a Tiny dEtector): one plain YOLO26n (2.4 M
  parameters, one pass) learns from four frozen committee members during training only (dense score, box and feature
  distillation from the committee's average, small-damage emphasis, pseudo-labelled pool). Ablations: one teacher, no
  small emphasis, Ultralytics' own distillation. `kaggle/KITE_small_damage.ipynb` (`scripts/kite_yolo.py`,
  `scripts/kite_worker.py`) trains on both Kaggle T4 GPUs with `torchrun`, stops itself before the session limit and
  resumes from Hugging Face. Honest expectation: +1 to +4 AP50 over YOLO26n at the same cost.
* `docs/METHOD.md`: method, equations, and the evidence each component answers.
* `docs/EXPERIMENT_PLAN.md`: protocol, phases, GPU budget and decision rules.
* `paper/manuscript_draft.md`: manuscript skeleton with tables to fill.

## Run on Kaggle (GPU)

Open `kaggle/LiNT_YOLO_kaggle.ipynb` (regenerate with `python kaggle/make_notebook.py`), set `PHASE`, and run
all. It clones this branch, downloads the dataset from Hugging Face (add an `HF_TOKEN` Kaggle secret to avoid
rate limits), replaces the labels with labels v2, audits them, trains the experiment matrix with fixed seeds, and
writes `runs_v2/results.jsonl`, `tables.md`, bootstrap comparisons and a T4 benchmark. The Phase-2 notebook
(`kaggle/LiNT_YOLO_phase2.ipynb`, `python kaggle/make_notebook_phase2.py`) is the one to run next.

## Run locally

```bash
pip install -r requirements.txt
python -m pytest -q tests                                     # 28 fast checks (CPU, no data needed)

# labels v2: official annotations + reviewed decisions (images and split from DATA/augmented)
python data_tools/rebuild_from_official.py apply --root DATA/augmented \
    --labels-zip data_tools/fixed_labels/india_labels_v2_official.zip \
    --decisions data_tools/audit_results/label_decisions_v2.csv --out DATA/rdd_v2
# dataset audit, review sheets, review template, automatic fixes
python data_tools/rdd_audit.py audit    --root DATA/rdd_v2 --out audit
python data_tools/rdd_audit.py review   --root DATA/rdd_v2 --audit audit
python data_tools/rdd_audit.py template --audit audit
python data_tools/rdd_audit.py clean    --root DATA/rdd_v2 --out DATA/clean

# one experiment cell: architecture x assigner x seed (trains, validates, stratified test evaluation)
python scripts/run_experiment.py --data DATA/clean/data.yaml --arch lint --assign ntta --seed 0 --device 0
python scripts/aggregate.py runs_lint/results.jsonl --out runs_lint/tables.md
python -m lint_yolo.evaluate compare --a runs_lint/yolo11__tal__s0__640/lint_eval_test.json \
                                     --b runs_lint/lint__ntta__s0__640/lint_eval_test.json
python scripts/benchmark.py --weights runs_lint/*/weights/best.pt --device 0 --half --onnx
```

Architectures (`--arch`): `yolo11`, `dlrb`, `dlrb_plain`, `dlrb_acnet`, `sdi`, `lint`, `lint_plus`.
Assigners (`--assign`): `tal` (Ultralytics default), `iou`, `nwd`, `inner`, `ntta_iso`, `ntta`, `nctal`,
`ntta_sel`, `ntta_nc`. Distillation and class weighting use Ultralytics' own arguments:
`--distill-model teacher.pt --dis 6.0`, `--cls-pw 0.5`.

More tools:

```bash
# error analysis of trained checkpoints: false-positive types, NMS / threshold / TTA / ensemble sweeps
python scripts/analyze_errors.py predict --weights best.pt --data DATA/clean/data.yaml --split val  --out preds/m_val.json
python scripts/analyze_errors.py predict --weights best.pt --data DATA/clean/data.yaml --split test --out preds/m_test.json
python scripts/analyze_errors.py analyse --data DATA/clean/data.yaml --preds preds --out analysis.json
# multi-country pretraining data (official RDD2022 VOC release, India excluded)
python data_tools/rdd2022_to_yolo.py --root RDD2022 --out rdd2022_noindia
# choose the final model's components from validation scores only (used by the notebook's PC phase)
python scripts/select_components.py --results runs_lint/results.jsonl --project runs_lint --teacher teacher.pt
# RF-DETR baseline on the same split and evaluator (pip install "rfdetr[train,loggers]")
python scripts/rfdetr_baseline.py train --data DATA/clean/data.yaml --variant small --resolution 704 --out runs_rfdetr/s
```

## Layout

```
lint_yolo/      modules.py (DLRepConv, DLRB, SDI), assign.py (NT-TAL + baselines), model.py (presets,
                pretrained-safe upgrade), train.py (Ultralytics trainer), evaluate.py (stratified AP, bootstrap)
data_tools/     rebuild_from_official.py (labels v2), fixed_labels/ (official 4-class labels, zip),
                rdd_audit.py (audit / review / template / clean); audit_results/ (decisions, audit outputs)
                rdd_official_fix.py (official India zip: audit / fix / sheets / modelcheck),
                rdd_balance.py (merge classes, augment one class in train)
scripts/        run_experiment.py, aggregate.py, select_components.py, analyze_errors.py, rfdetr_baseline.py,
                benchmark.py, simulate_label_noise.py, make_figures.py, yolo_compare.py (model comparison)
kaggle/         Phase-A0 notebook, Phase-2 notebook (P1-P8, PC), RDD_India_rectify (dataset fixes),
                RDD_India_2class_balance (crack/pothole, train balanced),
                YOLO_lightweight_comparison (small YOLO models, resumable, small-object metrics)
docs/, paper/   audit report, method, experiment plan, manuscript draft
figures/        architecture, re-parameterisation, label-noise ceiling
tests/          unit and integration tests
```

## Status

* **Done and verified (CPU):** modules and exact re-parameterisation, pretrained-safe integration with
  Ultralytics (train, fuse, val, ONNX), evaluator, dataset audit on the real data, smoke training runs.
* **Done (GPU, Kaggle):** Phase A0, seed 0 (four models), **withdrawn**: trained on the wrong pothole class.
* **Done (CPU):** labels v2 (official classes, reviewed decisions), checked against the official annotations.
* **To run (GPU):** Phase 2 on labels v2 (`docs/EXPERIMENT_PLAN.md`). No improvement is claimed as final until it holds over three
  seeds. `scripts/rfdetr_baseline.py` is written against rfdetr 1.12.1's API but has not been executed yet (no GPU
  here); the notebook runs a 1-epoch smoke test first.

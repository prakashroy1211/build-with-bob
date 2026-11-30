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

## Read first

* `docs/DATASET_AUDIT.md`: label problems found in RDD2022-India (doubled annotations, cross-class conflicts,
  painted markings labelled as potholes, road-band boxes) and measured annotation noise.
* `docs/METHOD.md`: method, equations, and the evidence each component answers.
* `docs/EXPERIMENT_PLAN.md`: protocol, phases, GPU budget and decision rules.
* `paper/manuscript_draft.md`: manuscript skeleton with tables to fill.

## Run on Kaggle (GPU)

Open `kaggle/LiNT_YOLO_kaggle.ipynb` (regenerate with `python kaggle/make_notebook.py`), set `PHASE`, and run
all. It clones this branch, downloads the dataset from Hugging Face (add an `HF_TOKEN` Kaggle secret to avoid
rate limits), audits and cleans the labels, trains the experiment matrix with fixed seeds, and writes
`runs_lint/results.jsonl`, `tables.md`, bootstrap comparisons and a T4 benchmark.

## Run locally

```bash
pip install -r requirements.txt
python -m pytest -q tests                                     # 17 fast checks (CPU, no data needed)

# dataset audit, review sheets, review template, cleaned copy
python data_tools/rdd_audit.py audit    --root DATA/augmented --out audit
python data_tools/rdd_audit.py review   --root DATA/augmented --audit audit
python data_tools/rdd_audit.py template --audit audit         # fill 'action' for manual fixes
python data_tools/rdd_audit.py clean    --root DATA/augmented --out DATA/clean [--decisions audit/review_decisions_template.csv]

# one experiment cell: architecture x assigner x seed (trains, validates, stratified test evaluation)
python scripts/run_experiment.py --data DATA/clean/data.yaml --arch lint --assign ntta --seed 0 --device 0
python scripts/aggregate.py runs_lint/results.jsonl --out runs_lint/tables.md
python -m lint_yolo.evaluate compare --a runs_lint/yolo11__tal__s0__640/lint_eval_test.json \
                                     --b runs_lint/lint__ntta__s0__640/lint_eval_test.json
python scripts/benchmark.py --weights runs_lint/*/weights/best.pt --device 0 --half --onnx
```

Architectures (`--arch`): `yolo11`, `dlrb`, `dlrb_plain`, `dlrb_acnet`, `sdi`, `lint`, `lint_plus`.
Assigners (`--assign`): `tal` (Ultralytics default), `iou`, `nwd`, `inner`, `ntta_iso`, `ntta`.

## Layout

```
lint_yolo/      modules.py (DLRepConv, DLRB, SDI), assign.py (NT-TAL + baselines), model.py (presets,
                pretrained-safe upgrade), train.py (Ultralytics trainer), evaluate.py (stratified AP, bootstrap)
data_tools/     rdd_audit.py (audit / review / template / clean); audit_results/ (outputs on the real data)
scripts/        run_experiment.py, aggregate.py, benchmark.py, simulate_label_noise.py, make_figures.py
kaggle/         end-to-end notebook
docs/, paper/   audit report, method, experiment plan, manuscript draft
figures/        architecture, re-parameterisation, label-noise ceiling
tests/          unit and integration tests
```

## Status

* **Done and verified (CPU):** modules and exact re-parameterisation, pretrained-safe integration with
  Ultralytics (train, fuse, val, ONNX), evaluator, dataset audit on the real data, smoke training runs.
* **To run (GPU):** every accuracy number. No accuracy improvement is claimed until Phase A of the experiment
  plan has been run with three seeds.

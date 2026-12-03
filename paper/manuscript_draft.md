# Manuscript draft

> Status: **draft skeleton**. Everything marked `[R: ...]` is a result that must come from the Phase A–G runs in
> `docs/EXPERIMENT_PLAN.md`. Do not fill placeholders with expected values. Measured complexity figures can be cited as is; dataset
> statistics must come from labels v2 (`docs/LABEL_FIX_V2.md`), and the label-noise analysis needs a valid noise
> estimate (see Status).
> References marked *(verify)* must be checked against the original paper before submission.

## Status — read before writing

* **Labels v2 (`docs/LABEL_FIX_V2.md`).** The dataset's class 3 held no potholes (official D44/D01/D43/D11/D50; the
  official potholes were missing). All Phase A0 numbers below are withdrawn; re-run everything on labels v2.
* **The "measured annotation noise" is not a pothole measurement.** The 10 "doubly annotated potholes" are D01 joint
  + D44 white-line box pairs drawn over the same strip (`docs/DATASET_AUDIT.md` §4). Do not claim C1's noise
  measurement or "τ_s measured" as written below; either measure noise with a small re-annotation study or present
  ρ, τ_s as hyperparameters with a sensitivity analysis.

### Earlier status after Phase A0 (seed 0, old labels, withdrawn)

* Supported so far (one seed; confirm with P1 seeds): the **LiNT architecture** improves test AP50 over YOLO11n by
  +2.3 points (bootstrap 95 % CI above zero), with the gain concentrated on small (+7.5), medium (+4.2) and thin
  (+8.7) damage, at +2.1 % parameters and +15 % FLOPs. At a validation-chosen precision of 0.80 it recalls 30.1 % of
  damage vs 22.7 % for YOLO11n.
* **Original NT-TAL (ET-IoU targets) is a partly negative result**: more small damage above threshold, but lower
  precision and mAP50-95. Keep it in the paper as an analysed failure that motivates NC-TAL; do not claim it as an
  improvement. NC-TAL / `ntta_nc` are untested (P3); write C2 only after P3.
* Evaluation protocol fixed: NMS IoU 0.5 for every model; precision reported at validation-chosen targets.
* Full numbers: `docs/RESULTS_PHASE_A0.md`.

## Title options

1. **Found but Not Confident: Noise-Tolerant Assignment and Direction-Aware Re-parameterisation for Real-Time
   Detection of Small Road Damage in Indian Street-View Images**
2. LiNT-YOLO: A Line-aware, Noise-Tolerant Nano Detector for Small Road Damage on Indian Roads
3. Why Lightweight Detectors Miss Small Road Damage: Label Noise, IoU-Coupled Confidence and a Zero-Cost Remedy

## Abstract (template, about 230 words)

Automated road-damage detection from vehicle-mounted cameras must run in real time on low-cost hardware, yet
lightweight detectors miss many small and thin defects. On the Indian subset of RDD2022 we show that these
misses are rarely localisation errors: most missed small defects are found with the correct class and an
IoU ≥ 0.5, but with a confidence far below the operating threshold. We trace this "found but not confident"
behaviour to the interaction between IoU-coupled classification targets in task-aligned label assignment and
annotation noise. `[R: annotation-noise estimate from a re-annotation study, or rephrase; the duplicated-label
estimate is not valid, see Status]` Annotation noise caps the IoU, and hence the confidence target, that even a perfect detector can
reach, most severely for small and elongated cracks. We propose LiNT-YOLO, which (i) replaces IoU in the assigner
with an anisotropic Edge-Tolerant IoU (NT-TAL) at zero inference cost, (ii) adds direction-aware re-parameterised
depth-wise blocks whose horizontal, vertical and diagonal line branches fold into a single kernel after
training, and (iii) injects stride-4 detail into the P3 head without a P2 head. All additions start as the
identity, so COCO-pretrained weights are fully reused. We also release a label audit of RDD2022-India (doubled
annotations, cross-class conflicts, painted markings labelled as potholes, road-band boxes) and a size-aware
evaluation protocol. LiNT-YOLO has 2.65 M parameters and 7.4 GFLOPs (+2.1 % / +15 % over YOLO11n) and reaches
`[R: mAP50, relative-small AP50, FPS on T4]`, improving over YOLO11n by `[R: Δ ± CI]` over three seeds.

**Keywords:** road damage detection; small object detection; label assignment; annotation noise; structural
re-parameterisation; YOLO; India; real-time inspection.

## 1. Introduction

1. *Context.* India's road network and maintenance needs; low-cost monitoring with dashcams/smartphones;
   real-time, on-device constraints (cite surveys from the project literature survey).
2. *Problem.* Small and thin damage (distant cracks, early potholes) occupies a small fraction of the image; in
   RDD2022-India 20 % of objects cover < 1 % of the image, while only 1.5 % are "small" under COCO's absolute
   definition, so size must be defined relative to the image (Section 3).
3. *What the literature does.* Adds resolution (P2 heads, slicing/SAHI), attention and heavier fusion (RSDD,
   YOLOv11-ATL, ...), usually with single-run comparisons and overall mAP.
4. *What we observe.* Controlled experiments with four YOLO families: misses of small damage are dominated by
   low-confidence correct detections, P2 increases this share, and generic attention suppresses weak responses.
   Cite our numbers: YOLO11s 56 of 88 small misses low-confidence vs 8 localisation failures; P2 raises
   low-confidence misses 56 → 65. *(From the project's preliminary single-seed runs; re-confirm with the new
   protocol, Phase A, before final submission.)*
5. *Insight.* IoU-coupled targets plus annotation noise create a confidence ceiling (Fig. noise ceiling).
6. *Contributions* (keep exactly these four, each backed by a section and a table):
   * **C1 Diagnosis:** first quantitative account of the confidence-ceiling effect for road damage, with annotation
     noise measured `[R: re-annotation study; the duplicated-label estimate is invalid, see Status]`.
   * **C2 Noise-aware assignment:** an analysis showing that a *saturating* tolerant IoU (NT-TAL) trades precision for
     recall, and a monotone **noise-calibrated IoU (NC-TAL)** built from the measured noise ceiling. Zero inference
     cost; drop-in for YOLOv8/YOLO11. *(Claim the gain only if Phase-2 P3 shows it.)*
   * **C3 DLRep/DLRB + SDI:** oriented line re-parameterisation that deploys as a plain depth-wise kernel, plus
     lossless stride-4 detail injection; pretrained-compatible by construction; +2.1 % parameters.
   * **C4 Data and protocol:** a label audit and cleaning log for RDD2022-India, relative-area and elongation
     strata, val-selected operating points, multi-seed and paired-bootstrap testing.

## 2. Related work (outline)

* **Road-damage detection.** RDD2020/RDD2022 and the CRDDC'2022 challenge (Arya et al.) *(verify venue)*; YOLO
  variants for road damage, e.g. RSDD (Wu et al., *Sci. Rep.* 15:11032, 2025), YOLOv11-ATL (*PLOS ONE*, 2025)
  *(verify)*; slicing with SAHI for small road damage (Matsuda et al., IEEE TENSYMP 2026,
  DOI 10.1109/TENSYMP68909.2026.11703992); India-subset studies (ISPRS Annals X-5-W2-2025) *(verify)*.
* **Small-object detection.** High-resolution heads, SPD-Conv (Sunkara & Luo, ECML-PKDD 2022), attention,
  slicing (SAHI, Akyon et al., ICIP 2022), surveys from the literature notes.
* **Label assignment and quality-aware classification.** TOOD (Feng et al., ICCV 2021); GFL (Li et al.,
  NeurIPS 2020); VarifocalNet (Zhang et al., CVPR 2021); tiny-object similarities NWD (Wang et al., 2021; Xu et
  al., ISPRS J. 2022) and RFLA (Xu et al., ECCV 2022); Inner-IoU (Zhang et al., 2023); shape-sensitive assignment
  for slender targets (*Remote Sensing* 16(14):2643, 2024).
* **Learning with noisy boxes.** KL-Loss (He et al., CVPR 2019); learning from noisy anchors (Li et al., CVPR
  2020); OA-MIL (Liu et al., ECCV 2022). Contrast: they re-estimate boxes or reweight anchors; we change the
  quality measure that sets confidence targets, from a measured noise model.
* **Strip / shape-aware road-damage detectors (closest work).** StripRFNet (Lin et al., arXiv 2510.16115, 2025):
  YOLO11-based; strip receptive-field module (1×k / k×1 strip convolutions, strip pooling), shape perception and
  small-scale enhancement modules; RDD2022 *(verify numbers)*. Contrast: our line branches are folded away at
  deployment (zero extra cost), include diagonals, and are inserted without replacing pretrained layers.
* **Real-time transformers.** RT-DETR; RF-DETR (Roboflow, arXiv 2511.09554, 2025): DINOv2 backbone, NAS-derived
  variants; Nano/Small/Medium 30.5/32.1/33.7 M parameters at 384/512/576 px, 2.3–4.4 ms on a T4 with TensorRT FP16
  *(vendor-reported)*. An independent micromobility benchmark (arXiv 2603.18192) found RF-DETR better overall but not
  better than YOLO11 on small objects. Include RF-DETR-S as a baseline (Phase-2 P8) and report its parameters.
* **Re-parameterisation and directional kernels.** ACNet (Ding et al., ICCV 2019), RepVGG (CVPR 2021), Diverse
  Branch Block (CVPR 2021), MobileOne (CVPR 2023); oriented 1D kernels (Kirchmeyer & Deng, ICCV 2023); strip
  pooling (Hou et al., CVPR 2020); LSKA *(verify)*; dynamic snake convolution for tubular structures (Qi et al.,
  ICCV 2023).

## 3. Dataset and label audit

Use `docs/LABEL_FIX_V2.md` for the dataset and counts (labels v2), and `docs/DATASET_AUDIT.md` only for the D00/D10/D20
findings (its D40 statistics describe the non-pothole boxes of the old labels). Suggested items:
* **Table 1:** split composition and per-class counts.
* **Table 2:** small-object counts under COCO vs relative-area definitions; elongation by class.
* **Table 3:** label issues by split (doubled, cross-class, painted markings, group boxes, orientation),
  with handling.
* **Fig. 2:** examples (cross-class, painted marking, group box).
* **Box: annotation noise.** `[R: re-annotation study]` (the earlier "10 doubly annotated potholes" were joint/line
  box pairs, not repeated pothole annotations; see Status).
* **Cleaning protocol** and change log; train and test share capture routes (threat to validity).

## 4. Method

Use `docs/METHOD.md` sections 2–6 (equations ready). Figures: architecture, re-parameterisation, noise ceiling.
State α = 0.5, β = 6, k = 10 (Ultralytics defaults), τ_s = 0.05 (hyperparameter; see Status), τ_l = 0.20, m0 = 2 px, k = 7.

## 5. Experimental setup

Copy `docs/EXPERIMENT_PLAN.md` §1 (fixed protocol). Hardware: Kaggle Tesla T4 (16 GB), Ultralytics `[version]`,
PyTorch `[version]`. Report seeds, epochs, image size, optimiser, augmentation, and that test is used once.

## 6. Results (tables to fill)

Withdrawn Phase A0 values (old labels, class 3 not potholes; for reference only, do not report):
YOLO11n+TAL 0.335 / LiNT+TAL 0.358 / YOLO11n+NT-TAL 0.322 / LiNT+NT-TAL 0.332 (mAP50); relative-small AP50 0.170 /
0.245 / 0.196 / 0.218.

**Table 4: Main 2 × 2** (cleaned labels, test split, mean ± std over 3 seeds)

| Model | Assigner | mAP50 | mAP50-95 | AP50 small (rel.) | AP50 thin | D00 | D20 | D40 | Params (M) | GFLOPs | FPS (T4) |
|---|---|---|---|---|---|---|---|---|---:|---:|---|
| YOLO11n | TAL | [R] | [R] | [R] | [R] | [R] | [R] | [R] | 2.60 | 6.4 | [R] |
| YOLO11n | NT-TAL | [R] | | | | | | | 2.60 | 6.4 | [R] |
| LiNT arch | TAL | [R] | | | | | | | 2.65 | 7.4 | [R] |
| **LiNT-YOLO** | **NT-TAL** | [R] | | | | | | | 2.65 | 7.4 | [R] |

Add paired-bootstrap 95 % CIs for Δ vs YOLO11n (`*_vs_base.json`).

**Table 5: Failure taxonomy of relative-small objects** (detected / low-confidence / mislocalised / missed) at the
val-selected threshold: the direct test of C1/C2. Expect the low-confidence share to fall with NT-TAL; report
whatever happens.

**Table 6: Architecture components** (Phase B): plain DW vs ACNet-style vs DLRep (identical deployed cost), SDI,
`lint_plus`.

**Table 7: Assigner comparison** (Phase C): IoU, NWD, Inner-IoU, isotropic vs anisotropic ET-IoU.

**Table 8: Sensitivity** (Phase D): τ_l ∈ {0.10, 0.20, 0.30}, τ_s ∈ {0.02, 0.05}.

**Table 9: Effect of label cleaning** (Phase E) and evaluation on original vs cleaned test labels.

**Table 10: Generality and comparison** (Phase F/G): YOLOv8n ± NT-TAL, YOLO11s ± NT-TAL, YOLO26n, P2 variant;
second dataset (N-RDD2024).

**Table 11: Efficiency:** params, GFLOPs, T4 FP16 latency/FPS, ONNX CPU latency; compare with P2 (10.3 GFLOPs).

Figures: PR curves per class; qualitative examples (small potholes, thin cracks, painted-marking false positives,
bonnet reflections); confidence histograms of matched small objects for TAL vs NT-TAL.

## 7. Discussion

* Why tolerant targets help (or not) at IoU 0.5 vs 0.5:0.95 (expected trade-off: less IoU-ranked scores).
* What the identical-deployment ablation (plain DW vs DLRep) says about inductive bias through optimisation.
* Label noise in the test set: rankings on original vs cleaned labels.
* Limitations: one capture campaign; D10 has 7 test objects; axis-aligned boxes for diagonal cracks (rotated boxes
  or segmentation as future work); tolerances partly hand-set (τ_l).

## 8. Conclusion

Three or four sentences: the diagnosis, the zero-cost remedy, the measured gains `[R]`, the released audit.

## Declarations

* **Data availability:** RDD2022 (public); cleaned labels, change log and audit outputs released with the code.
* **Code availability:** this repository (tests, Kaggle notebook, exact configs, seeds).
* Competing interests, funding, author contributions: `[fill]`.
* Authors and affiliations: `[fill]`.

## Target journals (fit and bar)

| Journal | Fit | Notes |
|---|---|---|
| *Journal of Real-Time Image Processing* (Springer) | real-time + method | good fit for the efficiency angle |
| *IEEE Access* | applied method + dataset | fast; needs clear ablations |
| *Scientific Reports* | same venue as RSDD | values rigour (multi-seed, CIs) |
| *Sensors* / *Applied Sciences* (MDPI) | applied, quick review | APCs; lower bar |
| *Engineering Applications of AI*, *Automation in Construction*, *Computer-Aided Civil and Infrastructure Engineering* | stretch | need Phase G (second dataset) and clear gains |

## Pre-submission checklist

- [ ] Phase A complete (3 seeds) with CIs; numbers in Tables 4–5 only from `results.jsonl`.
- [ ] All claims in the abstract backed by a table row.
- [ ] Every *(verify)* reference checked; no citation added from memory without the paper in hand.
- [ ] Cleaning log, audit outputs, configs, seeds and code released.
- [ ] Threats to validity stated (shared capture routes, small strata, test-label noise).

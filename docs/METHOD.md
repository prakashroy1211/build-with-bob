# LiNT-YOLO: method

**L**ine-aware, **N**oise-**T**olerant YOLO for small road damage in Indian street-view images.
Working name: rename freely.

![architecture](../figures/lint_architecture.png)

## 1. Evidence the design is built on

From the project's own experiments on RDD2022-India (YOLO11n/s, YOLOv8n, YOLO26n; single seeds):

1. **Small-damage misses are mostly "found but not confident".** For relative-small objects (< 1 % of the image),
   recall at confidence 0.001 is 73–76 % but only 22–35 % at the operating threshold. Of the *missed* small
   objects, 60–71 % had a correct-class prediction with IoU ≥ 0.5 whose confidence was far below the threshold
   (YOLO11s 56/88, + P2 65/91, + P2 + GAM 57/95; median confidence ≈ 0.02–0.035), while only 4–9 % were
   localisation failures (8/88, 4/95).
2. **More resolution did not fix it.** A P2 head reduced complete misses (24 → 17) but *increased* low-confidence
   misses (56 → 65), cost +60 % FLOPs, and was inconsistent across model families and datasets.
3. **Modules that suppress or replace pretrained features hurt.** GAM raised precision but cut small-object recall
   (32.1 → 29.1 %); CrossConv replacing 3 × 3 convolutions lowered it further (→ 23.9 %); a custom RSDD model
   trained without transferring pretrained weights reached mAP50 ≈ 0.09–0.12.
4. **The labels are noisy in ways that cap IoU** (doubled annotations, group boxes, painted markings, ambiguous
   crack end-points); a rough proxy gives per-edge noise ≈ 4.6 % of the box side (`DATASET_AUDIT.md` §4; it comes
   from joint/line box pairs, not repeated pothole annotations, so treat it as a hyperparameter until measured).

Design rules that follow: (a) never degrade pretrained features: add residual branches that start as the
identity; (b) give the network a crack-shaped inductive bias without extra inference cost; (c) fix the
supervision that produces low confidence, at zero inference cost; (d) keep stride-4 detail without a P2 head.

## 2. Why confidence collapses: IoU-coupled targets meet noisy, thin boxes

YOLOv8/YOLO11 train classification with task-aligned learning (TAL, from TOOD). For ground truth g and anchor i
with predicted score s_i and box b_i:

    t_i = s_i^α · u(b_i, g)^β          (α = 0.5, β = 6; u = CIoU clamped at 0)

The top-k anchors (k = 10) inside g become positives. Their **classification target** is
t̂_i = t_i / max_j t_j · max_j u(b_j, g). The best anchor of every object is therefore trained toward
the largest IoU any prediction reached on that object, not toward 1.

If the label is noisy, even a perfect prediction reaches only the label-noise ceiling. That ceiling falls for
small and elongated boxes (`figures/label_noise_ceiling.png`). With the measured noise, the expected IoU of a
*perfect* detector against the label is 0.85 for large compact boxes, 0.69–0.72 for 16-px boxes, and 0.60–0.69
for thin cracks with end-point ambiguity. The detector learns to give exactly these objects low confidence, which
is the failure mode observed.

## 3. NT-TAL: noise-tolerant task alignment (training only)

Replace u in the assigner (positive selection **and** soft target) by the **Edge-Tolerant IoU**

    ET-IoU(b, g) = max_{g' ∈ T(g)} IoU(b, g'),

where T(g) contains every box whose four edges each lie within a tolerance band of the corresponding edge of g.
The maximiser has a closed form: move each GT edge toward the predicted edge, by at most its tolerance, so ET-IoU
costs about as much as one IoU. Tolerances are anisotropic:

    e = 1 − short/long                                   (elongation)
    m_long  = (τ_s + (τ_l − τ_s)·e) · long + m0          (edges at the ends of the box)
    m_short =  τ_s · short + m0                          (edges along the box)
    each capped at 0.45 × the side; τ_s = 0.05 (from the rough noise proxy; a hyperparameter), τ_l = 0.20, m0 = 2 px.

Properties (unit-tested): ET-IoU ≥ IoU; ET-IoU = IoU when τ_s = τ_l = m0 = 0; ET-IoU = 1 when all predicted edges
are within tolerance. The **box regression loss is unchanged** (CIoU + DFL against the original box), so
localisation pressure stays; only *which anchors are positive* and *how confident they should be* become tolerant.
Worked example: a 20 × 200 px crack predicted 6 px to the side and 30 px short has IoU 0.47; ET-IoU is 0.74
(isotropic variant 0.68, NWD 0.71, Inner-IoU 0.53).

Related but different: NWD (tiny objects, Gaussian similarity), Inner-IoU (scaled auxiliary boxes), RFLA (receptive
field priors), shape-aware assignment for slender targets (dynamic IoU thresholds), OA-MIL and noisy-anchor
learning (refine boxes or reweight anchors). NT-TAL changes only the *quality measure inside TAL*. It is derived
from a measured label-noise model and is anisotropic in crack geometry. All of the overlap-based alternatives are
implemented as switchable baselines (`--assign iou|nwd|inner|ntta_iso|ntta`).

### 3b. What Phase A0 showed, and NC-TAL

Trained with NT-TAL, YOLO11n detected more small damage at the 0.25 threshold (37 → 49 of 134) but lost precision,
mAP50-95 and large-object AP (`RESULTS_PHASE_A0.md`). The cause: ET-IoU **saturates** at 1 for every prediction
inside the tolerance band, so the soft targets no longer rank boxes by quality. It is also **non-monotone** in IoU,
because each edge is clipped separately, so it can reorder boxes.

**NC-TAL** keeps the motivation (label noise caps the target) but removes both problems:

    NC-IoU(b, g) = min(1, IoU(b, g) / c(g)^κ)

where c(g) is the expected IoU between a box and a noisy annotation of it under the assumed noise model
(σ = 4.6 % of the side + 1 px, extra end-point noise along elongated boxes), tabulated over short side and aspect
ratio. NC-IoU is a monotone rescaling of IoU: a better box never gets a lower target. It lifts small and thin
objects most (their ceiling c is lowest) and leaves large compact boxes almost unchanged (c ≈ 0.85). κ = 1 by
default (`--nc-power`). A decoupled variant `ntta_nc` uses ET-IoU only to *choose* positives and NC-IoU to set
their targets. Both are unit-tested; neither has been trained yet (Phase 2, P3).

## 4. DLRepConv and DLRB: crack-shaped kernels at zero deployed cost

**DLRepConv(k)** is a depth-wise k × k convolution trained as six parallel branches, each with its own
BatchNorm:

| branch | support in the k × k kernel |
|---|---|
| square | full k × k |
| local | central 3 × 3 |
| horizontal | 1 × k |
| vertical | k × 1 |
| diagonal | main diagonal (k weights) |
| anti-diagonal | anti-diagonal (k weights) |

At deployment every branch's BatchNorm is folded and the kernels are zero-padded and summed into **one** k × k
depth-wise kernel with bias. The folding is exact (verified to ~1e-6), and Ultralytics' own `fuse()` performs it
during validation and export. The deployed network is identical to one with a plain depth-wise k × k
convolution. The extra branches change only the optimisation: like ACNet/RepVGG/DBB, but with **oriented line
supports matched to thin cracks in perspective** (longitudinal cracks look near-vertical or diagonal, transverse
cracks near-horizontal).

![re-parameterisation](../figures/dlrep_reparam.png)

**Closest prior work, cite and contrast.** StripRFNet (Lin et al., arXiv 2510.16115, Oct 2025) is a YOLO11-based
road-damage detector on RDD2022. It adds a Strip Receptive Field Module (large 1×k / k×1 strip convolutions and strip
pooling for slender cracks), a Shape Perception Module and a Small-Scale Enhancement Module. So "strip kernels for
cracks" is **not new**. What DLRep adds: (i) the strips are training-time branches folded into one depth-wise kernel,
so deployment costs nothing extra; (ii) diagonal and anti-diagonal line branches for cracks that run diagonally in
perspective; (iii) zero-initialised residual insertion that keeps every COCO-pretrained weight. Phase B
(`dlrb_plain` vs `dlrb_acnet` vs `dlrb`) isolates (i)–(ii) at identical deployed cost.

**DLRB** (Directional-Line Residual Block): `y = x + PW(SiLU(DLRepConv_k(x)))`, where the point-wise projection's
BatchNorm scale starts at 0. The block is an exact identity at insertion, so all COCO-pretrained weights keep
working. This is the opposite of the earlier RSDD/CrossConv attempts, which replaced pretrained layers. Placement
(YOLO11 layer indices): after C3k2 at stride 4 (L2) and stride 8 (L4), and on the P3 neck output (L16), all k = 7.

## 5. SDI: stride-4 detail without a P2 head

`P3' = P3 + PW(pixel_unshuffle(C2, 2))`, with the projection zero-initialised. Pixel-unshuffle moves each 2 × 2
neighbourhood into channels, so nothing is skipped. A stride-2 convolution can step over a 1–2 px crack; this
rearrangement cannot. The P3 head receives stride-4 detail at +0.2 GFLOPs, versus +3.9 GFLOPs for the
project's P2 head.

## 6. Complexity (measured, fused, 640 × 640)

| model | params (M) | GFLOPs |
|---|---:|---:|
| YOLO11n | 2.598 | 6.44 |
| LiNT-YOLO | 2.652 (+2.1 %) | 7.40 (+15 %) |
| YOLO11n + P2 (project N2) | 2.66 | 10.3 |

## 7. What is claimed, and what must still be shown

* **Shown (this repo):** exact re-parameterisation; identity at initialisation; Ultralytics integration (train,
  fuse, val, export); measured complexity; dataset audit; label-noise measurement and ceiling analysis.
* **To be shown by Phase A–C experiments:** that NT-TAL reduces the low-confidence share of small-object misses
  and raises relative-small AP50; that DLRep beats a plain depth-wise kernel at identical inference cost; that
  the combination improves mAP50 over YOLO11n beyond seed noise. None of these is assumed in the paper draft.

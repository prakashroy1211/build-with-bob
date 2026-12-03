"""
Noise-Tolerant Task Alignment (NT-TAL) and the baselines it is compared with.

Why
---
In YOLOv8/YOLO11 the classification target of every positive anchor is its
task-alignment value, normalised so that the best anchor of a ground truth
(GT) receives exactly the largest IoU that any prediction reached for that GT.
The confidence a detector learns for an object is therefore capped by the IoU
it can reach on that object during training.

For road damage that cap is low for reasons unrelated to whether the damage
is present: crack end-points are ambiguous, so annotators disagree on box
length; thin and diagonal cracks get loose axis-aligned boxes; and IoU drops
fastest for small and elongated boxes when an edge moves by a few pixels.
The detector learns to give such objects low scores: the "found but not
confident" failure measured on RDD2022-India, where most missed small objects
had a correct-class, IoU >= 0.5 prediction with confidence far below the
threshold.

What
----
NT-TAL replaces the IoU used inside the assigner (for both positive selection
and the soft classification target) with an Edge-Tolerant IoU (ET-IoU):

    ET-IoU(p, g) = max over g' in T(g) of IoU(p, g'),

where T(g) is the set of boxes whose every edge lies within a tolerance band
of the corresponding edge of g.  The maximiser has a closed form (move each GT
edge towards the predicted edge, by at most the tolerance), so ET-IoU costs
about as much as one IoU.

Tolerance is anisotropic: along a box's long axis it grows with elongation
e = 1 - short/long, because the end-points of thin cracks are the least
reliable coordinates; across the box it stays small:

    m_long  = (tau_s + (tau_l - tau_s) * e) * long + m0
    m_short =  tau_s * short + m0,     each capped at 0.45 * side.

With tau_s = tau_l = m0 = 0, ET-IoU equals IoU and NT-TAL equals plain TAL with
an IoU (not CIoU) quality.  The box regression loss (CIoU + DFL) is unchanged,
so localisation pressure is kept; only *who is positive* and *how confident it
should be* become tolerant to annotation noise.  Nothing changes at inference.

Baselines implemented for the ablation
--------------------------------------
* "tal"   : Ultralytics default (CIoU, clamped at 0).
* "iou"   : plain IoU (isolates the CIoU -> IoU change).
* "nwd"   : Normalized Gaussian Wasserstein Distance (Wang et al., 2021), a
            tiny-object similarity used in label assignment.
* "inner" : Inner-IoU (Zhang et al., 2023): IoU of auxiliary boxes scaled by a
            ratio about their centres.
* "ntta_iso": NT-TAL with isotropic tolerance (tau_l = tau_s), to test whether
            the anisotropy matters.
* "ntta"  : proposed.
"""
from __future__ import annotations

import torch
from ultralytics.utils.metrics import bbox_iou
from ultralytics.utils.tal import TaskAlignedAssigner

EPS = 1e-7


def _wh(b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return (b[..., 2] - b[..., 0]).clamp(min=EPS), (b[..., 3] - b[..., 1]).clamp(min=EPS)


def plain_iou(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """IoU of aligned pairs of xyxy boxes, shape (..., 4) -> (...)."""
    iw = (torch.minimum(a[..., 2], b[..., 2]) - torch.maximum(a[..., 0], b[..., 0])).clamp(min=0)
    ih = (torch.minimum(a[..., 3], b[..., 3]) - torch.maximum(a[..., 1], b[..., 1])).clamp(min=0)
    inter = iw * ih
    wa, ha = _wh(a)
    wb, hb = _wh(b)
    return inter / (wa * ha + wb * hb - inter + EPS)


def tolerance_margins(gt: torch.Tensor, tau_s: float, tau_l: float, m0: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-box edge tolerances (mx, my) in the same units as the boxes."""
    w, h = _wh(gt)
    long_, short_ = torch.maximum(w, h), torch.minimum(w, h)
    e = 1.0 - short_ / long_  # elongation in [0, 1)
    tau_long = tau_s + (tau_l - tau_s) * e
    horizontal = w >= h
    mx = torch.where(horizontal, tau_long, torch.full_like(w, tau_s)) * w + m0
    my = torch.where(horizontal, torch.full_like(h, tau_s), tau_long) * h + m0
    return torch.minimum(mx, 0.45 * w), torch.minimum(my, 0.45 * h)


def tolerant_target(gt: torch.Tensor, pd: torch.Tensor, mx: torch.Tensor, my: torch.Tensor) -> torch.Tensor:
    """The box inside the tolerance set of `gt` that best matches `pd` (closed form)."""
    x1 = torch.maximum(torch.minimum(pd[..., 0], gt[..., 0] + mx), gt[..., 0] - mx)
    x2 = torch.maximum(torch.minimum(pd[..., 2], gt[..., 2] + mx), gt[..., 2] - mx)
    y1 = torch.maximum(torch.minimum(pd[..., 1], gt[..., 1] + my), gt[..., 1] - my)
    y2 = torch.maximum(torch.minimum(pd[..., 3], gt[..., 3] + my), gt[..., 3] - my)
    return torch.stack((x1, y1, x2, y2), -1)


def edge_tolerant_iou(gt, pd, tau_s=0.05, tau_l=0.20, m0=2.0) -> torch.Tensor:
    """ET-IoU between aligned xyxy boxes (pixels).  ET-IoU >= IoU, and = 1 when
    every predicted edge is within tolerance of the corresponding GT edge."""
    mx, my = tolerance_margins(gt, tau_s, tau_l, m0)
    return plain_iou(tolerant_target(gt, pd, mx, my), pd)


def nwd(gt: torch.Tensor, pd: torch.Tensor, C: float = 64.0) -> torch.Tensor:
    """Normalized Gaussian Wasserstein Distance similarity, exp(-W2 / C)."""
    wg, hg = _wh(gt)
    wp, hp = _wh(pd)
    cg = (gt[..., :2] + gt[..., 2:]) / 2
    cp = (pd[..., :2] + pd[..., 2:]) / 2
    w2 = ((cg - cp) ** 2).sum(-1) + ((wg - wp) ** 2 + (hg - hp) ** 2) / 4
    return torch.exp(-w2.clamp(min=0).sqrt() / C)


def inner_iou(gt: torch.Tensor, pd: torch.Tensor, ratio: float = 1.2) -> torch.Tensor:
    """Inner-IoU: IoU of auxiliary boxes scaled by `ratio` about their centres."""

    def scale(b):
        c = (b[..., :2] + b[..., 2:]) / 2
        half = (b[..., 2:] - b[..., :2]) * ratio / 2
        return torch.cat((c - half, c + half), -1)

    return plain_iou(scale(gt), scale(pd))


# --------------------------------------------------------------------------- #
# Noise-calibrated IoU (NC-IoU)
# --------------------------------------------------------------------------- #
def noise_ceiling_table(rho: float = 0.046, s0: float = 1.0, gamma: float = 0.10, n: int = 4000, seed: int = 0):
    """Expected IoU between a box and an annotation of it under the measured label-noise model.

    Grid over the short side s (px, log-spaced 2..1000) and the aspect ratio a = long/short (log-spaced 1..40).
    Per-edge Gaussian noise: sigma = rho*short + s0 across the box, (rho + gamma*e)*long + s0 along it,
    e = 1 - 1/a.  rho = 0.046 comes from 10 overlapping D01/D44 box pairs in RDD2022-India (a rough proxy for
    box-placement noise, not a measurement on damage boxes; docs/DATASET_AUDIT.md section 4), so treat it as a setting.
    Returns (log_s grid, log_a grid, table[len(log_a), len(log_s)]) as torch tensors.
    """
    import numpy as np

    rng = np.random.default_rng(seed)
    log_s = np.linspace(np.log(2.0), np.log(1000.0), 48)
    log_a = np.linspace(0.0, np.log(40.0), 24)
    z = rng.normal(0, 1, (n, 4))
    tab = np.zeros((len(log_a), len(log_s)))
    for i, la in enumerate(log_a):
        a = np.exp(la)
        e = 1 - 1 / a
        for j, ls in enumerate(log_s):
            s = np.exp(ls)
            L = s * a
            sx, sy = rho * s + s0, (rho + gamma * e) * L + s0
            x1, y1 = z[:, 0] * sx, z[:, 1] * sy
            x2, y2 = s + z[:, 2] * sx, L + z[:, 3] * sy
            x2, y2 = np.maximum(x2, x1 + 1e-3), np.maximum(y2, y1 + 1e-3)
            iw = np.clip(np.minimum(x2, s) - np.maximum(x1, 0), 0, None)
            ih = np.clip(np.minimum(y2, L) - np.maximum(y1, 0), 0, None)
            inter = iw * ih
            tab[i, j] = (inter / ((x2 - x1) * (y2 - y1) + s * L - inter)).mean()
    return torch.tensor(log_s, dtype=torch.float32), torch.tensor(log_a, dtype=torch.float32), torch.tensor(
        tab, dtype=torch.float32)


def lookup_ceiling(gt: torch.Tensor, table) -> torch.Tensor:
    """Bilinear look-up of the expected label-noise IoU ceiling for xyxy GT boxes."""
    log_s, log_a, tab = (t.to(gt.device) for t in table)
    w, h = _wh(gt)
    s = torch.minimum(w, h).clamp(min=float(log_s[0].exp()), max=float(log_s[-1].exp()))
    a = (torch.maximum(w, h) / torch.minimum(w, h)).clamp(min=1.0, max=float(log_a[-1].exp()))
    fs = (s.log() - log_s[0]) / (log_s[1] - log_s[0])
    fa = (a.log() - log_a[0]) / (log_a[1] - log_a[0])
    j0 = fs.floor().clamp(0, len(log_s) - 2).long()
    i0 = fa.floor().clamp(0, len(log_a) - 2).long()
    ts, ta = (fs - j0).clamp(0, 1), (fa - i0).clamp(0, 1)
    v00, v01 = tab[i0, j0], tab[i0, j0 + 1]
    v10, v11 = tab[i0 + 1, j0], tab[i0 + 1, j0 + 1]
    return (1 - ta) * ((1 - ts) * v00 + ts * v01) + ta * ((1 - ts) * v10 + ts * v11)


def noise_calibrated_iou(gt, pd, table, power: float = 1.0) -> torch.Tensor:
    """NC-IoU = min(1, IoU / c(gt)^power): divides out the IoU a perfect prediction is expected to lose to label
    noise for this box geometry.  Unlike ET-IoU it never saturates below the ceiling, so better boxes keep
    higher targets (scores stay ranked by localisation quality)."""
    c = lookup_ceiling(gt, table).clamp(min=0.2) ** power
    return (plain_iou(gt, pd) / c).clamp(0, 1)


class LiNTAssigner(TaskAlignedAssigner):
    """TaskAlignedAssigner whose overlap measure is configurable (see module doc).

    Single-measure modes use one overlap for both roles of TAL (choosing positives and setting their soft target):
        tal, iou, ntta, ntta_iso, nwd, inner, nctal
    Decoupled modes use one measure to *choose* positives and another to set the *target magnitude*:
        ntta_sel : choose with ET-IoU, target = IoU
        ntta_nc  : choose with ET-IoU, target = NC-IoU
    """

    MODES = ("tal", "iou", "ntta", "ntta_iso", "nwd", "inner", "nctal", "ntta_sel", "ntta_nc")
    DECOUPLED = {"ntta_sel": ("et", "iou"), "ntta_nc": ("et", "nc")}

    def __init__(self, mode: str = "ntta", tau_s: float = 0.05, tau_l: float = 0.20, m0: float = 2.0,
                 nwd_c: float = 64.0, inner_ratio: float = 1.2, nc_rho: float = 0.046, nc_s0: float = 1.0,
                 nc_gamma: float = 0.10, nc_power: float = 1.0, **kw):
        import inspect

        accepted = inspect.signature(TaskAlignedAssigner.__init__).parameters  # differs across Ultralytics versions
        super().__init__(**{k: v for k, v in kw.items() if k in accepted})
        assert mode in self.MODES, f"mode must be one of {self.MODES}"
        self.mode, self.tau_s, self.tau_l, self.m0 = mode, tau_s, tau_l, m0
        self.nwd_c, self.inner_ratio, self.nc_power = nwd_c, inner_ratio, nc_power
        self._measure = None  # set while computing decoupled metrics
        self._table = noise_ceiling_table(nc_rho, nc_s0, nc_gamma) if mode in ("nctal", "ntta_nc") else None

    def get_box_metrics(self, *args, **kw):
        if self.mode not in self.DECOUPLED:
            return super().get_box_metrics(*args, **kw)
        sel, tgt = self.DECOUPLED[self.mode]
        try:
            self._measure = sel
            align_metric, _ = super().get_box_metrics(*args, **kw)   # who becomes positive (ranking)
            self._measure = tgt
            _, overlaps = super().get_box_metrics(*args, **kw)       # how confident they should be
        finally:
            self._measure = None
        return align_metric, overlaps

    def iou_calculation(self, gt_bboxes: torch.Tensor, pd_bboxes: torch.Tensor) -> torch.Tensor:
        m = self._measure or self.mode
        if m == "tal":
            return super().iou_calculation(gt_bboxes, pd_bboxes)
        if m == "iou":
            return plain_iou(gt_bboxes, pd_bboxes).clamp_(0, 1)
        if m in ("ntta", "et"):
            return edge_tolerant_iou(gt_bboxes, pd_bboxes, self.tau_s, self.tau_l, self.m0).clamp_(0, 1)
        if m == "ntta_iso":
            return edge_tolerant_iou(gt_bboxes, pd_bboxes, self.tau_s, self.tau_s, self.m0).clamp_(0, 1)
        if m == "nwd":
            return nwd(gt_bboxes, pd_bboxes, self.nwd_c).clamp_(0, 1)
        if m == "inner":
            return inner_iou(gt_bboxes, pd_bboxes, self.inner_ratio).clamp_(0, 1)
        if m in ("nctal", "nc"):
            return noise_calibrated_iou(gt_bboxes, pd_bboxes, self._table, self.nc_power)
        raise ValueError(m)


def bbox_iou_check(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Ultralytics IoU for aligned pairs (used in tests to validate plain_iou)."""
    return bbox_iou(a, b, xywh=False).squeeze(-1)

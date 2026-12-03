#!/usr/bin/env python3
"""
Motivation experiment: how much IoU can a *perfect* detector reach when the
labels themselves are noisy?  In TAL-based YOLO training this IoU caps the
classification (confidence) target of the object.

Noise model (per box edge, Gaussian, in pixels at the model input size):
    sigma_short = rho * short + s0          for the two edges across the box
    sigma_long  = (rho + gamma * e) * long + s0   for the two edges along it
with e = 1 - short/long (elongation).  rho = 0.046 is a rough proxy from
RDD2022-India: five label files hold overlapping D01 (joint) and D44 (white
line) boxes on the same strip, whose disagreement implies 4.6 % of the side.
It is not a measurement on damage boxes (docs/DATASET_AUDIT.md section 4).
gamma models extra end-point ambiguity of elongated cracks (not measurable
from the data; varied in the figure), s0 = 1 px placement/quantisation noise.

For each geometry we report E[IoU(true, noisy label)] (the TAL target cap) and
E[ET-IoU] with the NT-TAL tolerances (tau_s = 0.05, tau_l = 0.20, m0 = 2 px).

    python scripts/simulate_label_noise.py --out figures/label_noise_ceiling.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def iou(a, b):
    iw = np.clip(np.minimum(a[:, 2], b[:, 2]) - np.maximum(a[:, 0], b[:, 0]), 0, None)
    ih = np.clip(np.minimum(a[:, 3], b[:, 3]) - np.maximum(a[:, 1], b[:, 1]), 0, None)
    i = iw * ih
    return i / ((a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - i)


def et_iou(g, p, tau_s=0.05, tau_l=0.20, m0=2.0):
    import torch

    from lint_yolo.assign import edge_tolerant_iou

    return edge_tolerant_iou(torch.tensor(g, dtype=torch.float32), torch.tensor(p, dtype=torch.float32),
                             tau_s, tau_l, m0).numpy()


def simulate(short, aspect, rho=0.046, gamma=0.10, s0=1.0, n=20000, seed=0):
    rng = np.random.default_rng(seed)
    long_ = short * aspect
    e = 1 - short / long_
    true = np.tile([[0.0, 0.0, short, long_]], (n, 1))  # vertical thin box: width=short, height=long
    sx = rho * short + s0
    sy = (rho + gamma * e) * long_ + s0
    noisy = true + rng.normal(0, 1, (n, 4)) * [sx, sy, sx, sy]
    noisy[:, 2] = np.maximum(noisy[:, 2], noisy[:, 0] + 1)
    noisy[:, 3] = np.maximum(noisy[:, 3], noisy[:, 1] + 1)
    # the detector predicts the true extent; the noisy box is the label it is scored against
    return float(iou(noisy, true).mean()), float(et_iou(noisy, true).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figures/label_noise_ceiling.png")
    a = ap.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    shorts = [6, 8, 12, 16, 24, 32, 48, 64, 96, 128]
    aspects = [1, 2, 4, 8]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    rows = ["short_px,aspect,gamma,mean_IoU,mean_ET_IoU"]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    for ar, c in zip(aspects, colors):
        r = [simulate(s, ar) for s in shorts]
        axs[0].plot(shorts, [x[0] for x in r], "-o", color=c, ms=3, label=f"IoU, aspect {ar}:1")
        axs[0].plot(shorts, [x[1] for x in r], "--", color=c, lw=1.2, label=f"ET-IoU, aspect {ar}:1")
        rows += [f"{s},{ar},0.10,{x[0]:.4f},{x[1]:.4f}" for s, x in zip(shorts, r)]
    axs[0].set_xscale("log")
    axs[0].set_xlabel("short side of the box (px at 640 input)")
    axs[0].set_ylabel("expected overlap with a noisy label")
    axs[0].set_title("Confidence-target ceiling of a perfect detector")
    axs[0].legend(fontsize=7, ncol=2)
    axs[0].grid(alpha=0.3)
    for g, c in zip([0.0, 0.05, 0.10, 0.20], colors):
        r = [simulate(16, ar, gamma=g) for ar in [1, 1.5, 2, 3, 4, 6, 8]]
        axs[1].plot([1, 1.5, 2, 3, 4, 6, 8], [x[0] for x in r], "-o", color=c, ms=3, label=f"IoU, end-point noise {g:.2f}")
        axs[1].plot([1, 1.5, 2, 3, 4, 6, 8], [x[1] for x in r], "--", color=c, lw=1.2)
        rows += [f"16,{ar},{g},{x[0]:.4f},{x[1]:.4f}" for ar, x in zip([1, 1.5, 2, 3, 4, 6, 8], r)]
    axs[1].set_xlabel("aspect ratio (long / short), short side = 16 px")
    axs[1].set_title("Elongated cracks (dashed: ET-IoU)")
    axs[1].legend(fontsize=7)
    axs[1].grid(alpha=0.3)
    fig.tight_layout()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    out.with_suffix(".csv").write_text("\n".join(rows) + "\n")
    print("wrote", out, "and", out.with_suffix(".csv"))


if __name__ == "__main__":
    main()

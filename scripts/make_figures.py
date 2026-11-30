#!/usr/bin/env python3
"""Method figures for the paper:  python scripts/make_figures.py --out figures"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def kernel_figure(out: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    k = 7
    masks = {}
    m = np.ones((k, k)); masks["k x k square"] = m
    m = np.zeros((k, k)); m[2:5, 2:5] = 1; masks["3 x 3 local"] = m
    m = np.zeros((k, k)); m[3, :] = 1; masks["1 x k horizontal"] = m
    m = np.zeros((k, k)); m[:, 3] = 1; masks["k x 1 vertical"] = m
    m = np.eye(k); masks["diagonal line"] = m
    m = np.fliplr(np.eye(k)); masks["anti-diagonal line"] = m
    rng = np.random.default_rng(3)
    fused = sum(mk * rng.normal(0, 1, (k, k)) * s for mk, s in zip(masks.values(), (0.25, 0.6, 0.9, 0.9, 0.8, 0.8)))
    fig, axs = plt.subplots(1, 8, figsize=(15, 2.6), gridspec_kw={"width_ratios": [1] * 6 + [0.35, 1.15]})
    for ax, (t, mk) in zip(axs[:6], masks.items()):
        ax.imshow(mk, cmap="Blues", vmin=0, vmax=1.3)
        ax.set_title(t + "\n+ BN", fontsize=9)
    axs[6].axis("off")
    axs[6].text(0.5, 0.5, "fold\nBN\n& sum\n=", ha="center", va="center", fontsize=11, transform=axs[6].transAxes)
    axs[7].imshow(fused, cmap="RdBu_r", vmin=-2, vmax=2)
    axs[7].set_title("deployed: ONE 7 x 7\ndepth-wise conv + bias", fontsize=9)
    for ax in axs[:6].tolist() + [axs[7]]:
        ax.set_xticks(np.arange(-.5, k, 1), minor=True); ax.set_yticks(np.arange(-.5, k, 1), minor=True)
        ax.grid(which="minor", color="w", lw=0.6); ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("DLRepConv: training-time branches (left) are re-parameterised into a single kernel (right)",
                 fontsize=11, y=1.02)
    fig.savefig(out / "dlrep_reparam.png", dpi=220, bbox_inches="tight")


def arch_figure(out: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    fig, ax = plt.subplots(figsize=(13, 5.4))
    ax.set_xlim(0, 13); ax.set_ylim(0, 5.6); ax.axis("off")
    base, new, head = "#e8eef7", "#ffd9b3", "#d9f2d9"

    def box(x, y, w, h, t, c, fs=8.5, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=c, ec="#333", lw=0.9))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, weight="bold" if bold else None)

    def arr(x1, y1, x2, y2, c="#333", ls="-", rad=0.0):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=10, color=c, lw=1.1,
                                     linestyle=ls, connectionstyle=f"arc3,rad={rad}"))

    # backbone (bottom row)
    xs = [0.2, 1.45, 2.7, 4.15, 5.6, 7.05, 8.5, 9.95]
    labels = ["Conv s2\n(L0)", "Conv s2\n(L1)", "C3k2 (L2)\nstride 4", "Conv s2 +\nC3k2 (L3-4)\nstride 8",
              "Conv s2 +\nC3k2 (L5-6)\nstride 16", "Conv s2 +\nC3k2 (L7-8)\nstride 32", "SPPF +\nC2PSA\n(L9-10)", ""]
    for x, t in zip(xs[:7], labels[:7]):
        box(x, 0.35, 1.15, 1.0, t, base)
    for i in range(6):
        arr(xs[i] + 1.15, 0.85, xs[i + 1], 0.85)
    box(2.72, 1.5, 1.11, 0.42, "DLRB k7", new, bold=True)
    box(4.17, 1.5, 1.11, 0.42, "DLRB k7", new, bold=True)
    arr(3.27, 1.35, 3.27, 1.5); arr(4.72, 1.35, 4.72, 1.5)
    ax.text(0.2, 0.08, "Backbone (YOLO11n, COCO-pretrained weights kept)", fontsize=9, style="italic")

    # neck
    box(7.05, 2.2, 1.3, 0.8, "Upsample +\nconcat C4\nC3k2 (L13)", base)
    box(4.15, 3.0, 1.5, 0.75, "Upsample +\nconcat C3\nC3k2 (L16)", base, fs=8)
    box(4.15, 3.9, 1.5, 0.45, "SDI + DLRB k7 -> P3", new, bold=True, fs=8)
    box(5.95, 4.75, 1.3, 0.75, "Conv s2 + concat\nC3k2 (L19) -> P4", base)
    box(7.6, 4.75, 1.3, 0.75, "Conv s2 + concat\nC3k2 (L22) -> P5", base)
    box(10.2, 3.2, 2.5, 1.6, "Decoupled Detect head\n(P3 / P4 / P5, DFL)\n\nTraining: NT-TAL\n(edge-tolerant assignment)", head, fs=9)
    arr(9.1, 1.35, 8.05, 2.2, rad=0.15)         # P5 (SPPF/C2PSA) to L13
    arr(6.75, 1.35, 7.35, 2.2, rad=-0.1)        # C4 to L13
    arr(7.05, 2.6, 5.65, 3.2, rad=0.05)         # L13 -> L16
    arr(4.72, 1.92, 4.85, 3.0, rad=0.0)         # C3 (after DLRB) to L16
    arr(4.9, 3.75, 4.9, 3.9)                    # L16 -> SDI+DLRB
    arr(3.27, 1.92, 4.15, 4.12, c="#d9480f", ls="--", rad=-0.3)  # C2 -> SDI
    ax.text(2.25, 3.05, "stride-4 detail\n(pixel-unshuffle,\nno P2 head)", color="#d9480f", fontsize=8.5)
    arr(5.4, 4.35, 6.1, 4.75)                   # P3 -> L19
    arr(7.25, 5.12, 7.6, 5.12)                  # L19 -> L22
    arr(5.65, 4.12, 10.2, 3.75)                 # P3 -> head
    arr(7.25, 4.85, 10.2, 4.25, rad=-0.05)      # P4 -> head
    arr(8.9, 5.12, 10.2, 4.65, rad=-0.1)        # P5 -> head
    ax.text(10.2, 2.65, "new blocks start as identity (zero-init);\n+2.1% params, +15% FLOPs vs YOLO11n",
            fontsize=8.5, color="#7a3b00")
    ax.add_patch(FancyBboxPatch((0.2, 4.7), 3.55, 0.8, boxstyle="round,pad=0.02", fc=new, ec="#333", lw=0.9))
    ax.text(0.3, 5.1, "DLRB:  y = x + PW( SiLU( DLRepConv_k(x) ) )\nDLRepConv folds into one depth-wise k x k conv",
            fontsize=8, va="center")
    fig.savefig(out / "lint_architecture.png", dpi=220, bbox_inches="tight")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    kernel_figure(out)
    arch_figure(out)
    print("wrote", out / "dlrep_reparam.png", "and", out / "lint_architecture.png")


if __name__ == "__main__":
    main()

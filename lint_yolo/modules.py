"""
LiNT-YOLO building blocks (Line-aware, Noise-Tolerant YOLO).

All inference-time additions are cheap and pretrained-compatible:

* DLRepConv  - Directional-Line Re-parameterised depth-wise convolution.
               Training: parallel depth-wise branches (k x k square, 3 x 3 local,
               1 x k horizontal, k x 1 vertical, and length-k diagonal and
               anti-diagonal line kernels), each with its own BatchNorm.
               Deployment: every branch is folded into ONE k x k depth-wise
               convolution with bias, so the deployed cost equals a plain
               depth-wise k x k convolution.
* DLRB       - Directional-Line Residual Block, x + PW(SiLU(DLRepConv(x))),
               zero-initialised so it is an exact identity when inserted into a
               pretrained network.
* SDI        - Space-to-Depth Detail Injection: the stride-4 feature is
               rearranged losslessly (pixel-unshuffle) to stride 8 and added to
               the P3 neck feature through a zero-initialised 1 x 1 projection.
               Gives the P3 head stride-4 detail without a P2 head.
* C3k2LiNT   - YOLO11 C3k2 with optional SDI and DLRB attached.  Instances are
               created by changing the class of an existing, already-loaded
               C3k2, so every pretrained parameter keeps its name and value.

DLRepConv subclasses Ultralytics' RepVGGDW and keeps an attribute called
``conv1`` until it is fused, so Ultralytics' own ``model.fuse()``,
``is_fused()``, validation and export re-parameterise it automatically.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.nn.modules.block import C3k2, RepVGGDW
from ultralytics.nn.modules.conv import Conv

BN_EPS, BN_MOMENTUM = 1e-3, 0.03  # Ultralytics defaults (initialize_weights)

ALL_BRANCHES = ("sq", "3", "h", "v", "d", "a")
BRANCH_PRESETS = {
    "lint": ALL_BRANCHES,        # proposed: square + local + 4 line orientations
    "acnet": ("sq", "h", "v"),   # asymmetric-convolution style (horizontal/vertical only)
    "plain": ("sq",),            # plain depth-wise k x k + BN (same deployed graph)
}


def _bn(c: int) -> nn.BatchNorm2d:
    return nn.BatchNorm2d(c, eps=BN_EPS, momentum=BN_MOMENTUM)


@torch.no_grad()
def _fold_bn(kernel: torch.Tensor, bn: nn.BatchNorm2d) -> tuple[torch.Tensor, torch.Tensor]:
    """Fold an eval-mode BatchNorm into the preceding (bias-free) conv kernel."""
    std = (bn.running_var + bn.eps).sqrt()
    t = (bn.weight / std).reshape(-1, 1, 1, 1)
    return kernel * t, bn.bias - bn.running_mean * bn.weight / std


def _pad_to(kernel: torch.Tensor, k: int) -> torch.Tensor:
    """Zero-pad a (C,1,kh,kw) kernel symmetrically to (C,1,k,k)."""
    kh, kw = kernel.shape[-2:]
    ph, pw = (k - kh) // 2, (k - kw) // 2
    return F.pad(kernel, [pw, k - kw - pw, ph, k - kh - ph])


class LineDW(nn.Module):
    """Depth-wise convolution whose k x k kernel is non-zero only on the main
    diagonal (anti=False) or the anti-diagonal (anti=True), followed by BN.
    Only k weights per channel are stored and learnt."""

    def __init__(self, c: int, k: int, anti: bool = False):
        super().__init__()
        self.c, self.k, self.anti = c, k, anti
        self.weight = nn.Parameter(torch.empty(c, 1, k))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))  # same rule as nn.Conv2d, fan_in = k
        self.bn = _bn(c)

    def kernel(self) -> torch.Tensor:
        kern = torch.diag_embed(self.weight)  # (c, 1, k, k), weights on the main diagonal
        return kern.flip(-1) if self.anti else kern

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(F.conv2d(x, self.kernel(), padding=self.k // 2, groups=self.c))


class DLRepConv(RepVGGDW):
    """Directional-Line Re-parameterised depth-wise k x k convolution.

    Args:
        c (int): channels (input = output).
        k (int): deployed kernel size (odd, >= 3).
        branches (tuple|str): subset of ("sq", "3", "h", "v", "d", "a") or a
            preset name ("lint", "acnet", "plain").
        act (bool): apply SiLU after the sum.
    """

    def __init__(self, c: int, k: int = 7, branches=("sq", "3", "h", "v", "d", "a"), act: bool = False):
        nn.Module.__init__(self)  # RepVGGDW.__init__ builds fixed 7x7/3x3 branches, which we replace
        if isinstance(branches, str):
            branches = BRANCH_PRESETS[branches]
        assert k % 2 == 1 and k >= 3, "kernel size must be odd and >= 3"
        assert "sq" in branches, "the square branch carries the deployed kernel"
        self.dim, self.k, self.branches = c, k, tuple(branches)
        self.act = nn.SiLU() if act else nn.Identity()
        self.conv = Conv(c, c, k, 1, None, g=c, act=False)  # square k x k (also the deployed conv)
        # `conv1` must exist while unfused: Ultralytics' is_fused() checks RepVGGDW.conv1
        self.conv1 = Conv(c, c, 3, 1, None, g=c, act=False) if "3" in branches else nn.Identity()
        self.conv_h = Conv(c, c, (1, k), 1, None, g=c, act=False) if "h" in branches else None
        self.conv_v = Conv(c, c, (k, 1), 1, None, g=c, act=False) if "v" in branches else None
        self.line_d = LineDW(c, k, anti=False) if "d" in branches else None
        self.line_a = LineDW(c, k, anti=True) if "a" in branches else None
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eps, m.momentum = BN_EPS, BN_MOMENTUM

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv(x)
        if isinstance(self.conv1, Conv):
            y = y + self.conv1(x)
        for m in (self.conv_h, self.conv_v, self.line_d, self.line_a):
            if m is not None:
                y = y + m(x)
        return self.act(y)

    def forward_fuse(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv(x))

    @torch.no_grad()
    def fused_kernel_bias(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the single (C,1,k,k) kernel and (C,) bias equivalent to all branches in eval mode."""
        k = self.k
        K, B = _fold_bn(self.conv.conv.weight, self.conv.bn)
        if isinstance(self.conv1, Conv):
            kk, bb = _fold_bn(self.conv1.conv.weight, self.conv1.bn)
            K, B = K + _pad_to(kk, k), B + bb
        for m in (self.conv_h, self.conv_v):
            if m is not None:
                kk, bb = _fold_bn(m.conv.weight, m.bn)
                K, B = K + _pad_to(kk, k), B + bb
        for m in (self.line_d, self.line_a):
            if m is not None:
                kk, bb = _fold_bn(m.kernel(), m.bn)
                K, B = K + kk, B + bb
        return K, B

    @torch.no_grad()
    def fuse(self):
        """Fold every branch into one depth-wise k x k convolution (called by Ultralytics' model.fuse())."""
        if not hasattr(self, "conv1"):
            return  # already fused
        K, B = self.fused_kernel_bias()
        conv = nn.Conv2d(self.dim, self.dim, self.k, 1, self.k // 2, groups=self.dim, bias=True).to(K.device)
        conv.weight.data.copy_(K)
        conv.bias.data.copy_(B)
        conv.requires_grad_(False)
        self.conv = conv
        for name in ("conv1", "conv_h", "conv_v", "line_d", "line_a"):
            if hasattr(self, name):
                delattr(self, name)
        self.forward = self.forward_fuse


class DLRB(nn.Module):
    """Directional-Line Residual Block: y = x + PW(SiLU(DLRepConv(x))).

    The BatchNorm scale of the point-wise projection is initialised to zero, so
    the block is an exact identity when inserted into a pretrained network and
    the detector starts training from the pretrained YOLO11 function.
    """

    def __init__(self, c: int, k: int = 7, branches="lint"):
        super().__init__()
        self.dw = DLRepConv(c, k, branches=branches, act=True)
        self.pw = Conv(c, c, 1, 1, act=False)
        self.pw.bn.eps, self.pw.bn.momentum = BN_EPS, BN_MOMENTUM
        nn.init.zeros_(self.pw.bn.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pw(self.dw(x))


class SDI(nn.Module):
    """Space-to-Depth Detail Injection.

    x_lo: stride-s feature (B, c_lo, H, W) that receives the detail.
    x_hi: stride-s/2 feature (B, c_hi, 2H, 2W) that supplies it.
    out = x_lo + PW(pixel_unshuffle(x_hi, 2)), with PW zero-initialised.
    Pixel-unshuffle is lossless (no strided sampling), so thin structures that a
    stride-2 convolution can skip over are kept.
    """

    def __init__(self, c_hi: int, c_lo: int):
        super().__init__()
        self.proj = Conv(4 * c_hi, c_lo, 1, 1, act=False)
        self.proj.bn.eps, self.proj.bn.momentum = BN_EPS, BN_MOMENTUM
        nn.init.zeros_(self.proj.bn.weight)

    def forward(self, x_lo: torch.Tensor, x_hi: torch.Tensor) -> torch.Tensor:
        return x_lo + self.proj(F.pixel_unshuffle(x_hi, 2))


class C3k2LiNT(C3k2):
    """C3k2 with optional SDI (expects [x, x_hi] as input) and an optional DLRB on its output.

    Never constructed directly: ``upgrade_c3k2`` re-classes an existing C3k2 so its
    pretrained parameters keep their names (``model.<i>.cv1.conv.weight`` ...).
    """

    def forward(self, x):
        hi = None
        if isinstance(x, (list, tuple)):
            x, hi = x
        y = super().forward(x)
        if getattr(self, "sdi", None) is not None and hi is not None:
            y = self.sdi(y, hi)
        if getattr(self, "dlrb", None) is not None:
            y = self.dlrb(y)
        return y


def c3k2_out_channels(m: C3k2) -> int:
    return m.cv2.conv.out_channels


def upgrade_c3k2(m: C3k2, dlrb_k: int | None = 7, branches="lint", sdi_c_hi: int | None = None) -> C3k2LiNT:
    """Attach a DLRB (and optionally an SDI input) to an existing C3k2 in place."""
    assert isinstance(m, C3k2), f"expected C3k2, got {type(m).__name__}"
    c = c3k2_out_channels(m)
    m.__class__ = C3k2LiNT
    dev = next(m.parameters()).device
    m.dlrb = DLRB(c, dlrb_k, branches).to(dev) if dlrb_k else None
    m.sdi = SDI(sdi_c_hi, c).to(dev) if sdi_c_hi else None
    return m

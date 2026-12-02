"""
Build LiNT-YOLO variants on top of a (pretrained) Ultralytics YOLO11 model.

The base network is built from the standard YOLO11 YAML and the COCO weights
are loaded *before* anything is added.  Additions are attached to existing
layers (their parameter names do not change) and start as exact identities,
so at step 0 every variant computes the same function as the pretrained
YOLO11 - only the new parameters are untrained.

Layer indices refer to the standard ``yolo11.yaml`` topology (all scales):
    2  backbone C3k2, stride 4  (C2)
    4  backbone C3k2, stride 8  (C3)  -> neck
    6  backbone C3k2, stride 16 (C4)  -> neck
    16 neck C3k2, stride 8  -> P3 detection head
    19 neck C3k2, stride 16 -> P4 detection head
"""
from __future__ import annotations

import copy
import json
import os

import torch
from ultralytics.nn.tasks import DetectionModel

from .assign import LiNTAssigner
from .modules import C3k2, c3k2_out_channels, upgrade_c3k2

ENV_KEY = "LINT_CFG"

# --------------------------------------------------------------------------- #
# Architecture presets (dlrb: {layer index: kernel}, sdi: {"src": i, "dst": j})
# --------------------------------------------------------------------------- #
ARCH_PRESETS = {
    "yolo11": {},                                                         # baseline
    "dlrb": {"dlrb": {2: 7, 4: 7, 16: 7}, "branches": "lint"},            # + directional blocks
    "dlrb_plain": {"dlrb": {2: 7, 4: 7, 16: 7}, "branches": "plain"},     # same deployed graph, no re-param
    "dlrb_acnet": {"dlrb": {2: 7, 4: 7, 16: 7}, "branches": "acnet"},     # horizontal/vertical branches only
    "sdi": {"sdi": {"src": 2, "dst": 16}},                                # + detail injection only
    "lint": {"dlrb": {2: 7, 4: 7, 16: 7}, "branches": "lint", "sdi": {"src": 2, "dst": 16}},
    "lint_plus": {"dlrb": {2: 7, 4: 7, 6: 5, 16: 7, 19: 5}, "branches": "lint", "sdi": {"src": 2, "dst": 16}},
}

ASSIGN_DEFAULTS = {"mode": "tal", "tau_s": 0.05, "tau_l": 0.20, "m0": 2.0, "nwd_c": 64.0, "inner_ratio": 1.2,
                   "nc_rho": 0.046, "nc_s0": 1.0, "nc_gamma": 0.10, "nc_power": 1.0, "topk": 10}


def make_cfg(arch: str = "lint", assign: str = "ntta", **assign_kw) -> dict:
    """Full LiNT configuration dict (architecture preset + assigner settings).

    Knowledge distillation and class weighting use Ultralytics' own train() arguments
    (`distill_model=<teacher.pt>`, `dis=<weight>`, `cls_pw=<0..1>`, Ultralytics >= 8.4), which wrap this model
    and call its criterion, so they combine with every architecture and assigner here."""
    if arch not in ARCH_PRESETS:
        raise ValueError(f"unknown arch '{arch}', choose from {list(ARCH_PRESETS)}")
    a = dict(ASSIGN_DEFAULTS, mode=assign)
    a.update({k: v for k, v in assign_kw.items() if v is not None})
    return {"arch": arch, **copy.deepcopy(ARCH_PRESETS[arch]), "assign": a}


def cfg_from_env() -> dict | None:
    s = os.environ.get(ENV_KEY)
    if not s:
        return None
    cfg = json.loads(s)
    for key in ("dlrb",):  # JSON turns int keys into strings
        if key in cfg:
            cfg[key] = {int(k): v for k, v in cfg[key].items()}
    return cfg


class LiNTDetectionModel(DetectionModel):
    """DetectionModel whose criterion uses the configurable LiNT assigner."""

    def init_criterion(self):
        from ultralytics.utils import LOGGER
        from ultralytics.utils.loss import v8DetectionLoss

        a = dict(ASSIGN_DEFAULTS, **(getattr(self, "lint_cfg", {}) or {}).get("assign", {}))
        if getattr(self.model[-1], "one2one_cv2", None) is not None:  # end-to-end head (e.g. YOLO26)
            if a["mode"] != "tal":
                LOGGER.warning(f"LiNT: assigner mode '{a['mode']}' is not implemented for end-to-end heads; "
                               "using the model's default loss")
            return super().init_criterion()
        loss = v8DetectionLoss(self, tal_topk=int(a["topk"]))
        old = loss.assigner
        # pass only the arguments this Ultralytics version's TaskAlignedAssigner accepts (8.3.x vs 8.4.x)
        import inspect

        from ultralytics.utils.tal import TaskAlignedAssigner

        accepted = inspect.signature(TaskAlignedAssigner.__init__).parameters
        base_kw = {k: getattr(old, k) for k in ("topk", "num_classes", "alpha", "beta", "eps", "stride", "topk2")
                   if k in accepted and hasattr(old, k)}
        loss.assigner = LiNTAssigner(mode=a["mode"], tau_s=a["tau_s"], tau_l=a["tau_l"], m0=a["m0"],
                                     nwd_c=a["nwd_c"], inner_ratio=a["inner_ratio"], nc_rho=a["nc_rho"],
                                     nc_s0=a["nc_s0"], nc_gamma=a["nc_gamma"], nc_power=a["nc_power"], **base_kw)
        return loss


def upgrade_model(model: DetectionModel, cfg: dict | None) -> DetectionModel:
    """Attach the configured LiNT components to a built (and usually pretrained) YOLO11 model, in place."""
    cfg = cfg or make_cfg("yolo11", "tal")
    layers = model.model
    dlrb = {int(k): v for k, v in (cfg.get("dlrb") or {}).items()}
    sdi = cfg.get("sdi") or {}
    targets = set(dlrb) | ({int(sdi["dst"])} if sdi else set())
    for i in sorted(targets):
        m = layers[i]
        if not isinstance(m, C3k2):
            raise TypeError(f"layer {i} is {type(m).__name__}, expected C3k2 (is the base a YOLO11 model?)")
        c_hi = None
        if sdi and i == int(sdi["dst"]):
            src = int(sdi["src"])
            c_hi = c3k2_out_channels(layers[src])
            if m.f != -1:
                raise ValueError(f"SDI target layer {i} must take its input from the previous layer")
            m.f = [-1, src]
            if src not in model.save:
                model.save = sorted(set(model.save) | {src})
        upgrade_c3k2(m, dlrb_k=dlrb.get(i), branches=cfg.get("branches", "lint"), sdi_c_hi=c_hi)
    model.__class__ = LiNTDetectionModel
    model.lint_cfg = copy.deepcopy(cfg)
    model.criterion = None  # rebuilt lazily with the new assigner
    return model


def build(arch: str = "lint", weights: str | None = "yolo11n.pt", base_yaml: str = "yolo11n.yaml", nc: int = 4,
          assign: str = "ntta", verbose: bool = False, **assign_kw) -> LiNTDetectionModel:
    """Stand-alone builder (inspection, tests, benchmarks).  Training uses LiNTTrainer instead."""
    model = DetectionModel(base_yaml, nc=nc, verbose=verbose)
    if weights:
        try:
            from ultralytics.nn.tasks import load_checkpoint  # Ultralytics >= 8.4
        except ImportError:
            from ultralytics.nn.tasks import attempt_load_one_weight as load_checkpoint  # 8.3.x

        w, _ = load_checkpoint(weights)
        model.load(w, verbose=verbose)
    return upgrade_model(model, make_cfg(arch, assign, **assign_kw))

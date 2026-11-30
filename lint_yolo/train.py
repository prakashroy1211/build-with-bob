"""
Ultralytics trainer that builds LiNT-YOLO variants.

Usage (Python):
    import json, os
    from ultralytics import YOLO
    from lint_yolo.model import make_cfg, ENV_KEY
    from lint_yolo.train import LiNTTrainer
    os.environ[ENV_KEY] = json.dumps(make_cfg("lint", "ntta"))
    YOLO("yolo11n.pt").train(trainer=LiNTTrainer, data="data.yaml", epochs=150, imgsz=640, seed=0)

The configuration travels in an environment variable (not a train() argument)
because Ultralytics rejects unknown arguments, and because multi-GPU (DDP)
training re-imports the trainer in child processes, which inherit the
environment.  Make sure the folder containing ``lint_yolo`` is on PYTHONPATH.
"""
from __future__ import annotations

from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils import LOGGER

from .model import cfg_from_env, make_cfg, upgrade_model


class LiNTTrainer(DetectionTrainer):
    """DetectionTrainer that upgrades the (pretrained) YOLO11 model with LiNT components."""

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)  # YOLO11 + pretrained weights
        lint_cfg = cfg_from_env() or make_cfg("yolo11", "tal")
        model = upgrade_model(model, lint_cfg)
        n_new = sum(p.numel() for n, p in model.named_parameters() if ".dlrb." in n or ".sdi." in n)
        LOGGER.info(f"LiNT config: {lint_cfg} | new parameters: {n_new:,}")
        return model

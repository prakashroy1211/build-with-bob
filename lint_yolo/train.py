"""
Ultralytics trainer that builds LiNT-YOLO variants.

Usage (Python):
    import json, os
    from ultralytics import YOLO
    from lint_yolo.model import make_cfg, ENV_KEY
    from lint_yolo.train import LiNTTrainer
    os.environ[ENV_KEY] = json.dumps(make_cfg("lint", "tal"))
    YOLO("yolo11n.pt").train(trainer=LiNTTrainer, data="data.yaml", epochs=150, imgsz=640, seed=0)

The configuration travels in an environment variable (not a train() argument)
because Ultralytics rejects unknown arguments, and because multi-GPU (DDP)
training re-imports the trainer in child processes, which inherit the
environment.  Make sure the folder containing ``lint_yolo`` is on PYTHONPATH.

Optional: set LINT_HF_REPO_ID (and HF_TOKEN) to upload last.pt / best.pt to a
Hugging Face model repo after every save, so a Kaggle session that times out
loses nothing.  Upload failures only log a warning; training continues.
"""
from __future__ import annotations

import os
import time

from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils import LOGGER, RANK

from .model import cfg_from_env, make_cfg, upgrade_model


class LiNTTrainer(DetectionTrainer):
    """DetectionTrainer that upgrades the (pretrained) YOLO11 model with LiNT components."""

    def get_model(self, cfg=None, weights=None, verbose=True):
        # Build the plain YOLO11 graph, add the LiNT blocks, THEN load weights. Loading after the upgrade means a
        # LiNT checkpoint (resume, or a model pretrained on other road-damage data) also restores its DLRB/SDI
        # weights; a COCO checkpoint simply leaves the new blocks at their identity initialisation.
        model = super().get_model(cfg=cfg, weights=None, verbose=verbose)
        lint_cfg = cfg_from_env() or make_cfg("yolo11", "tal")
        model = upgrade_model(model, lint_cfg)
        if weights is not None:
            model.load(weights, verbose=verbose)
        n_new = sum(p.numel() for n, p in model.named_parameters() if ".dlrb." in n or ".sdi." in n)
        LOGGER.info(f"LiNT config: {lint_cfg} | new parameters: {n_new:,}")
        return model

    def save_model(self):
        saved = super().save_model()
        repo_id = os.environ.get("LINT_HF_REPO_ID")
        if not repo_id or RANK not in {-1, 0}:
            return saved
        try:
            from huggingface_hub import HfApi

            api = HfApi(token=os.environ.get("HF_TOKEN"))
            files = [self.last] + ([self.best] if self.best_fitness == self.fitness and self.best.exists() else [])
            for f in files:
                for attempt in range(3):
                    try:
                        api.upload_file(path_or_fileobj=str(f), repo_id=repo_id, repo_type="model",
                                        path_in_repo=f"{self.save_dir.parent.name}/{self.save_dir.name}/weights/{f.name}",
                                        commit_message=f"{self.save_dir.name}: {f.name} epoch {self.epoch}")
                        break
                    except Exception as e:  # network hiccup: retry, then give up quietly
                        if attempt == 2:
                            raise
                        LOGGER.warning(f"HF upload retry {attempt + 1}/3 for {f.name}: {e}")
                        time.sleep(2 ** (attempt + 1))
        except Exception as e:
            LOGGER.warning(f"Checkpoint upload to {repo_id} failed ({e}); local checkpoints are unaffected.")
        return saved

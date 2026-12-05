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

Optional: set LINT_HF_REPO_ID (and HF_TOKEN) to back up last.pt / best.pt to a
Hugging Face model repo, so a Kaggle session that times out loses at most
LINT_HF_EVERY_MIN minutes of training (default 20).  Both files go in one commit,
at most once per interval and always at the end of training (with longer retries).
Uploading every epoch hit the Hub's commit rate limit (HTTP 429) and filled the
account's storage, because every uploaded version stays in the repo history.
Upload failures only log a warning; training continues.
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
        final = bool(getattr(self, "stop", False))  # Ultralytics sets `stop` before the last save (end or early stop)
        if not final and time.time() - getattr(self, "_hf_last_upload", 0.0) < upload_interval_s():
            return saved
        try:
            from huggingface_hub import CommitOperationAdd, HfApi

            api = HfApi(token=os.environ.get("HF_TOKEN"))
            prefix = f"{self.save_dir.parent.name}/{self.save_dir.name}/weights"
            ops = [CommitOperationAdd(path_in_repo=f"{prefix}/{f.name}", path_or_fileobj=str(f))
                   for f in (self.last, self.best) if f.exists()]
            tries = 5 if final else 2
            for attempt in range(tries):
                try:
                    api.create_commit(repo_id=repo_id, repo_type="model", operations=ops,
                                      commit_message=f"{self.save_dir.name}: epoch {self.epoch + 1}"
                                                     + (" (final)" if final else ""))
                    self._hf_last_upload = time.time()
                    break
                except Exception as e:  # rate limit or network hiccup: wait, retry, then give up quietly
                    if attempt == tries - 1:
                        raise
                    wait = (60 if final else 5) * 2 ** attempt
                    LOGGER.warning(f"HF upload retry {attempt + 1}/{tries - 1} in {wait}s: {e}")
                    time.sleep(wait)
        except Exception as e:
            self._hf_last_upload = time.time()  # do not retry on every following epoch
            LOGGER.warning(f"Checkpoint upload to {repo_id} failed ({e}); local checkpoints are unaffected.")
        return saved


def upload_interval_s() -> float:
    """Seconds between checkpoint backups (env LINT_HF_EVERY_MIN, default 20 minutes)."""
    try:
        return max(0.0, float(os.environ.get("LINT_HF_EVERY_MIN", "20"))) * 60
    except ValueError:
        return 20 * 60

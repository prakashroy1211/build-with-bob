#!/usr/bin/env python3
"""Train one RF-DETR run on several GPUs at once (data-parallel). Started by hydra_detr.rf_train_ddp:

    python hydra_rf_worker.py <run folder>/ddp_job.json

The job file holds the run name, its settings (hydra_detr.rf_train_run's cfg, with "gpus"), the session deadline and
the Hugging Face repo. The Hugging Face token comes from the HF_TOKEN environment variable, never from the file.

This process trains on GPU 0, saves the run's files and uploads them. PyTorch Lightning starts one more copy of this
script for each extra GPU (LOCAL_RANK = 1, 2, ...); those copies only train. Exit codes: 0 = finished (or an extra
copy ending), 3 = stopped for the session limit (the checkpoint is already uploaded), 130 = stopped by hand, other =
failed (the notebook then uploads the last finished epoch itself).
"""
import ctypes
import json
import os
import signal
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import hydra_detr as hd   # noqa: E402
import yolo_compare as yc   # noqa: E402

# harmless with several GPUs, but printed for every metric of every epoch: RF-DETR's validation metrics are computed
# on the boxes gathered from all GPUs (the same on each), and DDP's unused-parameter search is RF-DETR's own choice
warnings.filterwarnings("ignore", message=r".*sync_dist=True.*")
warnings.filterwarnings("ignore", message=r".*find_unused_parameters=True.*")


def _die_with_parent():
    """Linux: end this process when its parent ends (the notebook kernel for GPU 0's process, GPU 0's process for the
    others), so no training process is left behind on a GPU after a kernel restart."""
    try:
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGKILL)   # PR_SET_PDEATHSIG
    except Exception:
        return
    want = os.environ.get("HYDRA_PARENT_PID") if hd.local_rank() == 0 else None
    if os.getppid() == 1 or (want and str(os.getppid()) != want):
        os._exit(0)


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print(__doc__)
        return 2
    _die_with_parent()
    job = json.loads(Path(argv[0]).read_text())
    rank = hd.local_rank()
    from huggingface_hub import HfApi
    sync = yc.HubSync(HfApi(token=os.environ.get("HF_TOKEN")), job["repo"], Path(job["work"]),
                      every_min=float(job["sync_minutes"]), repo_type=job.get("repo_type", "model"))
    try:
        hd.rf_train_run(job["run"], job["cfg"], sync, deadline=job.get("deadline"))
        sync.wait()
        return 0
    except yc.SessionLimit as ex:
        if rank == 0:
            sync.wait()
            print(ex, flush=True)
        return 0 if rank else hd.EXIT_STOP
    except KeyboardInterrupt:
        # an extra copy must end with 0: Lightning ends the whole run when an extra copy fails
        return 0 if rank else hd.EXIT_INTERRUPTED


if __name__ == "__main__":
    sys.exit(main())

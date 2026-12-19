#!/usr/bin/env python3
"""Train one KITE run (or a plain / Ultralytics-distilled baseline) outside the notebook's own process. Started by
kite_yolo.launch:

    python kite_worker.py --launch <run folder>/kite_job.json

With one GPU this process trains. With several it becomes torchrun (`python -m torch.distributed.run
--nproc_per_node N ... kite_worker.py <job>`), which starts one copy of this script per GPU; Ultralytics then trains
data-parallel (each GPU takes part of every batch, the gradients are averaged). The job file holds the run name, its
settings, the distillation setting, the session deadline and the Hugging Face repo; the Hugging Face token comes from
the HF_TOKEN environment variable, never from the file.

Only the first process (RANK 0, or the single one) writes and uploads. It writes worker_status.json in the run
folder: {"state": "finished"} or {"state": "session_limit", "epoch": n} (the checkpoint is then already uploaded).
Every process ends when its parent ends, so no training is left running on a GPU after the notebook stops.
"""
import ctypes
import json
import os
import signal
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def _die_with_parent(want=None):
    """Linux: end this process when its parent ends; leave at once if the parent is already gone (or is not the
    expected one)."""
    try:
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGKILL)   # PR_SET_PDEATHSIG
    except Exception:
        return
    if os.getppid() == 1 or (want and str(os.getppid()) != str(want)):
        os._exit(0)


def train(job) -> int:
    import kite_yolo as ky
    import yolo_compare as yc
    rank = int(os.environ.get("RANK", -1))
    main = rank in (-1, 0)
    run_dir = Path(job["cfg"]["runs"]) / job["run"]
    sync = None
    if main:
        from huggingface_hub import HfApi
        sync = yc.HubSync(HfApi(token=os.environ.get("HF_TOKEN")), job["repo"], Path(job["work"]),
                          every_min=float(job["sync_minutes"]), repo_type=job.get("repo_type", "model"))
    try:
        res = ky.train_run(job["run"], job["spec"], job["cfg"], sync, deadline=job.get("deadline"), kd=job.get("kd"))
    except KeyboardInterrupt:
        return 130 if main else 0
    if main:
        sync.wait()
        (run_dir / "worker_status.json").write_text(json.dumps(res))
        if res.get("state") == "session_limit":
            print(f"{job['run']}: stopped after epoch {res.get('epoch')} to stay inside the session limit", flush=True)
    return 0


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "--launch" and len(argv) == 2:
        _die_with_parent(os.environ.get("KITE_PARENT_PID"))
        job = json.loads(Path(argv[1]).read_text())
        gpus = int(job.get("gpus") or 1)
        if gpus <= 1:
            return train(job)
        import kite_yolo as ky
        port = ky.free_port()
        os.environ.setdefault("OMP_NUM_THREADS", "2")
        cmd = [sys.executable, "-u", "-m", "torch.distributed.run", "--nnodes", "1", "--nproc_per_node", str(gpus),
               "--master_addr", "127.0.0.1", "--master_port", str(port), os.path.abspath(sys.argv[0]), argv[1]]
        print(f"{job['run']}: training on {gpus} GPUs at once (torchrun, port {port})", flush=True)
        os.execv(sys.executable, cmd)   # torchrun keeps the parent-death signal: it ends with the notebook
    if len(argv) == 1:
        _die_with_parent()
        return train(json.loads(Path(argv[0]).read_text()))
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())

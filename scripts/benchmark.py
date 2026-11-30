#!/usr/bin/env python3
"""
Deployment benchmark: fused parameters, GFLOPs, and latency (PyTorch and ONNX
Runtime) for trained checkpoints or for untrained architecture presets.

    # trained checkpoints (recommended for the paper; run on the target device)
    python scripts/benchmark.py --weights runs_lint/yolo11__tal__s0__640/weights/best.pt \
                                          runs_lint/lint__ntta__s0__640/weights/best.pt --device 0 --half
    # architecture presets only (no training needed)
    python scripts/benchmark.py --arch yolo11 lint --base-weights yolo11n.pt --device cpu

Latency is the median over --runs forward passes at batch 1 after warm-up,
model only (no pre/post-processing), which is how most detector papers report
it; also report the device, precision and image size next to the numbers.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def time_torch(model, x, runs, sync):
    import torch

    with torch.no_grad():
        for _ in range(max(10, runs // 5)):
            model(x)
        sync()
        ts = []
        for _ in range(runs):
            t = time.perf_counter()
            model(x)
            sync()
            ts.append((time.perf_counter() - t) * 1000)
    return statistics.median(ts)


def time_onnx(model, imgsz, runs):
    import numpy as np
    import onnxruntime as ort
    import torch

    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "m.onnx")
        torch.onnx.export(model.float().cpu(), torch.zeros(1, 3, imgsz, imgsz), f, opset_version=17,
                          input_names=["images"], output_names=["output0"], dynamo=False)
        so = ort.SessionOptions()
        sess = ort.InferenceSession(f, so, providers=["CPUExecutionProvider"])
        x = np.random.rand(1, 3, imgsz, imgsz).astype(np.float32)
        for _ in range(10):
            sess.run(None, {"images": x})
        ts = []
        for _ in range(runs):
            t = time.perf_counter()
            sess.run(None, {"images": x})
            ts.append((time.perf_counter() - t) * 1000)
    return statistics.median(ts)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", nargs="*", default=[])
    ap.add_argument("--arch", nargs="*", default=[])
    ap.add_argument("--base-weights", default="yolo11n.pt")
    ap.add_argument("--base-yaml", default="yolo11n.yaml")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--half", action="store_true")
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--onnx", action="store_true", help="also time ONNX Runtime on CPU")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    import torch
    from ultralytics import YOLO
    from ultralytics.utils.torch_utils import get_flops

    from lint_yolo.model import build

    dev = torch.device("cpu" if a.device == "cpu" else f"cuda:{a.device}")
    sync = (lambda: torch.cuda.synchronize(dev)) if dev.type == "cuda" else (lambda: None)
    items = [(Path(w).parent.parent.name or w, lambda w=w: YOLO(w).model) for w in a.weights]
    items += [(f"preset:{arch}", lambda arch=arch: build(arch, a.base_weights, a.base_yaml)) for arch in a.arch]
    rows = []
    for name, get in items:
        m = get().float().eval().fuse(verbose=False)
        params = sum(p.numel() for p in m.parameters())
        flops = get_flops(m, a.imgsz)
        m = m.to(dev)
        x = torch.rand(1, 3, a.imgsz, a.imgsz, device=dev)
        if a.half and dev.type == "cuda":
            m, x = m.half(), x.half()
        ms = time_torch(m, x, a.runs, sync)
        row = {"model": name, "params_M": round(params / 1e6, 3), "GFLOPs": round(flops, 2),
               "latency_ms": round(ms, 2), "fps": round(1000 / ms, 1), "device": str(dev),
               "precision": "fp16" if (a.half and dev.type == "cuda") else "fp32", "imgsz": a.imgsz}
        if a.onnx:
            row["onnx_cpu_ms"] = round(time_onnx(m, a.imgsz, max(20, a.runs // 5)), 2)
        rows.append(row)
        print(json.dumps(row))
    if a.out:
        Path(a.out).write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()

# analysis/efficiency.py
"""
E2: Model efficiency analysis.
Reports:
  - Parameter count
  - FLOPs (using thop)
  - Inference latency (ms / image)
Usage:
  python analysis/efficiency.py --ckpt runs/core1/best.pth
"""
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import argparse
from pathlib import Path
import time

import torch

from mobilevit_model import create_mobilevit
from dataset import get_cifar10, get_cifar100


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--runs", type=int, default=50,
                   help="Number of forward passes to average latency.")
    return p.parse_args()


def main():
    args = parse_args()
    ckpt_path = Path(args.ckpt)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    cfg = ckpt["cfg"]

    if cfg["dataset"] == "cifar10":
        num_classes = 10
    else:
        num_classes = 100

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = create_mobilevit(
        num_classes=num_classes,
        pretrained=False,
        linear_probe=cfg.get("linear_probe", False),
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    # 参数量
    params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {params/1e6:.2f} M")

    # FLOPs
    try:
        from thop import profile
        dummy = torch.randn(1, 3, 32, 32).to(device)
        flops, _ = profile(model, inputs=(dummy,), verbose=False)
        print(f"FLOPs (1x3x32x32): {flops/1e6:.2f} MFLOPs")
    except Exception as e:
        print("Could not compute FLOPs, install thop if needed:")
        print("  pip install thop")
        print("Error:", e)

    # 推理时间
    dummy = torch.randn(1, 3, 32, 32).to(device)
    # warm-up
    for _ in range(10):
        _ = model(dummy)

    torch.cuda.synchronize() if device == "cuda" else None
    start = time.time()
    for _ in range(args.runs):
        _ = model(dummy)
    torch.cuda.synchronize() if device == "cuda" else None
    end = time.time()

    avg_ms = (end - start) / args.runs * 1000.0
    print(f"Average latency: {avg_ms:.3f} ms / image over {args.runs} runs")


if __name__ == "__main__":
    main()

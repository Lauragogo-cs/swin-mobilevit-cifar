# analysis/noise_test.py
"""
E7: Noise robustness test.
Evaluate model accuracy under different levels of Gaussian noise.
Usage:
  python analysis/noise_test.py --ckpt runs/core1/best.pth
"""
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from mobilevit_model import create_mobilevit
from dataset import get_cifar10, get_cifar100


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--batch_size", type=int, default=256)
    # noise std list in [0, 1] (after normalization)
    p.add_argument("--std_list", type=float, nargs="+",
                   default=[0.0, 0.05, 0.1, 0.2, 0.3])
    return p.parse_args()


@torch.no_grad()
def main():
    args = parse_args()
    ckpt_path = Path(args.ckpt)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    cfg = ckpt["cfg"]
    dataset_name = cfg["dataset"]

    if dataset_name == "cifar10":
        _, testset = get_cifar10(augmentation="weak", few_shot=0)
        num_classes = 10
    elif dataset_name == "cifar100":
        _, testset = get_cifar100(augmentation="strong")
        num_classes = 100
    else:
        raise ValueError(f"Unknown dataset {dataset_name}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = create_mobilevit(
        num_classes=num_classes,
        pretrained=False,
        linear_probe=cfg.get("linear_probe", False),
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    results = {}

    for std in args.std_list:
        loader = DataLoader(testset, batch_size=args.batch_size,
                            shuffle=False, num_workers=4)

        correct = 0
        total = 0

        for images, targets in loader:
            images, targets = images.to(device), targets.to(device)

            if std > 0:
                noise = torch.randn_like(images) * std
                images = images + noise
                images = torch.clamp(images, -5.0, 5.0)  # 避免数值爆炸

            outputs = model(images)
            preds = outputs.argmax(dim=1)
            correct += (preds == targets).sum().item()
            total += targets.size(0)

        acc = correct / total * 100.0
        results[std] = acc
        print(f"Noise std={std:.2f} -> Acc={acc:.2f}%")

    out_path = ckpt_path.parent / "noise_results.txt"
    with open(out_path, "w") as f:
        for std, acc in results.items():
            f.write(f"std={std:.2f}, acc={acc:.2f}\n")

    print(f"Saved noise robustness results to {out_path}")


if __name__ == "__main__":
    main()

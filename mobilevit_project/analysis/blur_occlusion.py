# analysis/blur_occlusion.py
"""
E8: Blur and occlusion robustness.
Tests accuracy under Gaussian blur and random square occlusion.
Usage:
  python analysis/blur_occlusion.py --ckpt runs/core1/best.pth
"""
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import argparse
from pathlib import Path
import random

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision.transforms.functional as TF

from mobilevit_model import create_mobilevit
from dataset import get_cifar10, get_cifar100


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--blur_sigmas", type=float, nargs="+",
                   default=[0.0, 0.5, 1.0, 2.0])
    p.add_argument("--occ_sizes", type=int, nargs="+",
                   default=[0, 8, 16])
    return p.parse_args()


def random_occlude(img, size):
    # img: Tensor [C,H,W]
    if size <= 0:
        return img
    _, H, W = img.shape
    size = min(size, H, W)
    x = random.randint(0, W - size)
    y = random.randint(0, H - size)
    img[:, y:y+size, x:x+size] = 0.0
    return img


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

    for sigma in args.blur_sigmas:
        for occ in args.occ_sizes:
            loader = DataLoader(testset, batch_size=args.batch_size,
                                shuffle=False, num_workers=4)
            correct = 0
            total = 0

            for images, targets in loader:
                images, targets = images.to(device), targets.to(device)

                # blur
                if sigma > 0:
                    images = TF.gaussian_blur(images, kernel_size=3, sigma=sigma)

                # occlusion
                if occ > 0:
                    for i in range(images.size(0)):
                        images[i] = random_occlude(images[i], occ)

                outputs = model(images)
                preds = outputs.argmax(dim=1)
                correct += (preds == targets).sum().item()
                total += targets.size(0)

            acc = correct / total * 100.0
            key = f"sigma={sigma}_occ={occ}"
            results[key] = acc
            print(f"{key} -> Acc={acc:.2f}%")

    out_path = ckpt_path.parent / "blur_occlusion_results.txt"
    with open(out_path, "w") as f:
        for k, v in results.items():
            f.write(f"{k}, acc={v:.2f}\n")

    print(f"Saved blur/occlusion robustness results to {out_path}")


if __name__ == "__main__":
    main()

# analysis/metrics.py
"""
E1: Additional metrics on a saved checkpoint.
Computes:
  - Top-1 accuracy
  - Top-5 accuracy
  - Macro F1-score
Usage:
  python analysis/metrics.py --ckpt runs/core1/best.pth
"""
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
# analysis/metrics.py
import sys
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(ROOT)

import argparse
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score

from mobilevit_model import create_mobilevit
from dataset import get_cifar10, get_cifar100



def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, required=True,
                   help="Path to checkpoint, e.g., runs/core1/best.pth")
    p.add_argument("--batch_size", type=int, default=256)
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

    loader = DataLoader(testset, batch_size=args.batch_size,
                        shuffle=False, num_workers=4)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = create_mobilevit(
        num_classes=num_classes,
        pretrained=False,
        linear_probe=cfg.get("linear_probe", False)
    ).to(device)

    model.load_state_dict(ckpt["model"])
    model.eval()

    all_preds = []
    all_targets = []
    correct_top1 = 0
    correct_top5 = 0
    total = 0

    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)

        outputs = model(images)
        probs = F.softmax(outputs, dim=1)
        top1 = probs.argmax(dim=1)

        # Top-1
        correct_top1 += (top1 == targets).sum().item()

        # Top-5
        top5 = probs.topk(5, dim=1).indices
        correct_top5 += sum(
            1 for i in range(targets.size(0))
            if targets[i].item() in top5[i].tolist()
        )

        total += targets.size(0)
        all_preds.extend(top1.cpu().tolist())
        all_targets.extend(targets.cpu().tolist())

    top1_acc = correct_top1 / total * 100.0
    top5_acc = correct_top5 / total * 100.0
    macro_f1 = f1_score(all_targets, all_preds, average="macro")

    print(f"Checkpoint: {ckpt_path}")
    print(f"Top-1 accuracy: {top1_acc:.2f}%")
    print(f"Top-5 accuracy: {top5_acc:.2f}%")
    print(f"Macro F1-score: {macro_f1:.4f}")


if __name__ == "__main__":
    main()

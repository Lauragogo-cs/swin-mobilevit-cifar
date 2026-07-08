# eval.py
import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from mobilevit_model import create_mobilevit
from dataset import get_cifar10, get_cifar100


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True,
                        help="Path to checkpoint, e.g. runs/core1/best.pth")
    return parser.parse_args()


@torch.no_grad()
def evaluate_model(ckpt_path: Path):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    cfg = ckpt["cfg"]
    dataset = cfg["dataset"]
    augmentation = cfg.get("augmentation", "weak")
    few_shot = cfg.get("few_shot", 0)

    if dataset == "cifar10":
        trainset, testset = get_cifar10(augmentation, few_shot)
        num_classes = 10
    else:
        trainset, testset = get_cifar100(augmentation)
        num_classes = 100

    test_loader = DataLoader(testset, batch_size=256, shuffle=False, num_workers=4)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = create_mobilevit(
        num_classes=num_classes,
        pretrained=False,          # load from ckpt, 不用 timm 权重
        linear_probe=cfg.get("linear_probe", False),
    ).to(device)

    model.load_state_dict(ckpt["model"])
    model.eval()

    correct = 0
    total = 0
    for images, targets in test_loader:
        images, targets = images.to(device), targets.to(device)
        outputs = model(images)
        _, preds = outputs.max(1)
        correct += preds.eq(targets).sum().item()
        total += targets.size(0)

    acc = correct / total * 100.0
    print(f"Accuracy of {ckpt_path} = {acc:.2f}% (best_acc saved = {ckpt.get('best_acc', 0.0):.2f}%)")


if __name__ == "__main__":
    args = parse_args()
    evaluate_model(Path(args.ckpt))

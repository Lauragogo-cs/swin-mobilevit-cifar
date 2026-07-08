# train.py
import argparse
import os
from pathlib import Path
import json

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import yaml
from timm.data import Mixup

from mobilevit_model import create_mobilevit
from dataset import get_cifar10, get_cifar100


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default="configs/core1.yaml",
        help="Path to config yaml file.",
    )
    return parser.parse_args()


def build_dataloaders(cfg):
    dataset = cfg["dataset"]
    augmentation = cfg.get("augmentation", "weak")
    few_shot = cfg.get("few_shot", 0)
    batch_size = cfg.get("batch_size", 128)
    num_workers = cfg.get("num_workers", 4)

    if dataset == "cifar10":
        trainset, testset = get_cifar10(augmentation, few_shot)
        num_classes = 10
    elif dataset == "cifar100":
        trainset, testset = get_cifar100(augmentation)
        num_classes = 100
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    train_loader = DataLoader(
        trainset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        testset,
        batch_size=256,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, test_loader, num_classes


def build_mixup(cfg, num_classes):
    mixup_alpha = cfg.get("mixup_alpha", 0.0)
    cutmix_alpha = cfg.get("cutmix_alpha", 0.0)
    if mixup_alpha > 0.0 or cutmix_alpha > 0.0:
        mixup_fn = Mixup(
            mixup_alpha=mixup_alpha,
            cutmix_alpha=cutmix_alpha,
            label_smoothing=0.0,
            num_classes=num_classes,
        )
    else:
        mixup_fn = None
    return mixup_fn


def train_one_epoch(model, loader, criterion, optimizer, device, mixup_fn=None):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)

        if mixup_fn is not None:
            images, targets = mixup_fn(images, targets)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        if mixup_fn is None:
            _, preds = outputs.max(1)
            correct += preds.eq(targets).sum().item()
            total += targets.size(0)

    avg_loss = total_loss / len(loader)
    acc = correct / total * 100 if total > 0 else 0.0
    return avg_loss, acc


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        outputs = model(images)
        _, preds = outputs.max(1)
        correct += preds.eq(targets).sum().item()
        total += targets.size(0)
    return correct / total * 100.0


def main():
    args = parse_args()
    cfg = yaml.safe_load(open(args.config, "r"))

    exp_name = cfg["name"]
    save_dir = Path("runs") / exp_name
    save_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------
    # Save config as backup
    # ------------------------------
    with open(save_dir / "config_used.yaml", "w") as f:
        yaml.dump(cfg, f)

    # Create log file
    log_f = open(save_dir / "log.txt", "w")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    log_f.write(f"Using device: {device}\n")

    train_loader, test_loader, num_classes = build_dataloaders(cfg)
    linear_probe = cfg.get("linear_probe", False)

    model = create_mobilevit(
        num_classes=num_classes,
        pretrained=cfg.get("pretrained", True),
        linear_probe=linear_probe,
    ).to(device)

    # optimizer
    opt_type = cfg.get("optimizer", "adamw").lower()
    lr = cfg.get("lr", 1e-3)
    weight_decay = cfg.get("weight_decay", 1e-4)

    if opt_type == "sgd":
        optimizer = torch.optim.SGD(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=lr,
            momentum=0.9,
            weight_decay=weight_decay,
        )
    else:
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=lr,
            weight_decay=weight_decay,
        )

    criterion = nn.CrossEntropyLoss()
    mixup_fn = build_mixup(cfg, num_classes)

    epochs = cfg.get("epochs", 20)

    best_acc = 0.0

    metrics = {
        "train_loss": [],
        "train_acc": [],
        "test_acc": [],
    }

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, mixup_fn
        )
        test_acc = evaluate(model, test_loader, device)

        log_msg = (
            f"[{exp_name}] Epoch {epoch}/{epochs} | "
            f"train_loss={train_loss:.4f} | train_acc={train_acc:.2f}% | "
            f"test_acc={test_acc:.2f}%"
        )
        print(log_msg)
        log_f.write(log_msg + "\n")

        metrics["train_loss"].append(train_loss)
        metrics["train_acc"].append(train_acc)
        metrics["test_acc"].append(test_acc)
        json.dump(metrics, open(save_dir / "metrics.json", "w"), indent=4)

        torch.save(
            {"model": model.state_dict(), "cfg": cfg, "best_acc": best_acc},
            save_dir / "last.pth",
        )

        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(
                {"model": model.state_dict(), "cfg": cfg, "best_acc": best_acc},
                save_dir / "best.pth",
            )

    log_f.close()
    print(f"Finished. Best test acc = {best_acc:.2f}% saved to {save_dir/'best.pth'}")


if __name__ == "__main__":
    main()

# analysis/curves.py
"""
E3: Plot learning curves (training loss/acc, test acc)
Reads metrics.json produced by train.py and saves curves.png.
Usage:
  python analysis/curves.py --run runs/core1
"""
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=str, required=True,
                   help="Path to run folder, e.g., runs/core1")
    return p.parse_args()


def main():
    args = parse_args()
    run_dir = Path(args.run)
    metrics_path = run_dir / "metrics.json"

    if not metrics_path.exists():
        raise FileNotFoundError(f"{metrics_path} not found. Did you run training?")

    with open(metrics_path, "r") as f:
        metrics = json.load(f)

    train_loss = metrics.get("train_loss", [])
    train_acc = metrics.get("train_acc", [])
    test_acc = metrics.get("test_acc", [])

    epochs = range(1, len(train_loss) + 1)

    plt.figure(figsize=(10, 4))

    # Loss
    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_loss, label="Train Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss")
    plt.grid(True)

    # Accuracy
    plt.subplot(1, 2, 2)
    plt.plot(epochs, train_acc, label="Train Acc")
    plt.plot(epochs, test_acc, label="Test Acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("Accuracy Curves")
    plt.legend()
    plt.grid(True)

    out_path = run_dir / "curves.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    print(f"Saved learning curves to {out_path}")


if __name__ == "__main__":
    main()

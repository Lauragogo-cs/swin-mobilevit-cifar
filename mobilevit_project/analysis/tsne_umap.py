# analysis/tsne_umap.py
"""
E11: Representation visualization with t-SNE / UMAP.
Extracts penultimate features on test set and projects to 2D.
Usage:
  python analysis/tsne_umap.py --ckpt runs/core1/best.pth --method tsne
  python analysis/tsne_umap.py --ckpt runs/core1/best.pth --method umap
"""

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

from sklearn.manifold import TSNE

try:
    import umap
    HAS_UMAP = True
except Exception:
    HAS_UMAP = False

from mobilevit_model import create_mobilevit
from dataset import get_cifar10, get_cifar100


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, required=True,
                   help="Path to checkpoint, e.g. runs/core1/best.pth")
    p.add_argument("--method", type=str, choices=["tsne", "umap"],
                   default="tsne",
                   help="Which dimensionality reduction method to use.")
    p.add_argument("--num_samples", type=int, default=2000,
                   help="Max number of test samples to use.")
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
        class_names = [str(i) for i in range(10)]
    elif dataset_name == "cifar100":
        _, testset = get_cifar100(augmentation="strong")
        num_classes = 100
        class_names = None
    else:
        raise ValueError(f"Unknown dataset {dataset_name}")

    loader = DataLoader(testset, batch_size=256,
                        shuffle=False, num_workers=4)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = create_mobilevit(
        num_classes=num_classes,
        pretrained=False,
        linear_probe=cfg.get("linear_probe", False),
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    feats_list = []
    labels_list = []

    total = 0
    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)

        if hasattr(model, "forward_features"):
            feat = model.forward_features(images)
        else:
            feat = model(images)

        if feat.dim() == 4:
            feat = F.adaptive_avg_pool2d(feat, 1).flatten(1)
        else:
            feat = feat.flatten(1)

        feats_list.append(feat.cpu())
        labels_list.append(targets.cpu())

        total += targets.size(0)
        if total >= args.num_samples:
            break

    feats = torch.cat(feats_list, dim=0)[: args.num_samples]   # [N, D]
    labels = torch.cat(labels_list, dim=0)[: args.num_samples] # [N]
    print(f"Collected features: {feats.shape}")

    feats_np = feats.numpy()

    if args.method == "tsne":
        projector = TSNE(n_components=2, init="random", learning_rate="auto")
        emb = projector.fit_transform(feats_np)
    else:  # umap
        if not HAS_UMAP:
            raise ImportError("Please install umap-learn: pip install umap-learn")
        projector = umap.UMAP(n_components=2)
        emb = projector.fit_transform(feats_np)

    plt.figure(figsize=(6, 6))
    scatter = plt.scatter(
        emb[:, 0], emb[:, 1],
        c=labels.numpy(),
        cmap="tab20",
        s=5,
        alpha=0.8,
    )
    plt.title(f"{args.method.upper()} embedding ({ckpt_path.parent.name})")
    plt.xticks([])
    plt.yticks([])

    # 只在 CIFAR-10 时加 legend
    if class_names is not None and num_classes <= 10:
        handles, _ = scatter.legend_elements()
        plt.legend(handles, class_names,
                   bbox_to_anchor=(1.05, 1),
                   loc="upper left",
                   fontsize="small")

    out_path = ckpt_path.parent / f"embed_{args.method}.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    print(f"Saved embedding plot to {out_path}")


if __name__ == "__main__":
    main()

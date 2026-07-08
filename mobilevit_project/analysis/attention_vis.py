# analysis/attention_vis.py
"""
Grad-CAM visualization for timm MobileViT-XS on CIFAR.
Usage:
  python analysis/attention_vis.py --ckpt runs/core1/best.pth --num_images 8 --layer stages.4.1.conv_kxk.conv
"""

import os
import sys
import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.append(ROOT)

from mobilevit_model import create_mobilevit
from dataset import get_cifar10, get_cifar100
from transforms import CIFAR_MEAN, CIFAR_STD


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, required=True,
                   help="Path to checkpoint, e.g. runs/core1/best.pth")
    p.add_argument("--num_images", type=int, default=8,
                   help="Number of test images to visualize")
    p.add_argument("--layer", type=str, default="stages.4.1.conv_kxk.conv",
                   help="Target layer name for Grad-CAM (from conv list)")
    return p.parse_args()


def apply_colormap_on_image(org_img, activation, alpha=0.5):
    """
    org_img: Tensor [3,H,W] in [0,1]
    activation: Tensor [H,W] in [0,1]
    return: org_img(np), overlay(np)
    """
    org_img = org_img.detach().permute(1, 2, 0).cpu().numpy()
    act_np = activation.detach().cpu().numpy()
    heatmap = plt.cm.jet(act_np)[:, :, :3]
    overlay = alpha * heatmap + (1 - alpha) * org_img
    overlay = overlay.clip(0, 1)
    return org_img, overlay


def get_module_by_name(model: nn.Module, name: str) -> nn.Module:
    modules = dict(model.named_modules())
    if name not in modules:
        raise ValueError(
            f"Layer '{name}' not found. "
            f"Available example: stages.4.1.conv_kxk.conv"
        )
    return modules[name]


def main():
    args = parse_args()
    ckpt_path = Path(args.ckpt)

    ckpt = torch.load(ckpt_path, map_location="cpu")
    cfg = ckpt["cfg"]
    dataset_name = str(cfg.get("dataset", ""))

    # ----------------- 读取测试集 -----------------
    if dataset_name == "cifar10":
        _, testset = get_cifar10(augmentation="weak", few_shot=0)
        num_classes = 10
    elif dataset_name == "cifar100":
        _, testset = get_cifar100(augmentation="strong")
        num_classes = 100
    else:
        raise ValueError(f"Unknown dataset {dataset_name}")

    loader = DataLoader(testset, batch_size=1, shuffle=False, num_workers=2)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = create_mobilevit(
        num_classes=num_classes,
        pretrained=False,
        linear_probe=cfg.get("linear_probe", False),
    ).to(device)

    model.load_state_dict(ckpt["model"])
    model.eval()

    features = None
    gradients = None

    def forward_hook(module, inp, out):
        nonlocal features
        if isinstance(out, (tuple, list)):
            out = out[0]
        features = out[0] if out.dim() == 4 else out  # [C,H,W]

    def backward_hook(module, grad_in, grad_out):
        nonlocal gradients
        g = grad_out[0]
        if isinstance(g, (tuple, list)):
            g = g[0]
        gradients = g[0] if g.dim() == 4 else g       # [C,H,W]

    target_layer = get_module_by_name(model, args.layer)
    print(f"[Grad-CAM] Hooking layer: {args.layer}")
    target_layer.register_forward_hook(forward_hook)
    target_layer.register_full_backward_hook(backward_hook)

    out_dir = ckpt_path.parent / "cam_vis"
    out_dir.mkdir(exist_ok=True)

    count = 0

    org_list = []
    overlay_list = []
    title_list = []

    for images, targets in loader:
        if count >= args.num_images:
            break

        images, targets = images.to(device), targets.to(device)
        images.requires_grad_(True)

        outputs = model(images)
        pred_class = outputs.argmax(dim=1).item()

        score = outputs[0, pred_class]
        model.zero_grad(set_to_none=True)
        score.backward()

        if gradients is None or features is None:
            print("Gradients or features is None -> skip.")
            continue

        g = gradients  # [C,H,W]
        f = features   # [C,H,W]

        weights = g.mean(dim=(1, 2), keepdim=True)  # [C,1,1]
        cam = (weights * f).sum(dim=0)             # [H,W]
        cam = F.relu(cam)

        # normalize to [0,1]
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-6)

        img = images[0].detach().cpu()
        for c in range(3):
            img[c] = img[c] * CIFAR_STD[c] + CIFAR_MEAN[c]
        img = img.clamp(0, 1)

        H, W = img.shape[1], img.shape[2]
        cam_up = F.interpolate(
            cam.unsqueeze(0).unsqueeze(0),
            size=(H, W),
            mode="bilinear",
            align_corners=False,
        )[0, 0]

        org, overlay = apply_colormap_on_image(img, cam_up)

        org_list.append(org)
        overlay_list.append(overlay)
        title_list.append(f"GT:{targets.item()}, Pred:{pred_class}")

        plt.figure(figsize=(4, 2))
        plt.subplot(1, 2, 1)
        plt.imshow(org)
        plt.axis("off")
        plt.title(title_list[-1])

        plt.subplot(1, 2, 2)
        plt.imshow(overlay)
        plt.axis("off")
        plt.title("Grad-CAM")

        out_path = out_dir / f"img_{count:03d}.png"
        plt.tight_layout()
        plt.savefig(out_path, dpi=200)
        plt.close()

        print(f"Saved CAM to {out_path}")
        count += 1


    if count > 0:
        fig_w = 4 * 2
        fig_h = 2.2 * count
        plt.figure(figsize=(fig_w, fig_h))

        for i in range(count):
            plt.subplot(count, 2, 2*i + 1)
            plt.imshow(org_list[i])
            plt.axis("off")
            plt.title(title_list[i])

            plt.subplot(count, 2, 2*i + 2)
            plt.imshow(overlay_list[i])
            plt.axis("off")
            plt.title("Grad-CAM")

        summary_path = out_dir / "summary.png"
        plt.tight_layout()
        plt.savefig(summary_path, dpi=250)
        plt.close()
        print(f"[Grad-CAM] Saved summary grid to {summary_path}")
    # ------------------------------------------------------


if __name__ == "__main__":
    main()

# Swin-Tiny vs. MobileViT: Vision Transformer Comparison on CIFAR

Deep learning course project comparing a **Swin-Tiny** and a **MobileViT-XS** backbone (both via `timm`) on CIFAR-10/CIFAR-100, with a shared analysis suite for efficiency, robustness, and representation studies, plus a separate attention-replacement ablation.

## Repository structure

```
mobilevit_project/     Training/eval pipeline for MobileViT-XS
swin_project/           Training/eval pipeline for Swin-Tiny
results/
  swin_attention_replacement/   Grad-CAM rollout visualizations from the attention-replacement ablation
  curve_figure/                 Training curves, t-SNE/UMAP embedding plots
```

Both `mobilevit_project/` and `swin_project/` share the same layout:

```
train.py           Training entry point (reads a YAML config)
eval.py             Evaluate a checkpoint on the test set
dataset.py          CIFAR-10/100 loading (torchvision, auto-downloaded)
transforms.py       Data augmentation / normalization
*_model.py           Model definition (timm backbone wrapper)
configs/             Experiment configs (core1-5, plus ablations e4/e5/e6/e9)
analysis/            Efficiency, robustness, and representation analysis scripts
runs/<name>/         Training logs, metric curves, embedding plots per run
                      (checkpoints and raw data are excluded from this repo — see below)
```

### Experiment configs

- `core1`–`core5`: core training runs (from-scratch vs. pretrained init, etc.)
- `e4_optimizer`: optimizer ablation
- `e5_mixup`: Mixup/CutMix augmentation ablation
- `e6_cifar100`: CIFAR-100 transfer
- `e9_linearprobe`: linear-probe (frozen backbone) ablation

### Analysis suite (`analysis/`)

- `efficiency.py` — parameter count, FLOPs (via `thop`), inference latency
- `metrics.py` — accuracy / F1 on the test set
- `curves.py` — training/validation curve plots
- `attention_vis.py` — Grad-CAM visualization
- `tsne_umap.py` — t-SNE / UMAP projection of penultimate-layer features
- `blur_occlusion.py`, `noise_test.py` — robustness under blur/occlusion/noise perturbations
- `run_all_analysis.py` — runs the full analysis suite for a given checkpoint

## Setup

```bash
pip install -r requirements.txt
```

CIFAR-10/100 are downloaded automatically by `dataset.py` on first run (not stored in this repo).

## Usage

```bash
cd mobilevit_project   # or swin_project
python train.py --config configs/core1.yaml
python eval.py --ckpt runs/core1/best.pth
python analysis/run_all_analysis.py --ckpt runs/core1/best.pth
```

## Notes on what's excluded

To keep the repository small, `.gitignore` excludes:
- `data/` — raw CIFAR-10/100 archives (re-downloaded automatically)
- `*.pth` / `*.pt` — trained model checkpoints
- `__pycache__/`, `.DS_Store`, `.idea/` — local/IDE artifacts

Training logs, metric curves, and embedding plots under `runs/<name>/` are kept, since they're small and document each experiment's results.

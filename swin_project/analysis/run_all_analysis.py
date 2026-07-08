# run_all_analysis.py
"""
Usage:
    python run_all_analysis.py --run core1
"""

import argparse
import os
import sys
import subprocess
from pathlib import Path


# -------------------------------
# Add project ROOT to sys.path
# -------------------------------
ROOT = os.path.abspath(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.append(ROOT)


def run_cmd(cmd):
    print("\n" + "=" * 60)
    print("Running:", " ".join(cmd))
    print("=" * 60)
    subprocess.run(cmd, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=str, required=True,
                        help="Run name, e.g. core1")
    parser.add_argument("--num_cam", type=int, default=8,
                        help="Number of CAM images")
    args = parser.parse_args()

    run_name = args.run
    run_dir = Path("runs") / run_name
    ckpt_path = run_dir / "best.pth"

    if not ckpt_path.exists():
        raise FileNotFoundError(f"best.pth not found at {ckpt_path}")

    # create output union folder
    out_dir = run_dir / "analysis_results"
    out_dir.mkdir(exist_ok=True)

    print(f"=== Starting full analysis for: {run_name} ===")
    print(f"Model checkpoint: {ckpt_path}")
    print(f"Saving unified results to: {out_dir}")

    # -------------------------------------
    # 1) Metrics (E1)
    # -------------------------------------
    run_cmd([
        "python", "analysis/metrics.py",
        "--ckpt", str(ckpt_path)
    ])

    # -------------------------------------
    # 2) Learning Curves (E3)
    # -------------------------------------
    run_cmd([
        "python", "analysis/curves.py",
        "--run", str(run_dir)
    ])

    # -------------------------------------
    # 3) Noise Robustness (E7)
    # -------------------------------------
    run_cmd([
        "python", "analysis/noise_test.py",
        "--ckpt", str(ckpt_path)
    ])

    # -------------------------------------
    # 4) Blur & Occlusion (E8)
    # -------------------------------------
    run_cmd([
        "python", "analysis/blur_occlusion.py",
        "--ckpt", str(ckpt_path)
    ])

    # -------------------------------------
    # 5) Efficiency (E2)
    # -------------------------------------
    run_cmd([
        "python", "analysis/efficiency.py",
        "--ckpt", str(ckpt_path)
    ])

    # -------------------------------------
    # 6) Grad-CAM (E10)
    # -------------------------------------
    run_cmd([
        "python", "analysis/attention_vis.py",
        "--ckpt", str(ckpt_path),
        "--num_images", str(args.num_cam)
    ])

    # -------------------------------------
    # 7) Representation Embedding (E11)
    # Always run TSNE + UMAP (you said both are installed)
    # -------------------------------------

    # t-SNE
    run_cmd([
        "python", "analysis/tsne_umap.py",
        "--ckpt", str(ckpt_path),
        "--method", "tsne"
    ])

    # UMAP
    run_cmd([
        "python", "analysis/tsne_umap.py",
        "--ckpt", str(ckpt_path),
        "--method", "umap"
    ])

    print("\n=== DONE! All analysis finished successfully. ===")
    print(f"Results saved inside: {run_dir}")


if __name__ == "__main__":
    main()

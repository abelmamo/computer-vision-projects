"""
Builds the PatchCore memory bank from the defect-free training tiles, then
measures the per-position score statistics on the separate defect-free
calibration tiles (which are not in the bank).

    python fit.py --data-dir Magnetic-tile-defect-datasets. \
        --weights wide_resnet50_racm-8234f177.pth --coreset 0.01
"""
import argparse
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from dataset import find_samples, split_samples
from patchcore import (FeatureExtractor, PatchCore, build_bank, calibrate, extract_features,
                       patch_distances)


def plot_position_stats(mean: torch.Tensor, std: torch.Tensor, path: Path):
    """How far a defect-free patch typically is from the memory bank, by position."""
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
    for ax, grid, title in [(axes[0], mean, "Mean distance"), (axes[1], std, "Standard deviation")]:
        im = ax.imshow(grid.numpy(), cmap="magma")
        ax.set_title(title, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ring = torch.ones_like(std, dtype=torch.bool)
    ring[1:-1, 1:-1] = False
    fig.suptitle(f"Defect-free calibration tiles, per patch position (32 x 32 grid). "
                 f"Std: border {std[ring].mean():.2f}, interior {std[~ring].mean():.2f}", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Fit PatchCore on defect-free tiles")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--weights", required=True, help="ImageNet WideResNet-50 weights (.pth)")
    parser.add_argument("--img-size", type=int, default=256)
    parser.add_argument("--embed-dim", type=int, default=1024)
    parser.add_argument("--coreset", type=float, default=0.01,
                        help="Fraction of training patches kept in the memory bank")
    parser.add_argument("--method", choices=["greedy", "random"], default="greedy")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--random-split", action="store_true",
                        help="Split by image instead of by tile (leaks; for comparison only)")
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--cache-dir", default=None,
                        help="Optional folder for cached patch features (shared with tune.py and evaluate.py)")
    parser.add_argument("--out", default="patchcore_bank.pt")
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)

    split = split_samples(find_samples(args.data_dir), seed=args.seed, by_tile=not args.random_split)
    extractor = FeatureExtractor(args.weights, embed_dim=args.embed_dim)
    cache = (lambda name: f"{args.cache_dir}/{name}_{args.img_size}.pt") if args.cache_dir else (lambda name: None)

    start = time.time()
    train_features = extract_features(extractor, split["train"], args.img_size, cache_path=cache("train"))
    calib_features = extract_features(extractor, split["calibration"], args.img_size,
                                      cache_path=cache("calibration"))
    print(f"Features: {len(split['train'])} training + {len(split['calibration'])} calibration tiles, "
          f"{train_features.shape[1]} x {train_features.shape[2]} patches each ({time.time() - start:.0f}s)")

    start = time.time()
    bank = build_bank(train_features, args.coreset, args.method, seed=args.seed)
    n_patches = train_features.shape[0] * train_features.shape[1] * train_features.shape[2]
    print(f"Memory bank: {bank.shape[0]} of {n_patches} patches ({args.method}, {time.time() - start:.0f}s)")

    position_mean, position_std = calibrate(patch_distances(calib_features, bank))
    print(f"Calibration: mean distance {position_mean.mean():.2f}, "
          f"std {position_std.mean():.2f} (averaged over positions)")
    Path(args.results_dir).mkdir(exist_ok=True)
    plot_position_stats(position_mean, position_std, Path(args.results_dir) / "position_stats.png")

    PatchCore(extractor, bank, position_mean, position_std, args.img_size).save(
        args.out, coreset_fraction=args.coreset, coreset_method=args.method,
        n_train_images=len(split["train"]), n_calibration_images=len(split["calibration"]), seed=args.seed,
        split="by_image" if args.random_split else "by_tile")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()

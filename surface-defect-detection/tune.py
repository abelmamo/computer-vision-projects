"""
Chooses the memory bank size on the validation set, never on the test set.

For each bank size (a fraction of all training patches) it compares greedy
coreset selection with a random subset of the same size, and records
validation image AUROC, pixel AUROC and the nearest-neighbor search time.
Scores use the position normalization (statistics from the calibration
tiles). The raw-score image AUROC is recorded too, for comparison.

Selection rule, fixed before running: the highest validation image AUROC
among greedy banks, where a larger bank must beat a smaller one by more
than 0.005 to be preferred (a smaller bank is faster at inference).
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from dataset import find_samples, load_mask, split_samples
from metrics import image_metrics, pixel_metrics
from patchcore import (FeatureExtractor, build_bank, calibrate, extract_features, patch_distances,
                       scores_and_maps)


def main():
    parser = argparse.ArgumentParser(description="Coreset size ablation on validation data")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--img-size", type=int, default=256)
    parser.add_argument("--embed-dim", type=int, default=1024)
    parser.add_argument("--fractions", type=float, nargs="+", default=[0.001, 0.01, 0.1])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--random-split", action="store_true",
                        help="Split by image instead of by tile (leaks; for comparison only)")
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(exist_ok=True)

    split = split_samples(find_samples(args.data_dir), seed=args.seed, by_tile=not args.random_split)
    extractor = FeatureExtractor(args.weights, embed_dim=args.embed_dim)
    cache = (lambda name: f"{args.cache_dir}/{name}_{args.img_size}.pt") if args.cache_dir else (lambda name: None)
    train_features = extract_features(extractor, split["train"], args.img_size, cache_path=cache("train"))
    calib_features = extract_features(extractor, split["calibration"], args.img_size,
                                      cache_path=cache("calibration"))
    val_features = extract_features(extractor, split["val"], args.img_size, cache_path=cache("val"))
    val = split["val"]
    labels = np.array([int(s.is_defect) for s in val])
    types = [s.defect_type for s in val]
    masks = np.stack([load_mask(s.mask_path, args.img_size) for s in val])
    n_patches = train_features.shape[0] * train_features.shape[1] * train_features.shape[2]

    rows = []
    for fraction in args.fractions:
        for method in ["random", "greedy"]:
            start = time.time()
            bank = build_bank(train_features, fraction, method, seed=args.seed)
            build_seconds = time.time() - start
            start = time.time()
            distances = patch_distances(val_features, bank)
            search_ms = 1000 * (time.time() - start) / len(val)
            mean, std = calibrate(patch_distances(calib_features, bank))
            scores, maps = scores_and_maps(distances, args.img_size, position_mean=mean, position_std=std)
            raw_scores, _ = scores_and_maps(distances, args.img_size)
            row = {
                "fraction": fraction, "method": method, "bank_size": int(bank.shape[0]),
                "image_auroc": image_metrics(scores, labels, types)["auroc"],
                "pixel_auroc": pixel_metrics(maps, masks)["auroc"],
                "image_auroc_raw_scores": image_metrics(raw_scores, labels, types)["auroc"],
                "build_seconds": round(build_seconds, 1),
                "search_ms_per_image": round(search_ms, 1),
            }
            rows.append(row)
            print(f"{fraction:>6.3f} {method:>6s} | bank {row['bank_size']:>6d} | "
                  f"image AUROC {row['image_auroc']:.4f} (raw {row['image_auroc_raw_scores']:.4f}) | "
                  f"pixel AUROC {row['pixel_auroc']:.4f} | "
                  f"build {build_seconds:.0f}s | search {search_ms:.0f} ms/image", flush=True)

    greedy = sorted([r for r in rows if r["method"] == "greedy"], key=lambda r: r["fraction"])
    chosen = greedy[0]
    for r in greedy[1:]:
        if r["image_auroc"] > chosen["image_auroc"] + 0.005:
            chosen = r
    print(f"Chosen bank: {chosen['fraction']} of training patches ({chosen['bank_size']})")

    with open(results_dir / "coreset_ablation.json", "w") as f:
        json.dump({"split_mode": "by_image" if args.random_split else "by_tile",
                   "n_training_patches": int(n_patches), "n_train_images": len(split["train"]),
                   "n_calibration_images": len(split["calibration"]), "n_val_images": len(val),
                   "chosen_fraction": chosen["fraction"], "runs": rows}, f, indent=2)

    plot(rows, results_dir / "coreset.png")
    print(f"Wrote {results_dir / 'coreset_ablation.json'} and {results_dir / 'coreset.png'}")


def plot(rows: list[dict], path: Path):
    fractions = sorted({r["fraction"] for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for method, color, marker in [("greedy", "#1f77b4", "o"), ("random", "#ff7f0e", "s")]:
        sel = sorted([r for r in rows if r["method"] == method], key=lambda r: r["fraction"])
        x = [100 * r["fraction"] for r in sel]
        axes[0].plot(x, [r["image_auroc"] for r in sel], marker=marker, color=color,
                     label=f"{method} subset")
        axes[0].plot(x, [r["image_auroc_raw_scores"] for r in sel], marker=marker, color=color,
                     linestyle="--", alpha=0.5, label=f"{method} subset, raw score")
        axes[1].plot(x, [r["pixel_auroc"] for r in sel], marker=marker, color=color, label=f"{method} subset")
    for ax, title in zip(axes, ["Image AUROC (is the tile defective?)", "Pixel AUROC (where is the defect?)"]):
        ax.set_xscale("log")
        ax.set_xlabel("Memory bank size, % of training patches")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
        ax.set_xticks([100 * f for f in fractions])
        ax.set_xticklabels([f"{100 * f:g}%" for f in fractions])
    axes[0].set_ylabel("Validation AUROC")
    axes[0].legend(fontsize=8)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    import sys
    if "--plot-only" in sys.argv:
        # Redraw the figure from the saved results without recomputing them.
        results = Path(sys.argv[sys.argv.index("--plot-only") + 1])
        with open(results / "coreset_ablation.json") as f:
            plot(json.load(f)["runs"], results / "coreset.png")
    else:
        main()

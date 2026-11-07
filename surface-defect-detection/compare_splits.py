"""
How much an image-level random split overstates the results.

The dataset photographs each physical tile about six times. Split by image,
most defect-free test tiles have other photos of the same tile in the memory
bank, while most defective ones do not, so the test is easier than new tiles
would be. This script counts that overlap for both split modes and plots the
test image AUROC of each method under both.

Needs the test results of both runs:
    results/metrics.json              evaluate.py (split by tile, the default)
    results/random_split/metrics.json evaluate.py --random-split --results-dir results/random_split

    python compare_splits.py --data-dir Magnetic-tile-defect-datasets.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dataset import find_samples, split_samples, tile_groups

METHODS = ["autoencoder", "patchcore_raw", "patchcore"]
LABELS = {"autoencoder": "Autoencoder", "patchcore_raw": "PatchCore,\nraw score",
          "patchcore": "PatchCore +\nposition norm."}
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, MUTED = "#0b0b0b", "#52514e"


def overlap(samples, split) -> dict:
    """Share of held-out tiles that have another photo of the same tile in training."""
    group_of = {}
    for g, members in enumerate(tile_groups(samples)):
        for i in members:
            group_of[samples[i].image_path] = g
    in_train = {group_of[s.image_path] for s in split["train"]}
    out = {}
    for part in ("val", "test"):
        for kind, keep in (("defect_free", False), ("defective", True)):
            sel = [s for s in split[part] if s.is_defect == keep]
            hits = sum(group_of[s.image_path] in in_train for s in sel)
            out[f"{part}_{kind}"] = {"with_photo_in_training": hits, "total": len(sel)}
    return out


def plot(tile: dict, image: dict, path: Path):
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    x = np.arange(len(METHODS))
    width = 0.36
    for offset, report, color, name in [(-width / 2, image, ORANGE, "Split by image (leaks)"),
                                        (width / 2, tile, BLUE, "Split by physical tile")]:
        values = [report[m]["image"]["auroc"] for m in METHODS]
        # 2 px surface gap between the paired bars.
        bars = ax.bar(x + offset, values, width - 0.02, color=color, label=name, zorder=3)
        for bar, v in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom",
                    fontsize=9, color=INK)
    ax.axhline(0.5, color=MUTED, linestyle=":", linewidth=1, zorder=2)
    ax.text(0.5, 0.51, "chance", ha="center", va="bottom", fontsize=8, color=MUTED)
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[m] for m in METHODS], fontsize=9, color=INK)
    ax.set_ylim(0, 1.08)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylabel("Test image AUROC", color=MUTED)
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(axis="y", color="#e6e5e0", linewidth=0.8, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c9c8c2")
    ax.legend(loc="upper left", fontsize=8.5, frameon=False, ncol=2, bbox_to_anchor=(0, 1.08))
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Compare the image-level and tile-level splits")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()

    results = Path(args.results_dir)
    with open(results / "metrics.json") as f:
        tile = json.load(f)
    with open(results / "random_split" / "metrics.json") as f:
        image = json.load(f)

    samples = find_samples(args.data_dir)
    report = {
        "test_image_auroc": {m: {"split_by_image": image[m]["image"]["auroc"],
                                 "split_by_tile": tile[m]["image"]["auroc"]} for m in METHODS},
        "held_out_tiles_with_a_photo_in_training": {
            "split_by_image": overlap(samples, split_samples(samples, seed=args.seed, by_tile=False)),
            "split_by_tile": overlap(samples, split_samples(samples, seed=args.seed, by_tile=True)),
        },
    }
    for mode, parts in report["held_out_tiles_with_a_photo_in_training"].items():
        print(mode, {k: f"{v['with_photo_in_training']}/{v['total']}" for k, v in parts.items()})
    for m, v in report["test_image_auroc"].items():
        print(f"{m:>14s} | by image {v['split_by_image']:.3f} | by tile {v['split_by_tile']:.3f}")

    with open(results / "split_comparison.json", "w") as f:
        json.dump(report, f, indent=2)
    plot(tile, image, results / "split_comparison.png")
    print(f"Wrote {results / 'split_comparison.json'} and {results / 'split_comparison.png'}")


if __name__ == "__main__":
    main()

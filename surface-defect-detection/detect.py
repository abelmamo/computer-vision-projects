"""
Inspects your own tile images with the fitted PatchCore model.

    python detect.py tile1.jpg tile2.jpg --bank patchcore_bank.pt \
        --weights wide_resnet50_racm-8234f177.pth

For each image it prints the anomaly score and a verdict (flagged when the
score reaches the threshold chosen on validation data, read from
results/threshold.json), and writes outputs/heatmap_<name>.png with the
anomaly map over the image.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from dataset import load_image
from patchcore import PatchCore


def main():
    parser = argparse.ArgumentParser(description="Flag and localize surface defects")
    parser.add_argument("images", nargs="+")
    parser.add_argument("--bank", default="patchcore_bank.pt")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--threshold-file", default="results/threshold.json")
    parser.add_argument("--out-dir", default="outputs")
    args = parser.parse_args()

    model = PatchCore.load(args.bank, args.weights)
    with open(args.threshold_file) as f:
        threshold = json.load(f)["threshold"]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(exist_ok=True)

    for path in map(Path, args.images):
        image = load_image(path, model.img_size)
        scores, maps = model.predict(torch.from_numpy(image)[None, None])
        score = float(scores[0])
        verdict = "DEFECT" if score >= threshold else "ok"
        print(f"{path.name}: score {score:.3f} ({score / threshold:.2f}x threshold) -> {verdict}")

        fig, ax = plt.subplots(figsize=(4, 4))
        ax.imshow(image, cmap="gray", vmin=0, vmax=1)
        ax.imshow(np.clip(maps[0] / threshold, 0, 1), cmap="jet", alpha=0.45, vmin=0, vmax=1)
        ax.set_title(f"{verdict} ({score / threshold:.2f}x threshold)")
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(out_dir / f"heatmap_{path.stem}.png", dpi=120)
        plt.close(fig)


if __name__ == "__main__":
    main()

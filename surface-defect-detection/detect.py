"""
Inspects your own tile images with the fitted PatchCore model.

    python detect.py tile1.jpg tile2.jpg --bank patchcore_bank.pt \
        --weights wide_resnet50_racm-8234f177.pth

For each image it prints the anomaly score and a verdict (flagged when the
score reaches the threshold chosen on validation data, read from
results/threshold.json), and writes outputs/heatmap_<name>.png with the
anomaly map over the image. Folders work too, and outputs/report.csv lists
every image with the highest score first.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from dataset import load_image
from patchcore import PatchCore


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def expand_inputs(inputs) -> list:
    """Replaces each folder with the images directly inside it, in name order."""
    paths = []
    for path in map(Path, inputs):
        if path.is_dir():
            paths += sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
        else:
            paths.append(path)
    return paths


def write_report(rows: list, out_path: Path):
    """One row per image, highest score first, so the tiles to check are at the top."""
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "score", "score_over_threshold", "verdict"])
        for path, score, ratio, verdict in sorted(rows, key=lambda r: -r[1]):
            writer.writerow([path, round(score, 4), round(ratio, 3), verdict])


def main():
    parser = argparse.ArgumentParser(description="Flag and localize surface defects")
    parser.add_argument("images", nargs="+", help="Image files or folders of images")
    parser.add_argument("--bank", default="patchcore_bank.pt")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--threshold-file", default="results/threshold.json")
    parser.add_argument("--out-dir", default="outputs")
    args = parser.parse_args()

    paths = expand_inputs(args.images)
    if not paths:
        parser.error("no images found")

    model = PatchCore.load(args.bank, args.weights)
    with open(args.threshold_file) as f:
        threshold = json.load(f)["threshold"]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for path in paths:
        image = load_image(path, model.img_size)
        scores, maps = model.predict(torch.from_numpy(image)[None, None])
        score = float(scores[0])
        verdict = "DEFECT" if score >= threshold else "ok"
        print(f"{path.name}: score {score:.3f} ({score / threshold:.2f}x threshold) -> {verdict}")
        rows.append((path, score, score / threshold, verdict))

        fig, ax = plt.subplots(figsize=(4, 4))
        ax.imshow(image, cmap="gray", vmin=0, vmax=1)
        ax.imshow(np.clip(maps[0] / threshold, 0, 1), cmap="jet", alpha=0.45, vmin=0, vmax=1)
        ax.set_title(f"{verdict} ({score / threshold:.2f}x threshold)")
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(out_dir / f"heatmap_{path.stem}.png", dpi=120)
        plt.close(fig)

    write_report(rows, out_dir / "report.csv")
    flagged = sum(verdict == "DEFECT" for *_, verdict in rows)
    print(f"{flagged} of {len(rows)} flagged. Report: {out_dir / 'report.csv'}")


if __name__ == "__main__":
    main()

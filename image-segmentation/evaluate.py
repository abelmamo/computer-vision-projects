"""
Scores a trained checkpoint against ground-truth masks at each image's
original resolution. Writes results/metrics.json, and results/examples.png with
the worst, median and best image, so the figure is not a hand-picked success.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from dataset import SegmentationDataset  # noqa: E402
from predict import load_model, predict_mask  # noqa: E402


def confusion(pred: np.ndarray, target: np.ndarray):
    """Pixel counts (true positive, false positive, false negative) of two boolean masks."""
    tp = int((pred & target).sum())
    return tp, int(pred.sum()) - tp, int(target.sum()) - tp


def scores(tp: int, fp: int, fn: int) -> dict:
    """An empty prediction on an empty ground truth counts as perfect."""
    if tp + fp + fn == 0:
        return {"iou": 1.0, "dice": 1.0, "precision": 1.0, "recall": 1.0}
    return {
        "iou": tp / (tp + fp + fn),
        "dice": 2 * tp / (2 * tp + fp + fn),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
    }


def summarize(counts: list) -> dict:
    """Mean of the per-image scores, and the scores of all pixels pooled together."""
    per_image = [scores(*c) for c in counts]
    mean = {k: round(float(np.mean([s[k] for s in per_image])), 4) for k in per_image[0]}
    pooled = scores(*(sum(c[i] for c in counts) for i in range(3)))
    return {"images": len(counts), "mean_over_images": mean,
            "pooled_pixels": {k: round(v, 4) for k, v in pooled.items()}}


def plot_examples(rows: list, out: Path):
    """rows: (caption, image, ground truth, prediction), one line of panels each."""
    fig, axes = plt.subplots(len(rows), 3, figsize=(9, 3 * len(rows)), squeeze=False)
    for line, (caption, image, target, pred) in zip(axes, rows):
        # White: correct. Orange: predicted but not there. Blue: missed.
        errors = np.zeros((*target.shape, 3))
        errors[pred & target] = (1, 1, 1)
        errors[pred & ~target] = (0.92, 0.41, 0.20)
        errors[~pred & target] = (0.16, 0.47, 0.84)
        for ax, panel in zip(line, (image, target, errors)):
            ax.imshow(panel, cmap="gray")
            ax.set_xticks([])
            ax.set_yticks([])
        line[0].set_ylabel(caption)
    for ax, title in zip(axes[0], ("Input", "Ground truth", "Prediction (orange: extra, blue: missed)")):
        ax.set_title(title, loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Evaluate a binary segmentation U-Net")
    parser.add_argument("--images-dir", required=True)
    parser.add_argument("--masks-dir", required=True)
    parser.add_argument("--checkpoint", default="unet.pt")
    parser.add_argument("--img-size", type=int, default=256)
    parser.add_argument("--only", default=None,
                        help="Text file with one image name per line, e.g. val_files.txt from train.py")
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.checkpoint, device)

    pairs = SegmentationDataset(args.images_dir, args.masks_dir).pairs
    if args.only:
        names = set(Path(args.only).read_text().split("\n")) - {""}
        missing = names - {image.stem for image, _ in pairs}
        if missing:
            raise ValueError(f"{len(missing)} names in {args.only} have no image, e.g. {min(missing)}")
        pairs = [p for p in pairs if p[0].stem in names]

    counts = []
    for image_path, mask_path in pairs:
        _, pred = predict_mask(model, str(image_path), args.img_size)
        target = np.array(Image.open(mask_path).convert("L")) > 127
        counts.append(confusion(np.array(pred) > 127, target))

    metrics = summarize(counts)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    dice = [scores(*c)["dice"] for c in counts]
    order = np.argsort(dice)
    rows = []
    for name, i in (("worst", order[0]), ("median", order[len(order) // 2]), ("best", order[-1])):
        image, pred = predict_mask(model, str(pairs[i][0]), args.img_size)
        target = np.array(Image.open(pairs[i][1]).convert("L")) > 127
        rows.append((f"{name}: Dice {dice[i]:.2f}", image, target, np.array(pred) > 127))
    plot_examples(rows, out_dir / "examples.png")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

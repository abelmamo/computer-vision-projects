"""
Scores the virtual stain on held-out test pairs (seeds 0+) and writes:

  results/metrics.json           stain accuracy and nucleus segmentation, per input
  results/thresholds.json        segmentation thresholds chosen on validation pairs
  results/examples.png           phase, real stain, virtual stain, nuclei
  results/training_curves.png    validation correlation during training (needs --log)

Three inputs go through the same nucleus segmentation (segment.py):
  - the real stain image (noisy), as a reference: what staining would give;
  - the virtual stain from the U-Net;
  - a baseline that predicts the stain from the phase with a pixel-wise
    linear fit (phase and its local contrast), fitted on the training pairs.

Thresholds for each input are chosen on the 200 validation pairs.

    python evaluate.py --checkpoint stain_unet.pt --log results/training_log.csv
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402
from skimage.segmentation import find_boundaries  # noqa: E402

from phantoms import Field, make_set, normalize_stain  # noqa: E402
from segment import f1_score, segment_nuclei  # noqa: E402
from train import pearson, predict  # noqa: E402
from unet import StainUNet  # noqa: E402

HERE = Path(__file__).resolve().parent
THRESHOLDS = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5]

BLUE, ORANGE = "#2a78d6", "#eb6834"
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "text.color": INK,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.axisbelow": True, "font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold",
})


def linear_features(phase: np.ndarray) -> np.ndarray:
    """Per-pixel features: phase, local contrast (phase minus a 3 um blur), and 1."""
    p = phase.astype(np.float64)
    local = p - ndi.gaussian_filter(p, (0, 4, 4))
    return np.stack([p, local, p ** 2, np.ones_like(p)], axis=-1)


def fit_linear(phases, stains) -> np.ndarray:
    a = linear_features(phases).reshape(-1, 4)
    coef, *_ = np.linalg.lstsq(a, stains.reshape(-1), rcond=None)
    return coef


def apply_linear(coef, phases) -> np.ndarray:
    return (linear_features(phases) @ coef).astype(np.float32)


def best_threshold(images, nuclei) -> float:
    return max(THRESHOLDS, key=lambda t: f1_score(nuclei, [segment_nuclei(im, t) for im in images])["f1"])


def stain_scores(pred, clean) -> dict:
    r = [pearson(p, c) for p, c in zip(pred, clean)]
    return {"pearson_r_vs_clean_stain": round(float(np.mean(r)), 4),
            "mae_vs_clean_stain": round(float(np.abs(pred - clean).mean()), 4)}


def plot_examples(test, virtual, seg_real, seg_virtual, idx, out: Path):
    cols = ["Phase (input)", "Real stain", "Virtual stain", "Nuclei from virtual stain"]
    fig, axes = plt.subplots(len(idx), 4, figsize=(12, 3.05 * len(idx)))
    for r, i in enumerate(idx):
        vmax = float(np.percentile(test["stain_n"][i], 99.5))
        axes[r, 0].imshow(test["phase"][i], cmap="viridis")
        axes[r, 1].imshow(test["stain_n"][i], cmap="gray", vmin=0, vmax=vmax)
        axes[r, 2].imshow(virtual[i], cmap="gray", vmin=0, vmax=vmax)
        axes[r, 3].imshow(virtual[i], cmap="gray", vmin=0, vmax=vmax)
        gt_edge = find_boundaries(test["nuclei"][i])
        pred_edge = find_boundaries(seg_virtual[i])
        axes[r, 3].imshow(np.ma.masked_where(~gt_edge, gt_edge), cmap=ListedColormap(["#3ccf7e"]))
        axes[r, 3].imshow(np.ma.masked_where(~pred_edge, pred_edge), cmap=ListedColormap([ORANGE]), alpha=0.9)
        for ax in axes[r]:
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
    for ax, title in zip(axes[0], cols):
        ax.set_title(title)
    fig.text(0.5, 0.06, "right column: green = true nucleus outline, orange = predicted", ha="center", color=INK_2)
    fig.savefig(out, dpi=100, bbox_inches="tight")
    plt.close(fig)


def plot_training(log: Path, out: Path):
    rows = list(csv.DictReader(open(log)))
    steps = [int(r["step"]) for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    axes[0].plot(steps, [float(r["train_l1"]) for r in rows], color=BLUE, lw=2, label="training (64 px crops)")
    axes[0].plot(steps, [float(r["val_l1"]) for r in rows], color=ORANGE, lw=2, label="validation")
    axes[0].set_ylabel("L1 error")
    axes[0].legend(frameon=False)
    r = [float(x["val_pearson"]) for x in rows]
    axes[1].plot(steps, r, color=ORANGE, lw=2)
    best = int(np.argmax(r))
    axes[1].plot(steps[best], r[best], "o", color=ORANGE, ms=9, mfc="none", mew=2)
    axes[1].set_ylabel("validation correlation")
    for ax in axes:
        ax.set_xlabel("training step")
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", default="stain_unet.pt")
    parser.add_argument("--n-test", type=int, default=200)
    parser.add_argument("--n-val", type=int, default=200)
    parser.add_argument("--n-linear", type=int, default=300, help="training pairs for the linear baseline")
    parser.add_argument("--log", default=None)
    args = parser.parse_args()
    results = HERE / "results"
    results.mkdir(exist_ok=True)
    field = Field()

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    model = StainUNet(base=ckpt["base"])
    model.load_state_dict(ckpt["model"])
    model.eval()

    sets = {}
    for name, seeds in [("val", range(5000, 5000 + args.n_val)), ("test", range(args.n_test))]:
        d = make_set(field, seeds)
        d["stain_n"] = normalize_stain(d["stain"], field.stain_photons)
        d["clean_n"] = normalize_stain(d["stain_clean"], field.stain_photons)
        d["virtual"] = predict(model, d["phase"])
        sets[name] = d
    lin_train = make_set(field, range(10000, 10000 + args.n_linear))
    coef = fit_linear(lin_train["phase"], normalize_stain(lin_train["stain"], field.stain_photons))
    for d in sets.values():
        d["linear"] = apply_linear(coef, d["phase"])

    val, test = sets["val"], sets["test"]
    inputs = {"real_stain": "stain_n", "virtual_stain": "virtual", "linear_from_phase": "linear"}
    thresholds = {name: best_threshold(val[key], val["nuclei"]) for name, key in inputs.items()}
    (results / "thresholds.json").write_text(json.dumps(thresholds, indent=2))

    metrics = {"test_pairs": args.n_test, "test_nuclei": int(sum(n.max() for n in test["nuclei"])),
               "checkpoint_step": ckpt["step"]}
    segs = {}
    for name, key in inputs.items():
        segs[name] = [segment_nuclei(im, thresholds[name]) for im in test[key]]
        counts = np.array([s.max() for s in segs[name]]) - np.array([n.max() for n in test["nuclei"]])
        metrics[name] = {**stain_scores(test[key], test["clean_n"]),
                         "segmentation_iou50": f1_score(test["nuclei"], segs[name]),
                         "mean_abs_count_error": round(float(np.abs(counts).mean()), 3),
                         "threshold": thresholds[name]}
        print(name, metrics[name])
    (results / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # Examples: pick test images with a dividing cell and with many nuclei.
    n_nuclei = np.array([n.max() for n in test["nuclei"]])
    bright = np.array([np.percentile(s, 99.9) for s in test["clean_n"]])
    idx = [int(np.argmax(bright)), int(np.argmax(n_nuclei)), 0, 1]
    plot_examples(test, test["virtual"], segs["real_stain"], segs["virtual_stain"], idx, results / "examples.png")
    if args.log:
        plot_training(Path(args.log), results / "training_curves.png")
    print(f"wrote {results}/")


if __name__ == "__main__":
    main()

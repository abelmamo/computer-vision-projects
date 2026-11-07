"""
Final evaluation on the held-out test set, for three methods:
  - the autoencoder baseline,
  - PatchCore with raw nearest-neighbor distances (the original method),
  - PatchCore with position-normalized scores (this pipeline).
Both PatchCore rows use the same memory bank, so their difference measures
the normalization alone.

Each method's alarm threshold is set on the validation set: the highest
threshold that still flags 95% of the defective validation tiles (missing a
defect is usually costlier than re-inspecting a good tile). The test set is
then scored once with that fixed threshold.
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
from sklearn.metrics import roc_curve

from autoencoder import ConvAutoencoder, reconstruction_scores
from dataset import DEFECT_TYPES, GOOD, find_samples, load_image, load_mask, split_samples, tile_groups
from metrics import (bootstrap_auroc, image_metrics, operating_point, pixel_metrics, recall_by_type,
                     threshold_for_recall)
from patchcore import PatchCore, extract_features, patch_distances, scores_and_maps

METHODS = ["autoencoder", "patchcore_raw", "patchcore"]
METHOD_NAMES = {"autoencoder": "Autoencoder", "patchcore_raw": "PatchCore, raw score",
                "patchcore": "PatchCore + position norm."}
COLORS = {"autoencoder": "#ff7f0e", "patchcore_raw": "#7f7f7f", "patchcore": "#1f77b4"}


def images_of(samples, img_size):
    return torch.from_numpy(np.stack([load_image(s.image_path, img_size) for s in samples])).unsqueeze(1)


def autoencoder_predict(model, samples, img_size, batch_size=32):
    scores, maps = [], []
    for i in range(0, len(samples), batch_size):
        s, m = reconstruction_scores(model, images_of(samples[i:i + batch_size], img_size))
        scores.append(s)
        maps.append(m)
    return np.concatenate(scores), np.concatenate(maps)


def max_on_border(grids: torch.Tensor) -> float:
    """Fraction of grids whose largest value lies on the outer ring of positions."""
    n, h, w = grids.shape
    flat = grids.reshape(n, -1).argmax(1)
    rows, cols = flat // w, flat % w
    return float(((rows == 0) | (rows == h - 1) | (cols == 0) | (cols == w - 1)).float().mean())


def plot_examples(test, test_images, masks, outputs, path):
    """One typical test tile per defect type (the median score of that type under
    the final method, not the best one) and one defect-free tile."""
    final_scores = outputs["patchcore"]["test_scores"]
    types = np.array([s.defect_type for s in test])
    rows = []
    for t in DEFECT_TYPES + [GOOD]:
        idx = np.where(types == t)[0]
        rows.append(idx[np.argsort(final_scores[idx])[len(idx) // 2]])

    methods = [m for m in METHODS if m in outputs]
    n_cols = 2 + len(methods)
    fig, axes = plt.subplots(len(rows), n_cols, figsize=(2.25 * n_cols, 2.3 * len(rows)))
    for r, i in enumerate(rows):
        image = test_images[i, 0].numpy()
        for c in range(n_cols):
            axes[r, c].imshow(image, cmap="gray", vmin=0, vmax=1)
        axes[r, 0].set_ylabel("defect-free" if types[i] == GOOD else types[i], fontsize=11)
        if masks[i].any():
            axes[r, 1].contour(masks[i], levels=[0.5], colors="lime", linewidths=1)
        for c, m in enumerate(methods):
            out = outputs[m]
            ratio = out["test_scores"][i] / out["threshold"]
            flagged = ratio >= 1
            axes[r, 2 + c].imshow(np.clip(out["test_maps"][i] / out["threshold"], 0, 1),
                                  cmap="jet", alpha=0.45, vmin=0, vmax=1)
            correct = flagged == (types[i] != GOOD)
            axes[r, 2 + c].set_xlabel(f"{'flagged' if flagged else 'passed'} ({ratio:.2f}x)", fontsize=9,
                                      color="black" if correct else "red")
    for c, title in enumerate(["Input", "Ground truth"] + [METHOD_NAMES[m] for m in methods]):
        axes[0, c].set_title(title.replace(" + ", "\n+ ").replace(", raw", "\nraw"), fontsize=10)
    for a in axes.ravel():
        a.set_xticks([])
        a.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=110, pil_kwargs={"quality": 88})
    plt.close(fig)


def plot_failures(test, test_images, masks, out, path, n=4):
    """Top row: the highest-scoring defect-free tiles (false alarms first).
    Bottom row: the lowest-scoring defective tiles (missed defects first)."""
    scores = out["test_scores"]
    defect = np.array([s.is_defect for s in test])
    good_idx = np.where(~defect)[0]
    bad_idx = np.where(defect)[0]
    rows = [good_idx[np.argsort(-scores[good_idx])[:n]], bad_idx[np.argsort(scores[bad_idx])[:n]]]
    fig, axes = plt.subplots(2, n, figsize=(2.6 * n, 5.6))
    for r, idx in enumerate(rows):
        for c, i in enumerate(idx):
            ax = axes[r, c]
            ax.imshow(test_images[i, 0].numpy(), cmap="gray", vmin=0, vmax=1)
            ax.imshow(np.clip(out["test_maps"][i] / out["threshold"], 0, 1), cmap="jet", alpha=0.45,
                      vmin=0, vmax=1)
            if masks[i].any():
                ax.contour(masks[i], levels=[0.5], colors="lime", linewidths=1)
            ratio = scores[i] / out["threshold"]
            wrong = (ratio >= 1) != defect[i]
            label = "defect-free" if not defect[i] else test[i].defect_type
            ax.set_title(f"{label}, {ratio:.2f}x", fontsize=9, color="red" if wrong else "black")
            ax.set_xticks([])
            ax.set_yticks([])
    axes[0, 0].set_ylabel("Highest-scoring\ndefect-free tiles", fontsize=10)
    axes[1, 0].set_ylabel("Lowest-scoring\ndefective tiles", fontsize=10)
    fig.suptitle("PatchCore + position normalization, test set. Red title: wrong verdict. "
                 "Green outline: ground truth", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110, pil_kwargs={"quality": 88})
    plt.close(fig)


def plot_roc(labels, outputs, path):
    fig, ax = plt.subplots(figsize=(5, 4.4))
    for m in METHODS:
        if m not in outputs:
            continue
        out = outputs[m]
        fpr, tpr, _ = roc_curve(labels, out["test_scores"])
        op = out["metrics"]["operating_point"]
        ax.plot(fpr, tpr, color=COLORS[m],
                label=f"{METHOD_NAMES[m]} (AUROC {out['metrics']['image']['auroc']:.3f})")
        ax.plot(op["false_positive_rate"], op["recall"], "o", color=COLORS[m], markersize=7,
                markeredgecolor="black")
    ax.plot([0, 1], [0, 1], ":", color="gray")
    ax.set_xlabel("Defect-free tiles flagged (false positive rate)")
    ax.set_ylabel("Defective tiles caught (recall)")
    ax.set_title("Test set, image level. Dots: threshold set on validation", fontsize=9)
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_scores(test, out, path):
    types = np.array([s.defect_type for s in test])
    order = [GOOD] + DEFECT_TYPES
    fig, ax = plt.subplots(figsize=(7, 3.6))
    rng = np.random.RandomState(0)
    for k, t in enumerate(order):
        s = out["test_scores"][types == t] / out["threshold"]
        color = "#2ca02c" if t == GOOD else "#d62728"
        ax.scatter(k + rng.uniform(-0.25, 0.25, len(s)), s, s=9, alpha=0.6, color=color)
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1, label="alarm threshold (set on validation)")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([f"{'defect-free' if t == GOOD else t}\n(n={int((types == t).sum())})" for t in order])
    ax.set_ylabel("Score / threshold")
    ax.set_title("PatchCore + position normalization: test tiles above the line are flagged", fontsize=10)
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def time_ms(fn, images):
    fn(images[:1])  # warm-up
    start = time.perf_counter()
    for i in range(len(images)):
        fn(images[i:i + 1])
    return 1000 * (time.perf_counter() - start) / len(images)


def main():
    parser = argparse.ArgumentParser(description="Evaluate on the test set")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--bank", default="patchcore_bank.pt")
    parser.add_argument("--autoencoder", default="autoencoder.pt",
                        help="Autoencoder checkpoint; skipped if the file does not exist")
    parser.add_argument("--target-recall", type=float, default=0.95)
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

    samples = find_samples(args.data_dir)
    split = split_samples(samples, seed=args.seed, by_tile=not args.random_split)
    val, test = split["val"], split["test"]
    tile_of = {samples[i].image_path: g for g, members in enumerate(tile_groups(samples)) for i in members}
    val_labels = np.array([int(s.is_defect) for s in val])
    test_labels = np.array([int(s.is_defect) for s in test])
    test_types = [s.defect_type for s in test]

    split_name = "by_image" if args.random_split else "by_tile"
    bank_info = torch.load(args.bank, weights_only=True)
    if (bank_info.get("split"), bank_info.get("seed")) != (split_name, args.seed):
        raise SystemExit(f"{args.bank} was fitted on a different split "
                         f"({bank_info.get('split')}, seed {bank_info.get('seed')}); refit with fit.py")
    model = PatchCore.load(args.bank, args.weights)
    img_size, blur = model.img_size, model.blur_sigma
    test_images = images_of(test, img_size)
    test_masks = np.stack([load_mask(s.mask_path, img_size) for s in test])
    cache = (lambda name: f"{args.cache_dir}/{name}_{img_size}.pt") if args.cache_dir else (lambda name: None)

    val_dist = patch_distances(extract_features(model.extractor, val, img_size, cache_path=cache("val")),
                               model.bank)
    test_dist = patch_distances(extract_features(model.extractor, test, img_size, cache_path=cache("test")),
                                model.bank)
    norm = {"position_mean": model.position_mean, "position_std": model.position_std}
    outputs = {}
    for name, kwargs in [("patchcore_raw", {}), ("patchcore", norm)]:
        val_s, _ = scores_and_maps(val_dist, img_size, blur, **kwargs)
        test_s, test_m = scores_and_maps(test_dist, img_size, blur, **kwargs)
        outputs[name] = {"val_scores": val_s, "test_scores": test_s, "test_maps": test_m}
    outputs["patchcore"]["ms_per_image"] = time_ms(model.predict, test_images[:16])
    outputs["patchcore_raw"]["ms_per_image"] = time_ms(lambda x: model.predict(x, normalize=False),
                                                       test_images[:16])

    if Path(args.autoencoder).exists():
        ckpt = torch.load(args.autoencoder, weights_only=True)
        if (ckpt.get("split"), ckpt.get("seed")) != (split_name, args.seed):
            raise SystemExit(f"{args.autoencoder} was trained on a different split; retrain with train_ae.py")
        ae = ConvAutoencoder(ckpt["latent_channels"])
        ae.load_state_dict(ckpt["state_dict"])
        ae.eval()
        val_s, _ = autoencoder_predict(ae, val, img_size)
        test_s, test_m = autoencoder_predict(ae, test, img_size)
        outputs["autoencoder"] = {"val_scores": val_s, "test_scores": test_s, "test_maps": test_m,
                                  "ms_per_image": time_ms(lambda x: reconstruction_scores(ae, x),
                                                          test_images[:16])}

    good = torch.from_numpy(test_labels == 0)
    report = {
        "split_mode": split_name,
        "split": {k: len(v) for k, v in split.items()},
        "test_composition": {t: test_types.count(t) for t in [GOOD] + DEFECT_TYPES},
        "target_recall_on_validation": args.target_recall,
        "border_analysis": {
            "description": "Fraction of defect-free test tiles whose highest-scoring patch "
                           "lies on the outer ring of the patch grid",
            "raw_score": max_on_border(test_dist[good]),
            "position_normalized": max_on_border(
                ((test_dist - model.position_mean) / model.position_std)[good]),
        },
    }
    for m in [m for m in METHODS if m in outputs]:
        out = outputs[m]
        threshold = threshold_for_recall(out["val_scores"], val_labels, args.target_recall)
        out["threshold"] = threshold
        out["metrics"] = {
            "threshold": threshold,
            "validation_image_auroc": image_metrics(out["val_scores"], val_labels,
                                                    [s.defect_type for s in val])["auroc"],
            "validation_operating_point": operating_point(out["val_scores"], val_labels, threshold),
            "image": image_metrics(out["test_scores"], test_labels, test_types),
            "operating_point": operating_point(out["test_scores"], test_labels, threshold),
            "recall_by_type": recall_by_type(out["test_scores"], test_types, threshold),
            "pixel": pixel_metrics(out["test_maps"], test_masks, test_types),
            "ms_per_image_cpu": round(out["ms_per_image"], 1),
        }
        report[m] = out["metrics"]
        mt = out["metrics"]
        print(f"{METHOD_NAMES[m]:>28s} | image AUROC {mt['image']['auroc']:.4f} | "
              f"pixel AUROC {mt['pixel']['auroc']:.4f} | pixel AP {mt['pixel']['average_precision']:.4f} | "
              f"recall {mt['operating_point']['recall']:.3f} | "
              f"FPR {mt['operating_point']['false_positive_rate']:.3f} | {mt['ms_per_image_cpu']:.0f} ms/image")
        print(" " * 31 + "AUROC by type:", {k: round(v, 3) for k, v in mt["image"]["auroc_by_type"].items()})
        print(" " * 31 + "recall by type:", {k: round(v, 3) for k, v in mt["recall_by_type"].items()})
        print(" " * 31 + "pixel AUROC by type:",
              {k: round(v, 3) for k, v in mt["pixel"]["auroc_by_type"].items()})
    # Confidence intervals that resample whole tiles (photos of one tile are not independent).
    methods = [m for m in METHODS if m in outputs]
    pairs = [("patchcore", "patchcore_raw"), ("patchcore_raw", "autoencoder")]
    pairs = [p for p in pairs if p[0] in outputs and p[1] in outputs]
    report["bootstrap"] = {}
    for part, samples_, labels_, key in [("validation", val, val_labels, "val_scores"),
                                         ("test", test, test_labels, "test_scores")]:
        groups = np.array([tile_of[s.image_path] for s in samples_])
        report["bootstrap"][part] = bootstrap_auroc({m: outputs[m][key] for m in methods}, labels_, groups,
                                                    seed=args.seed, pairs=pairs)
        b = report["bootstrap"][part]
        print(f"{part} ({b['n_tiles']} tiles), image AUROC 95% CI:",
              {m: f"{v['low']:.3f}-{v['high']:.3f}" for m, v in b["auroc_95ci"].items()})
        print(" " * 31 + "differences:",
              {k: f"{v['low']:+.3f} to {v['high']:+.3f}" for k, v in b.get("difference_95ci", {}).items()})
    print("Max patch on the border (defect-free test tiles):",
          {k: round(v, 3) for k, v in report["border_analysis"].items() if k != "description"})

    with open(results_dir / "metrics.json", "w") as f:
        json.dump(report, f, indent=2)
    with open(results_dir / "threshold.json", "w") as f:
        json.dump({"threshold": outputs["patchcore"]["threshold"], "target_recall": args.target_recall,
                   "chosen_on": "validation", "score": "position-normalized PatchCore"}, f, indent=2)
    with open(results_dir / "test_scores.json", "w") as f:
        json.dump([{"image": s.image_path.name, "type": s.defect_type,
                    **{m: round(float(outputs[m]["test_scores"][i]), 5) for m in outputs}}
                   for i, s in enumerate(test)], f, indent=1)

    plot_examples(test, test_images, test_masks, outputs, results_dir / "examples.jpg")
    plot_failures(test, test_images, test_masks, outputs["patchcore"], results_dir / "failures.jpg")
    plot_roc(test_labels, outputs, results_dir / "roc.png")
    plot_scores(test, outputs["patchcore"], results_dir / "scores.png")
    print(f"Wrote metrics and figures to {results_dir}/")


if __name__ == "__main__":
    main()

"""
Measures how well reconstruct.py recovers phase and dry mass, on simulated
fields of view where the truth is known, and writes:

  results/settings.json        side-lobe window radius chosen on calibration fields
  results/metrics.json         phase error, dry-mass error, cell detection, ablations
  results/examples.png         hologram, spectrum, raw phase, result, truth, error
  results/window_tradeoff.png  phase error against window radius, per photon level
  results/dry_mass.png         measured against true dry mass, every test cell

Calibration fields (seeds 1000+) are used only to pick the window radius.
Test fields (seeds 0 to n-1) are used only for reporting.

    python evaluate.py --n-test 20 --n-calib 8
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

from reconstruct import dry_mass, find_sideband, reconstruct_phase, segment_cells  # noqa: E402
from simulate import Optics, simulate_field  # noqa: E402

HERE = Path(__file__).resolve().parent
RADII = [0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.11, 0.12, 0.13, 0.14, 0.16, 0.18, 0.20]
BORDER = 16  # pixels excluded from the phase error (Fourier ringing at the frame edge)
PHOTON_LEVELS = [30, 100, 300, 1000, 3000]
DEFAULT_PHOTONS = 1000
CALIB_SEED = 1000

BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1f9e6e"
SEQ = ["#b7d3f2", "#7fb0e6", "#4a8dd9", "#2a6fc0", "#1b4f8f"]
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "text.color": INK,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.axisbelow": True, "font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold",
})


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    """Phase RMSE over the field, without the outer BORDER pixels."""
    inner = (slice(BORDER, -BORDER), slice(BORDER, -BORDER))
    return float(np.sqrt(((a[inner] - b[inner]) ** 2).mean()))


def match_cells(true_labels: np.ndarray, pred_labels: np.ndarray, iou_threshold: float = 0.5):
    """Pairs (true k, predicted j) with IoU above the threshold (one-to-one at 0.5)."""
    pairs = []
    for j in range(1, pred_labels.max() + 1):
        pred = pred_labels == j
        ks, counts = np.unique(true_labels[pred], return_counts=True)
        counts, ks = counts[ks > 0], ks[ks > 0]
        if len(ks) == 0:
            continue
        k = int(ks[np.argmax(counts)])
        true = true_labels == k
        iou = (pred & true).sum() / (pred | true).sum()
        if iou > iou_threshold:
            pairs.append((k, j))
    return pairs


def score_field(field: dict, optics: Optics, radius: float, background=True, unwrap=True, level=True):
    bg = field["background"] if background else None
    phase = reconstruct_phase(field["sample"], bg, radius=radius, unwrap=unwrap, level=level)
    labels = segment_cells(phase)
    masses = dry_mass(phase, labels, optics.pixel_um, optics.wavelength_um)
    pairs = match_cells(field["labels"], labels)
    true_m = np.array([field["masses"][k - 1] for k, _ in pairs])
    pred_m = np.array([masses[j - 1] for _, j in pairs])
    return {
        "phase": phase, "rmse": rmse(phase, field["phase"]),
        "n_true": int(field["labels"].max()), "n_pred": int(labels.max()), "n_matched": len(pairs),
        "true_mass": true_m, "pred_mass": pred_m,
    }


def summarize(scores: list) -> dict:
    true_m = np.concatenate([s["true_mass"] for s in scores])
    pred_m = np.concatenate([s["pred_mass"] for s in scores])
    n_true = sum(s["n_true"] for s in scores)
    n_pred = sum(s["n_pred"] for s in scores)
    n_matched = sum(s["n_matched"] for s in scores)
    out = {
        "phase_rmse_rad": round(float(np.mean([s["rmse"] for s in scores])), 4),
        "cells_true": n_true, "cells_detected": n_pred, "cells_matched": n_matched,
        "detection_recall": round(n_matched / max(n_true, 1), 4),
        "detection_precision": round(n_matched / max(n_pred, 1), 4),
    }
    if len(true_m):
        rel = (pred_m - true_m) / true_m
        ss_res = ((pred_m - true_m) ** 2).sum()
        ss_tot = ((true_m - true_m.mean()) ** 2).sum()
        out.update({
            "dry_mass_median_abs_error_pct": round(float(np.median(np.abs(rel)) * 100), 2),
            "dry_mass_mean_error_pct": round(float(rel.mean() * 100), 2),
            "dry_mass_r2": round(float(1 - ss_res / ss_tot), 4),
        })
    return out


def plot_examples(field: dict, optics: Optics, result: dict, radius: float, out: Path):
    fig, axes = plt.subplots(2, 3, figsize=(13, 8.6))
    crop = slice(200, 264)
    ax = axes[0, 0]
    ax.imshow(field["sample"][crop, crop], cmap="gray")
    ax.set_title("Hologram (64 x 64 px crop)")

    ax = axes[0, 1]
    h = field["sample"].astype(float)
    spec = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(h - h.mean()))))
    n = optics.size
    ax.imshow(spec, cmap="magma", extent=(-0.5, 0.5, 0.5, -0.5))
    fy, fx = find_sideband(field["background"])
    ax.add_patch(Circle((fx, fy), radius, fill=False, ec=BLUE, lw=2))
    ax.set_title("Spectrum, window around the +1 lobe")
    ax.set_xlabel("cycles / pixel")
    ax.grid(False)

    ax = axes[0, 2]
    raw = reconstruct_phase(field["sample"], None, radius=radius, unwrap=False, level=False)
    ax.imshow(raw, cmap="twilight")
    ax.set_title("Phase without background or unwrapping")

    vmax = float(field["phase"].max())
    for ax, img, title in [(axes[1, 0], result["phase"], f"Reconstructed phase (RMSE {result['rmse']:.3f} rad)"),
                           (axes[1, 1], field["phase"], "True phase")]:
        im = ax.imshow(img, cmap="viridis", vmin=0, vmax=vmax)
        ax.set_title(title)
    fig.colorbar(im, ax=axes[1, :2], fraction=0.025, label="phase (rad)")

    ax = axes[1, 2]
    err = result["phase"] - field["phase"]
    im = ax.imshow(err, cmap="RdBu_r", vmin=-0.3, vmax=0.3)
    ax.set_title("Error (reconstructed - true)")
    fig.colorbar(im, ax=ax, fraction=0.046, label="rad")

    for ax in axes.ravel():
        if ax is not axes[0, 1]:
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
    fig.suptitle(f"Test field 0: {n * optics.pixel_um:.0f} x {n * optics.pixel_um:.0f} um, "
                 f"{field['labels'].max()} cells, {DEFAULT_PHOTONS} photons/pixel", fontweight="bold")
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)


def plot_tradeoff(curves: dict, chosen: float, out: Path):
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for color, (photons, values) in zip(SEQ, curves.items()):
        ax.plot(RADII, values, "o-", color=color, ms=4, lw=2, label=f"{photons} photons/px")
        best = int(np.argmin(values))
        ax.plot(RADII[best], values[best], "o", color=color, ms=9, mfc="none", mew=2)
    ax.set_yscale("log")
    ax.axvline(chosen, color=INK_2, ls="--", lw=1)
    ax.text(chosen + 0.002, ax.get_ylim()[1] * 0.9, f"chosen for {DEFAULT_PHOTONS} photons/px: {chosen}",
            color=INK_2, va="top", fontsize=9)
    ax.set_xlabel("window radius (cycles / pixel)")
    ax.set_ylabel("phase RMSE (rad)")
    ax.set_title("Wider windows keep more detail but let in more noise")
    ax.text(0.052, curves[PHOTON_LEVELS[0]][-1], "unwrapping fails\n(2 pi jumps)", color=INK_2, fontsize=9, va="center")
    ax.legend(frameon=False, fontsize=9)
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_mass(scores: list, out: Path):
    true_m = np.concatenate([s["true_mass"] for s in scores])
    pred_m = np.concatenate([s["pred_mass"] for s in scores])
    fig, ax = plt.subplots(figsize=(5, 5))
    lim = [0, max(true_m.max(), pred_m.max()) * 1.05]
    ax.plot(lim, lim, color=INK_2, lw=1, ls="--")
    ax.scatter(true_m, pred_m, s=16, color=BLUE, alpha=0.8)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("true dry mass (pg)")
    ax.set_ylabel("measured dry mass (pg)")
    ax.set_title(f"{len(true_m)} test cells")
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-test", type=int, default=20)
    parser.add_argument("--n-calib", type=int, default=8)
    args = parser.parse_args()
    results = HERE / "results"
    results.mkdir(exist_ok=True)

    # 1. Window radius: calibration fields only, at every photon level.
    curves = {}
    for photons in PHOTON_LEVELS:
        optics = Optics(photons=photons)
        fields = [simulate_field(optics, CALIB_SEED + i) for i in range(args.n_calib)]
        curves[photons] = [float(np.mean([rmse(reconstruct_phase(f["sample"], f["background"], radius=r),
                                                f["phase"]) for f in fields])) for r in RADII]
        print(f"calibration {photons:>5} photons: best radius {RADII[int(np.argmin(curves[photons]))]}")
    chosen = RADII[int(np.argmin(curves[DEFAULT_PHOTONS]))]
    (results / "settings.json").write_text(json.dumps({"radius": chosen, "photons": DEFAULT_PHOTONS}, indent=2))
    plot_tradeoff(curves, chosen, results / "window_tradeoff.png")

    # 2. Test fields with the chosen radius, plus ablations.
    optics = Optics(photons=DEFAULT_PHOTONS)
    fields = [simulate_field(optics, i) for i in range(args.n_test)]
    variants = {
        "full_pipeline": {},
        "no_background_hologram": {"background": False},
        "no_unwrapping": {"unwrap": False},
        "no_background_leveling": {"level": False},
    }
    metrics = {"radius": chosen, "photons_per_pixel": DEFAULT_PHOTONS, "test_fields": args.n_test}
    for name, kwargs in variants.items():
        scores = [score_field(f, optics, chosen, **kwargs) for f in fields]
        metrics[name] = summarize(scores)
        print(name, metrics[name])
        if name == "full_pipeline":
            full_scores = scores

    # 3. Same test seeds at other photon levels (each with its own best radius
    #    from calibration), to show how results degrade with less light.
    metrics["by_photon_level"] = {}
    for photons in PHOTON_LEVELS:
        radius = RADII[int(np.argmin(curves[photons]))]
        optics_p = Optics(photons=photons)
        scores = [score_field(simulate_field(optics_p, i), optics_p, radius) for i in range(args.n_test)]
        metrics["by_photon_level"][photons] = {"radius": radius, **summarize(scores)}

    (results / "metrics.json").write_text(json.dumps(metrics, indent=2))
    plot_examples(fields[0], optics, full_scores[0], chosen, results / "examples.png")
    plot_mass(full_scores, results / "dry_mass.png")
    print(f"wrote {results}/")


if __name__ == "__main__":
    main()

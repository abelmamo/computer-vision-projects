"""
Measures how well reconstruct.py recovers a cell's 3D refractive index, on
simulated cells where the truth is known, and writes:

  results/settings.json       Gerchberg-Papoulis iteration count chosen on calibration cells
  results/metrics.json        RI error per method, per cell region, per number of angles
  results/slices.png          xy and xz slices: truth, Born, Rytov, Rytov + constraint
  results/iterations.png      error against iteration count (calibration cells)
  results/angles.png          error against number of illumination angles (test cells)

Calibration cells (seeds 1000+) are used only to choose the iteration count;
test cells (seeds 0+) only for reporting. Each test cell is measured once
with 97 angles (on-axis + a ring of 96), and fewer angles are taken as
evenly spaced subsets of that ring.

    python evaluate.py --n-test 8 --n-calib 3
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402

from reconstruct import complex_phase, fill_spectrum, potential_to_ri  # noqa: E402
from simulate import Setup, make_cell, measure  # noqa: E402

HERE = Path(__file__).resolve().parent
CACHE = HERE / ".cache"
ITERATIONS = [0, 2, 5, 10, 20, 50, 100, 200]
RING_SIZES = [6, 12, 24, 48, 96]
MAIN_RING = 48
ALPHA = 0.19  # um^3/pg, refractive increment of protein
REGIONS = ["cytoplasm", "nucleus", "nucleoli", "lipid_droplets"]

BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1f9e6e"
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "text.color": INK,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.axisbelow": True, "font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold",
})


def measured_cell(seed: int, setup: Setup, ring: int) -> dict:
    """Simulated cell and its fields, cached on disk (the BPM is the slow part)."""
    path = CACHE / f"cell_{seed}_{ring}.npz"
    if path.exists():
        d = np.load(path)
        return {k: d[k] for k in d.files}
    rng = np.random.default_rng(seed)
    cell = make_cell(setup, rng)
    sample, background, k_in = measure(cell, setup, ring + 1, rng)
    out = {"ri": cell.ri, "sample": sample, "background": background, "k_in": k_in,
           **{f"mask_{k}": v for k, v in cell.masks.items()}}
    CACHE.mkdir(exist_ok=True)
    np.savez(path, **out)
    return out


def subset(cell: dict, ring: int) -> tuple:
    """On-axis field + every k-th field of the ring."""
    full = len(cell["k_in"]) - 1
    idx = [0] + list(range(1, full + 1, full // ring))
    return cell["sample"][idx], cell["background"][idx], cell["k_in"][idx]


class Reconstructor:
    """Keeps the measured spectrum so that every iteration count can be
    scored from one run of Gerchberg-Papoulis."""

    def __init__(self, sample, background, k_in, setup: Setup, method: str):
        phases = np.array([complex_phase(s, b, method) for s, b in zip(sample, background)])
        self.spectrum, self.measured = fill_spectrum(phases, k_in, setup.dx, setup.dz, setup.nz,
                                                     setup.wavelength, setup.n_medium, setup.na_objective)
        self.setup = setup
        self.coverage = float(self.measured.mean())

    def run(self, checkpoints):
        """Yields (iterations, RI volume) at each checkpoint."""
        s = self.setup
        f = np.fft.ifftn(self.spectrum).real
        done = 0
        for target in sorted(checkpoints):
            for _ in range(target - done):
                F = np.fft.fftn(np.maximum(f, 0))
                F[self.measured] = self.spectrum[self.measured]
                f = np.fft.ifftn(F).real
            done = target
            vol = np.maximum(f, 0) if target else f
            yield target, potential_to_ri(np.roll(vol, s.nz // 2, axis=0), s.wavelength, s.n_medium)


def score(ri: np.ndarray, cell: dict, setup: Setup) -> dict:
    true = cell["ri"]
    body = cell["mask_cell"]
    near = ndi.binary_dilation(body, iterations=int(round(1.0 / setup.dx)))  # cell + 1 um
    voxel = setup.dx * setup.dx * setup.dz
    out = {
        "rmse_near_cell": float(np.sqrt(((ri - true)[near] ** 2).mean())),
        "dry_mass_error_pct": float(((ri - setup.n_medium).sum() / (true - setup.n_medium).sum() - 1) * 100),
        "dry_mass_error_near_cell_pct": float(((ri - setup.n_medium)[near].sum()
                                               / (true - setup.n_medium)[near].sum() - 1) * 100),
        "dry_mass_true_pg": float((true - setup.n_medium).sum() * voxel / ALPHA),
    }
    for region in REGIONS:
        m = cell[f"mask_{region}"]
        out[f"mean_ri_error_{region}"] = float(ri[m].mean() - true[m].mean())
    return out


def average(scores: list) -> dict:
    keys = scores[0].keys()
    out = {k: float(np.mean([s[k] for s in scores])) for k in keys}
    for region in REGIONS:
        out[f"mean_abs_ri_error_{region}"] = float(np.mean([abs(s[f"mean_ri_error_{region}"]) for s in scores]))
    return {k: round(v, 5) for k, v in out.items()}


def plot_slices(cell: dict, recons: dict, setup: Setup, out: Path):
    nz, ny, nx = cell["ri"].shape
    zc = nz // 2
    yc = int(np.argmax(cell["mask_nucleoli"].sum(axis=(0, 2))))
    vmin, vmax = setup.n_medium, float(np.percentile(cell["ri"][cell["mask_cell"]], 99.5))
    panels = [("True RI", cell["ri"])] + list(recons.items())
    fig, axes = plt.subplots(2, len(panels), figsize=(3.4 * len(panels), 5.6),
                             gridspec_kw={"height_ratios": [ny, nz * setup.dz / setup.dx * 1.0]})
    extent_xy = (0, nx * setup.dx, ny * setup.dx, 0)
    extent_xz = (0, nx * setup.dx, nz * setup.dz, 0)
    for j, (title, vol) in enumerate(panels):
        im = axes[0, j].imshow(vol[zc], cmap="inferno", vmin=vmin, vmax=vmax, extent=extent_xy)
        axes[0, j].axhline(yc * setup.dx, color="white", lw=0.6, ls=":")
        axes[0, j].set_title(title, fontsize=11)
        axes[1, j].imshow(vol[:, yc], cmap="inferno", vmin=vmin, vmax=vmax, extent=extent_xz)
        for ax in axes[:, j]:
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
    axes[0, 0].set_ylabel("xy (focal plane)")
    axes[1, 0].set_ylabel("xz (dotted line)")
    cbar = fig.colorbar(im, ax=axes, fraction=0.015, pad=0.01)
    cbar.set_label("refractive index")
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)


def plot_line(xs, series: dict, xlabel: str, title: str, out: Path, xlog=False, mark=None):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for (label, ys), color in zip(series.items(), [BLUE, ORANGE, GREEN]):
        ax.plot(xs, ys, "o-", color=color, lw=2, ms=5, label=label)
    if mark is not None:
        ax.axvline(mark, color=INK_2, ls="--", lw=1)
    if xlog:
        ax.set_xscale("symlog", linthresh=1)
        ax.set_xlim(-0.2, xs[-1] * 1.15)
    ax.set_xticks(xs)
    ax.set_xticklabels([str(x) for x in xs])
    ax.set_xlabel(xlabel)
    ax.set_ylabel("RI RMSE within 1 um of the cell")
    ax.set_title(title)
    ax.legend(frameon=False)
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-test", type=int, default=8)
    parser.add_argument("--n-calib", type=int, default=3)
    args = parser.parse_args()
    setup = Setup()
    results = HERE / "results"
    results.mkdir(exist_ok=True)

    # 1. Iteration count, on calibration cells.
    curve = {it: [] for it in ITERATIONS}
    for seed in range(1000, 1000 + args.n_calib):
        cell = measured_cell(seed, setup, MAIN_RING)
        rec = Reconstructor(cell["sample"], cell["background"], cell["k_in"], setup, "rytov")
        for it, ri in rec.run(ITERATIONS):
            curve[it].append(score(ri, cell, setup)["rmse_near_cell"])
        print(f"calibration cell {seed}: done")
    calib_rmse = [float(np.mean(curve[it])) for it in ITERATIONS]
    chosen = ITERATIONS[int(np.argmin(calib_rmse))]
    (results / "settings.json").write_text(json.dumps({"iterations": chosen, "angles": MAIN_RING + 1}, indent=2))
    plot_line(ITERATIONS, {"calibration cells": calib_rmse}, "Gerchberg-Papoulis iterations",
              "A few iterations fill the missing cone; many amplify noise", results / "iterations.png",
              xlog=True, mark=chosen)
    print("chosen iterations", chosen)

    # 2. Test cells: methods at 49 angles, and Rytov variants against the number of angles.
    methods = {"born_direct": [], "rytov_direct": [], "rytov_constrained": []}
    by_angles = {ring: {"rytov_direct": [], "rytov_constrained": []} for ring in RING_SIZES}
    example = None
    coverage = {ring: [] for ring in RING_SIZES}
    for seed in range(args.n_test):
        cell = measured_cell(seed, setup, max(RING_SIZES))
        for ring in RING_SIZES:
            sample, background, k_in = subset(cell, ring)
            rec = Reconstructor(sample, background, k_in, setup, "rytov")
            coverage[ring].append(rec.coverage)
            rytov = dict(rec.run([0, chosen]))
            by_angles[ring]["rytov_direct"].append(score(rytov[0], cell, setup))
            by_angles[ring]["rytov_constrained"].append(score(rytov[chosen], cell, setup))
            if ring == MAIN_RING:
                born = dict(Reconstructor(sample, background, k_in, setup, "born").run([0]))[0]
                methods["born_direct"].append(score(born, cell, setup))
                methods["rytov_direct"].append(by_angles[ring]["rytov_direct"][-1])
                methods["rytov_constrained"].append(by_angles[ring]["rytov_constrained"][-1])
                if seed == 0:
                    example = {"Born": born, "Rytov": rytov[0], f"Rytov + {chosen} iterations": rytov[chosen]}
        print(f"test cell {seed}: done")

    metrics = {
        "test_cells": args.n_test, "angles": MAIN_RING + 1, "iterations": chosen,
        "noise": setup.noise, "na_objective": setup.na_objective, "na_illumination": setup.na_illumination,
        "methods": {name: average(scores) for name, scores in methods.items()},
        "by_angles": {ring + 1: {"fourier_coverage": round(float(np.mean(coverage[ring])), 5),
                                 **{name: average(scores) for name, scores in v.items()}}
                      for ring, v in by_angles.items()},
        "calibration_curve": dict(zip(ITERATIONS, [round(x, 5) for x in calib_rmse])),
    }
    (results / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics["methods"], indent=2))

    plot_slices(measured_cell(0, setup, max(RING_SIZES)), example, setup, results / "slices.png")
    angle_counts = [r + 1 for r in RING_SIZES]
    plot_line(angle_counts,
              {"Rytov, direct": [metrics["by_angles"][a]["rytov_direct"]["rmse_near_cell"] for a in angle_counts],
               f"Rytov + {chosen} iterations": [metrics["by_angles"][a]["rytov_constrained"]["rmse_near_cell"]
                                                for a in angle_counts]},
              "illumination angles", "Past about 25 angles, more angles barely help", results / "angles.png")
    print(f"wrote {results}/")


if __name__ == "__main__":
    main()

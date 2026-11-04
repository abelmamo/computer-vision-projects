"""
Scores every step of the pipeline against the simulation's ground truth and
writes:

  results/settings.json   thresholds chosen on the calibration movies
  results/metrics.json    motion, neuron detection and spike inference results
  results/detection.png   mean image vs correlation image, with detected neurons
  results/traces.png      dF/F traces with true and inferred spikes
  results/motion.png      true and estimated motion for one test movie
  results/spike_cnn.pt    the trained spike network (15,745 parameters)

Three disjoint sets of simulated movies (different random seeds):
  training     seeds 2000+  only to train the spike CNN
  calibration  seeds 1000+  only to choose thresholds
  test         seeds 0+     only for the reported numbers

    python evaluate.py --n-test 10 --n-calib 4 --n-train 8
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402
from scipy.ndimage import gaussian_filter1d  # noqa: E402
from skimage.segmentation import find_boundaries  # noqa: E402

import spike_cnn  # noqa: E402
from pipeline import (correlation_image, deconvolve, detect_rois, events_to_counts,  # noqa: E402
                      extract_traces, motion_correct, noise_sigma)
from simulate import Recording, simulate_movie  # noqa: E402

HERE = Path(__file__).resolve().parent
CACHE = HERE / ".cache"
PEAK_Z = [2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0]   # ROI sets cached with traces
DETECTION_GRID = [1.0, 1.5] + PEAK_Z         # thresholds tried for detection alone
TOLERANCE = 2  # frames (133 ms at 15 Hz) for a spike to count as found
MATCH_PX = 4.0

BLUE, ORANGE, GREEN, RED = "#2a78d6", "#eb6834", "#1f9e6e", "#d64545"
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "text.color": INK,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.axisbelow": True, "font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold",
})


# ---------- processing (cached per movie) ----------

def match_rois(labels: np.ndarray, centers: np.ndarray, max_dist: float = MATCH_PX):
    """One-to-one matching of ROI centroids to true neuron centers (Hungarian)."""
    if labels.max() == 0:
        return []
    cm = np.array(ndi.center_of_mass(np.ones_like(labels), labels, range(1, labels.max() + 1)))
    dist = np.linalg.norm(cm[:, None] - centers[None], axis=2)
    rows, cols = linear_sum_assignment(dist)
    keep = dist[rows, cols] < max_dist
    return [(int(r), int(c)) for r, c in zip(rows[keep], cols[keep])]


def process(seed: int, rec: Recording) -> dict:
    path = CACHE / f"movie_{seed}.npz"
    if path.exists():
        return dict(np.load(path, allow_pickle=True))
    sim = simulate_movie(rec, seed)
    corrected, applied = motion_correct(sim["movie"])
    # After correction every frame sits at the true position + a constant offset.
    offset = (sim["shifts"] + applied).mean(axis=0)
    residual = sim["shifts"] + applied - offset
    centers = sim["centers"] + offset
    corr = correlation_image(corrected, rec.fps)
    mean_img = corrected.mean(axis=0)
    out = {
        "true_shifts": sim["shifts"], "applied_shifts": applied,
        "shift_rmse": np.sqrt((residual ** 2).sum(axis=1).mean()),
        "motion_rms": np.sqrt(((sim["shifts"] - sim["shifts"].mean(0)) ** 2).sum(axis=1).mean()),
        "centers": centers, "footprints": sim["footprints"], "spikes": sim["spikes"],
        "corr": corr, "mean_img": mean_img, "offset": offset,
    }
    for z in PEAK_Z:
        for name, img in (("corr", corr), ("mean", mean_img)):
            labels = detect_rois(img, peak_z=z)
            out[f"labels_{name}_{z}"] = labels
            out[f"pairs_{name}_{z}"] = np.array(match_rois(labels, centers), dtype=np.int64).reshape(-1, 2)
        out[f"traces_corr_{z}"] = extract_traces(corrected, out[f"labels_corr_{z}"], rec.fps)
    CACHE.mkdir(exist_ok=True)
    np.savez_compressed(path, **out)
    return out


# ---------- metrics ----------

def prf(tp: int, n_pred: int, n_true: int) -> dict:
    p, r = tp / max(n_pred, 1), tp / max(n_true, 1)
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(2 * p * r / max(p + r, 1e-9), 4),
            "matched": tp, "predicted": n_pred, "true": n_true}


def rois(movie: dict, name: str, z: float):
    """(labels, matched pairs); from the cache when available."""
    if f"labels_{name}_{z}" in movie:
        return movie[f"labels_{name}_{z}"], movie[f"pairs_{name}_{z}"]
    labels = detect_rois(movie["corr"] if name == "corr" else movie["mean_img"], peak_z=z)
    return labels, np.array(match_rois(labels, movie["centers"]), dtype=np.int64).reshape(-1, 2)


def detection_score(movies: list, name: str, z: float) -> dict:
    found = [rois(m, name, z) for m in movies]
    tp = sum(len(pairs) for _, pairs in found)
    n_pred = sum(int(labels.max()) for labels, _ in found)
    n_true = sum(len(m["centers"]) for m in movies)
    return prf(tp, n_pred, n_true)


def spike_times(counts: np.ndarray) -> np.ndarray:
    idx = np.nonzero(counts)[0]
    return np.repeat(idx, counts[idx].astype(int))


def match_spikes(pred: np.ndarray, true: np.ndarray, tol: int = TOLERANCE) -> int:
    """Greedy one-to-one matching of spike times within +-tol frames."""
    p, t = spike_times(pred), spike_times(true)
    used = np.zeros(len(t), dtype=bool)
    tp = 0
    for x in p:
        cand = np.nonzero(~used & (np.abs(t - x) <= tol))[0]
        if len(cand):
            used[cand[np.argmin(np.abs(t[cand] - x))]] = True
            tp += 1
    return tp


def spike_score(preds: list, trues: list) -> dict:
    tp = sum(match_spikes(p, t) for p, t in zip(preds, trues))
    out = prf(tp, int(sum(p.sum() for p in preds)), int(sum(t.sum() for t in trues)))
    corrs = [np.corrcoef(gaussian_filter1d(p, 2), gaussian_filter1d(t, 2))[0, 1]
             for p, t in zip(preds, trues) if p.sum() > 0 and t.sum() > 0]
    out["median_correlation"] = round(float(np.median(corrs)), 4) if corrs else 0.0
    return out


def spike_dataset(movies: list, z: float):
    traces, spikes = [], []
    for m in movies:
        for r, c in m[f"pairs_corr_{z}"]:
            traces.append(m[f"traces_corr_{z}"][r])
            spikes.append(m["spikes"][c])
    return traces, spikes


# ---------- spike methods ----------

def derivative_method(trace, threshold):
    d = np.diff(gaussian_filter1d(trace, 1), prepend=trace[0])
    sigma = np.median(np.abs(d - np.median(d))) * 1.4826 + 1e-9
    return events_to_counts(d / sigma, threshold)


def oasis_method(trace, lam_sigma, threshold):
    return events_to_counts(deconvolve(trace, lam_sigma) / noise_sigma(trace), threshold)


def cnn_method(model, trace, threshold):
    return events_to_counts(spike_cnn.predict_rate(model, trace), threshold, unit=1.0)


def tune(method, grid, traces, trues):
    best = max(grid, key=lambda params: spike_score([method(t, *params) for t in traces], trues)["f1"])
    return best


# ---------- figures ----------

def plot_detection(movie: dict, z_corr: float, z_mean: float, out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.2))
    true_outline = np.zeros(movie["corr"].shape, bool)
    for fp, (dy, dx) in zip(movie["footprints"], [movie["offset"]] * len(movie["footprints"])):
        true_outline |= find_boundaries(ndi.shift(fp, (dy, dx), order=1) > 0.3)
    for ax, name, z, title in [(axes[0], "mean", z_mean, "Mean image"), (axes[1], "corr", z_corr, "Correlation image")]:
        img = movie["mean_img"] if name == "mean" else movie["corr"]
        lo, hi = np.percentile(img, [1, 99.7])
        ax.imshow(img, cmap="gray", vmin=lo, vmax=hi)
        labels, pairs = rois(movie, name, z)
        ax.imshow(np.ma.masked_where(~true_outline, true_outline), cmap="Greens", vmin=0, vmax=1.2, alpha=0.9)
        matched = {int(r) + 1 for r, _ in pairs}
        for k in range(1, labels.max() + 1):
            color = BLUE if k in matched else RED
            ax.contour(labels == k, levels=[0.5], colors=[color], linewidths=1.4)
        found = {int(c) for _, c in pairs}
        missed = [c for c in range(len(movie["centers"])) if c not in found]
        if missed:
            cy, cx = movie["centers"][missed].T
            ax.plot(cx, cy, "x", color=ORANGE, ms=9, mew=2.5)
        ax.set_title(f"{title}: {len(pairs)} of {len(movie['centers'])} neurons found, "
                     f"{labels.max() - len(pairs)} false")
        ax.set_axis_off()
    fig.text(0.5, 0.02, "green = true outline    blue = detected and correct    red = false detection    "
             "orange x = missed neuron", ha="center", color=INK_2)
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)


def plot_traces(movie: dict, z: float, model, settings: dict, fps: float, out: Path):
    pairs = movie[f"pairs_corr_{z}"]
    traces = movie[f"traces_corr_{z}"]
    rates = movie["spikes"].sum(axis=1)
    order = sorted(pairs, key=lambda p: rates[p[1]])
    picks = [order[int(i)] for i in np.linspace(len(order) * 0.3, len(order) - 1, 5)]
    t = np.arange(traces.shape[1]) / fps
    window = (t >= 20) & (t < 50)
    fig, axes = plt.subplots(len(picks), 1, figsize=(12, 2.0 * len(picks)), sharex=True)
    for ax, (r, c) in zip(axes, picks):
        tr = traces[r]
        ax.plot(t[window], tr[window], color=INK_2, lw=1)
        top = tr[window].max()
        rows = [("true", movie["spikes"][c], GREEN),
                ("OASIS", oasis_method(tr, *settings["oasis"]), BLUE),
                ("CNN", cnn_method(model, tr, settings["cnn"][0]), ORANGE)]
        for i, (name, counts, color) in enumerate(rows):
            idx = np.nonzero(counts[window])[0]
            y = top * (1.15 + 0.17 * i)
            ax.vlines(t[window][idx], y, y + top * 0.12, color=color, lw=1.6)
            ax.text(t[window][0] - 0.3, y + top * 0.06, name, color=color, ha="right", va="center", fontsize=8)
        ax.set_ylabel("dF/F")
        ax.set_title(f"neuron {c}: {int(rates[c])} spikes in 80 s", fontsize=10, loc="left")
    axes[-1].set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)


def plot_motion(movie: dict, fps: float, out: Path):
    true = movie["true_shifts"] - movie["true_shifts"].mean(0)
    est = -movie["applied_shifts"] - (-movie["applied_shifts"]).mean(0)
    t = np.arange(len(true)) / fps
    fig, axes = plt.subplots(2, 1, figsize=(12, 4.8), sharex=True)
    for ax, i, name in [(axes[0], 0, "vertical"), (axes[1], 1, "horizontal")]:
        ax.plot(t, true[:, i], color=INK_2, lw=2.2, label="true")
        ax.plot(t, est[:, i], color=ORANGE, lw=1, label="estimated")
        ax.set_ylabel(f"{name} (px)")
    axes[0].legend(frameon=False, ncol=2, loc="upper right")
    axes[0].set_title(f"Motion, test movie 0: residual error {float(movie['shift_rmse']):.3f} px RMS "
                      f"(motion itself {float(movie['motion_rms']):.2f} px RMS)")
    axes[1].set_xlabel("time (s)")
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-test", type=int, default=10)
    parser.add_argument("--n-calib", type=int, default=4)
    parser.add_argument("--n-train", type=int, default=8)
    parser.add_argument("--cnn-steps", type=int, default=2000)
    args = parser.parse_args()
    rec = Recording()
    results = HERE / "results"
    results.mkdir(exist_ok=True)
    torch.set_num_threads(max(1, torch.get_num_threads()))

    def load(seeds, label):
        movies = []
        for s in seeds:
            movies.append(process(s, rec))
            print(f"{label} movie {s}: done")
        return movies

    calib = load(range(1000, 1000 + args.n_calib), "calibration")
    train_movies = load(range(2000, 2000 + args.n_train), "training")
    test = load(range(args.n_test), "test")

    # Neuron detection thresholds, chosen on calibration movies.
    z_corr = max(DETECTION_GRID, key=lambda z: detection_score(calib, "corr", z)["f1"])
    z_mean = max(DETECTION_GRID, key=lambda z: detection_score(calib, "mean", z)["f1"])
    assert z_corr in PEAK_Z, "add the chosen threshold to PEAK_Z and clear .cache/ to extract its traces"

    # Spike CNN, trained on the training movies' extracted traces.
    tr_x, tr_y = spike_dataset(train_movies, z_corr)
    print(f"training spike CNN on {len(tr_x)} traces")
    model = spike_cnn.train(tr_x, tr_y, steps=args.cnn_steps)
    torch.save(model.state_dict(), results / "spike_cnn.pt")

    # Spike thresholds, chosen on calibration movies.
    cal_x, cal_y = spike_dataset(calib, z_corr)
    thresholds = [0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]
    settings = {
        "detection": {"correlation_peak_z": z_corr, "mean_image_peak_z": z_mean},
        "derivative": list(tune(derivative_method, [(th,) for th in thresholds], cal_x, cal_y)),
        "oasis": list(tune(oasis_method, [(lam, th) for lam in (0.0, 2.0, 4.0, 8.0, 12.0, 16.0, 24.0) for th in thresholds], cal_x, cal_y)),
        "cnn": list(tune(lambda t, th: cnn_method(model, t, th), [(th,) for th in (0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5)],
                         cal_x, cal_y)),
    }
    (results / "settings.json").write_text(json.dumps({
        "detection": settings["detection"],
        "oasis": {"lam_sigma": settings["oasis"][0], "threshold_sigma": settings["oasis"][1]},
        "derivative": {"threshold_sigma": settings["derivative"][0]},
        "cnn": {"threshold": settings["cnn"][0]},
    }, indent=2))
    print("settings", settings)

    # Test set.
    te_x, te_y = spike_dataset(test, z_corr)
    metrics = {
        "test_movies": args.n_test, "neurons_per_movie": rec.n_neurons, "frames": rec.frames, "fps": rec.fps,
        "motion": {
            "residual_rmse_px": round(float(np.mean([m["shift_rmse"] for m in test])), 4),
            "motion_rms_px": round(float(np.mean([m["motion_rms"] for m in test])), 4),
        },
        "detection": {
            "correlation_image": detection_score(test, "corr", z_corr),
            "mean_image": detection_score(test, "mean", z_mean),
        },
        "spikes": {
            "neurons_scored": len(te_x),
            "derivative_threshold": spike_score([derivative_method(t, *settings["derivative"]) for t in te_x], te_y),
            "oasis_deconvolution": spike_score([oasis_method(t, *settings["oasis"]) for t in te_x], te_y),
            "cnn": spike_score([cnn_method(model, t, *settings["cnn"]) for t in te_x], te_y),
        },
    }
    (results / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

    plot_detection(test[0], z_corr, z_mean, results / "detection.png")
    plot_traces(test[0], z_corr, model, settings, rec.fps, results / "traces.png")
    plot_motion(test[0], rec.fps, results / "motion.png")
    print(f"wrote {results}/")


if __name__ == "__main__":
    main()

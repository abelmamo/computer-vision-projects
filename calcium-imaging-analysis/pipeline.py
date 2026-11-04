"""
Calcium imaging pipeline: from a raw two-photon movie to neurons and spikes.

  1. Motion correction. Each frame is aligned to a reference image by phase
     cross-correlation (sub-pixel), then the reference is rebuilt from the
     aligned movie and the alignment is run once more.
  2. Neuron detection. Neurons are found by what they do, not how they look:
     pixels of the same neuron rise and fall together, so the "correlation
     image" (each pixel's correlation with its neighbors over time) is bright
     on active cells and dark on the haze between them. Peaks of that image
     seed a watershed that outlines each neuron.
  3. Traces. Each neuron's fluorescence is the mean over its pixels, minus
     0.7 x the surrounding neuropil ring, turned into dF/F with a running
     baseline (8th percentile over 30 s), which also absorbs photobleaching.
  4. Spikes. OASIS deconvolution (Friedrich et al., 2017): find the
     non-negative spike train that, convolved with an exponential decay,
     best fits the trace, with an L1 penalty for sparsity.

    python pipeline.py movie.tif --fps 15            # OASIS spikes
    python pipeline.py movie.tif --fps 15 --cnn      # spike CNN (results/spike_cnn.pt)
writes outputs/rois_<name>.png, outputs/traces_<name>.npz
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.ndimage import percentile_filter, uniform_filter1d
from skimage.feature import peak_local_max
from skimage.registration import phase_cross_correlation
from skimage.segmentation import watershed

HERE = Path(__file__).resolve().parent


# ---------- 1. motion correction ----------

def _shift_frame(frame: np.ndarray, shift) -> np.ndarray:
    """Sub-pixel shift in the Fourier domain (no blurring from interpolation)."""
    f = ndi.fourier_shift(np.fft.fftn(frame), shift)
    return np.fft.ifftn(f).real


def estimate_shifts(movie: np.ndarray, reference: np.ndarray, upsample: int = 10) -> np.ndarray:
    ref = ndi.gaussian_filter(reference, 1)
    out = np.empty((len(movie), 2), dtype=np.float32)
    for t, frame in enumerate(movie):
        out[t], _, _ = phase_cross_correlation(ref, ndi.gaussian_filter(frame.astype(np.float32), 1),
                                               upsample_factor=upsample, normalization=None)
    return out


def motion_correct(movie: np.ndarray, iterations: int = 2):
    """Returns (corrected movie as float32, per-frame shifts applied)."""
    movie = movie.astype(np.float32)
    reference = movie[: min(200, len(movie))].mean(axis=0)
    for _ in range(iterations):
        shifts = estimate_shifts(movie, reference)
        corrected = np.stack([_shift_frame(f, s) for f, s in zip(movie, shifts)]).astype(np.float32)
        reference = corrected.mean(axis=0)
    return corrected, shifts


# ---------- 2. neuron detection ----------

def highpass(movie: np.ndarray, fps: float, window_s: float = 2.0) -> np.ndarray:
    """Removes slow changes (bleaching, haze) so that correlations reflect activity."""
    smooth = uniform_filter1d(movie, size=max(3, int(window_s * fps)), axis=0)
    hp = movie - smooth
    hp -= hp.mean(axis=0)
    hp /= hp.std(axis=0) + 1e-6
    return hp


def correlation_image(movie: np.ndarray, fps: float, temporal_bin: int = 2) -> np.ndarray:
    """Mean correlation of each pixel's activity with its 8 neighbors."""
    T = (len(movie) // temporal_bin) * temporal_bin
    binned = movie[:T].reshape(-1, temporal_bin, *movie.shape[1:]).mean(axis=1)
    z = highpass(binned, fps / temporal_bin)
    kernel = np.ones((1, 3, 3), dtype=np.float32)
    kernel[0, 1, 1] = 0
    neighbor_sum = ndi.convolve(z, kernel, mode="constant")
    count = ndi.convolve(np.ones(z.shape[1:], np.float32), kernel[0], mode="constant")
    return (z * neighbor_sum).mean(axis=0) / count


def detect_rois(image: np.ndarray, min_distance: int = 4, max_radius: float = 8.0,
                peak_z: float = 3.0, mask_z: float = 1.0, min_area: int = 20) -> np.ndarray:
    """Seeded watershed on an image where neurons are bright (correlation
    image, or any baseline such as the mean image). Thresholds are in robust
    z-units of the image (median / MAD), so they work across recordings."""
    smooth = ndi.gaussian_filter(image, 1)
    med = np.median(smooth)
    mad = np.median(np.abs(smooth - med)) * 1.4826 + 1e-9
    z = (smooth - med) / mad
    peaks = peak_local_max(z, min_distance=min_distance, threshold_abs=peak_z, exclude_border=2)
    markers = np.zeros(image.shape, dtype=np.int32)
    markers[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
    # Each ROI may extend at most max_radius from its seed.
    near_seed = ndi.distance_transform_edt(markers == 0) <= max_radius
    labels = watershed(-z, markers, mask=(z > mask_z) & near_seed)
    sizes = np.bincount(labels.ravel())
    small = np.nonzero(sizes < min_area)[0]
    labels[np.isin(labels, small[small > 0])] = 0
    # Renumber 1..n, keeping the watershed split between touching ROIs.
    kept = np.unique(labels[labels > 0])
    lookup = np.zeros(labels.max() + 1, dtype=np.int32)
    lookup[kept] = np.arange(1, len(kept) + 1)
    return lookup[labels]


# ---------- 3. traces ----------

def neuropil_masks(labels: np.ndarray, inner: int = 2, outer: int = 8) -> list:
    all_rois = ndi.binary_dilation(labels > 0, iterations=inner)
    masks = []
    for k in range(1, labels.max() + 1):
        roi = labels == k
        ring = ndi.binary_dilation(roi, iterations=outer) & ~ndi.binary_dilation(roi, iterations=inner)
        masks.append(ring & ~all_rois)
    return masks


def extract_traces(movie: np.ndarray, labels: np.ndarray, fps: float, neuropil_coef: float = 0.7,
                   baseline_s: float = 30.0, baseline_pct: float = 8) -> np.ndarray:
    """dF/F traces, shape (n_rois, frames)."""
    flat = movie.reshape(len(movie), -1)
    rings = neuropil_masks(labels)
    traces = []
    for k in range(1, labels.max() + 1):
        f = flat[:, (labels == k).ravel()].mean(axis=1)
        ring = rings[k - 1].ravel()
        f_np = flat[:, ring].mean(axis=1) if ring.any() else np.zeros_like(f)
        f = f - neuropil_coef * f_np
        f0 = percentile_filter(ndi.uniform_filter1d(f, 3), baseline_pct, size=int(baseline_s * fps), mode="nearest")
        f0 = np.maximum(f0, 0.1 * np.abs(f).mean() + 1e-6)
        traces.append((f - f0) / f0)
    return np.array(traces, dtype=np.float32)


# ---------- 4. spikes ----------

def noise_sigma(trace: np.ndarray) -> float:
    """Noise level from the high-frequency part of the trace (robust to spikes)."""
    d = np.diff(trace)
    return float(np.median(np.abs(d - np.median(d))) * 1.4826 / np.sqrt(2))


def estimate_decay(trace: np.ndarray, lo: float = 0.80, hi: float = 0.98) -> float:
    """AR(1) coefficient from the autocovariance at lags 1 and 2 (lag 0 has the noise)."""
    y = trace - trace.mean()
    c1, c2 = (y[1:] * y[:-1]).mean(), (y[2:] * y[:-2]).mean()
    g = c2 / c1 if c1 > 0 else hi
    return float(np.clip(g, lo, hi))


def oasis_ar1(y: np.ndarray, g: float, lam: float = 0.0) -> tuple:
    """OASIS for AR(1): min 1/2 ||c - y||^2 + lam * sum(s), s[t] = c[t] - g c[t-1] >= 0.
    Returns (denoised calcium c, spikes s)."""
    T = len(y)
    y = y.astype(np.float64) - lam * (1 - g)
    y[-1] = y[-1] + lam * (1 - g) - lam
    v = np.empty(T)
    w = np.empty(T)
    start = np.empty(T, dtype=np.int64)
    length = np.empty(T, dtype=np.int64)
    n = 0
    for t in range(T):
        v[n], w[n], start[n], length[n] = y[t], 1.0, t, 1
        n += 1
        while n > 1 and v[n - 2] * g ** length[n - 2] > v[n - 1]:
            gl = g ** length[n - 2]
            ww = w[n - 2] + w[n - 1] * gl * gl
            v[n - 2] = (w[n - 2] * v[n - 2] + w[n - 1] * gl * v[n - 1]) / ww
            w[n - 2] = ww
            length[n - 2] += length[n - 1]
            n -= 1
    c = np.empty(T)
    for i in range(n):
        val = max(v[i], 0.0)
        c[start[i]: start[i] + length[i]] = val * g ** np.arange(length[i])
    s = np.empty(T)
    s[0] = c[0]
    s[1:] = c[1:] - g * c[:-1]
    return c, np.maximum(s, 0)


def deconvolve(trace: np.ndarray, lam_sigma: float = 1.0, g: float | None = None) -> np.ndarray:
    """Spike amplitudes per frame (in dF/F units). lam is set in units of the noise."""
    baseline = np.percentile(trace, 20)
    y = trace - baseline
    sigma = noise_sigma(trace)
    g = estimate_decay(trace) if g is None else g
    _, s = oasis_ar1(y, g, lam=lam_sigma * sigma)
    return s


def detect_events(score: np.ndarray, threshold: float, min_separation: int = 1) -> np.ndarray:
    """Frames where `score` exceeds the threshold and is a local maximum.
    Returns a per-frame count (0 or 1)."""
    above = score > threshold
    peak = above & (score >= ndi.maximum_filter1d(score, 2 * min_separation + 1))
    return peak.astype(np.float32)


def events_to_counts(score: np.ndarray, threshold: float, unit: float | None = None) -> np.ndarray:
    """Turns a per-frame spike score into spike counts. Events are local maxima
    above the threshold. Each event's size is the score summed over +-1 frame;
    dividing by the size of a single spike (`unit`, by default the median event
    size, since most events are single spikes) gives the number of spikes."""
    events = np.nonzero(detect_events(score, threshold))[0]
    counts = np.zeros_like(score, dtype=np.float32)
    if len(events) == 0:
        return counts
    window = ndi.uniform_filter1d(score, 3, mode="constant") * 3
    size = window[events]
    unit = float(np.median(size)) if unit is None else unit
    counts[events] = np.maximum(1, np.round(size / max(unit, 1e-9)))
    return counts


def infer_spikes(trace: np.ndarray, lam_sigma: float, threshold_sigma: float) -> np.ndarray:
    """OASIS deconvolution, then events and spike counts. Returns counts per frame."""
    sigma = noise_sigma(trace)
    return events_to_counts(deconvolve(trace, lam_sigma) / sigma, threshold_sigma)


def load_settings() -> dict:
    path = HERE / "results" / "settings.json"
    if path.exists():
        return json.loads(path.read_text())
    return {"detection": {"correlation_peak_z": 2.0}, "oasis": {"lam_sigma": 12.0, "threshold_sigma": 1.0},
            "cnn": {"threshold": 0.1}}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("movie")
    parser.add_argument("--fps", type=float, default=15.0)
    parser.add_argument("--cnn", action="store_true", help="infer spikes with the trained 1D CNN")
    parser.add_argument("--out-dir", default="outputs")
    args = parser.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import tifffile
    from skimage.segmentation import find_boundaries

    movie = tifffile.imread(args.movie)
    corrected, shifts = motion_correct(movie)
    corr = correlation_image(corrected, args.fps)
    settings = load_settings()
    labels = detect_rois(corr, peak_z=settings["detection"]["correlation_peak_z"])
    traces = extract_traces(corrected, labels, args.fps)
    if args.cnn:
        import torch

        import spike_cnn

        model = spike_cnn.SpikeCNN()
        model.load_state_dict(torch.load(HERE / "results" / "spike_cnn.pt", map_location="cpu"))
        model.eval()
        th = settings["cnn"]["threshold"]
        spikes = np.array([events_to_counts(spike_cnn.predict_rate(model, tr), th, unit=1.0) for tr in traces])
    else:
        o = settings["oasis"]
        spikes = np.array([infer_spikes(tr, o["lam_sigma"], o["threshold_sigma"]) for tr in traces])

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    name = Path(args.movie).stem
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(corr, cmap="gray")
    edges = np.ma.masked_where(~find_boundaries(labels), labels)
    ax.imshow(edges, cmap="autumn", interpolation="nearest")
    ax.set_axis_off()
    fig.savefig(out / f"rois_{name}.png", dpi=120, bbox_inches="tight")
    np.savez_compressed(out / f"traces_{name}.npz", dff=traces, spikes=spikes, labels=labels,
                        shifts=shifts, correlation_image=corr)
    print(f"{labels.max()} neurons, {int(spikes.sum())} spikes -> {out}/")


if __name__ == "__main__":
    main()

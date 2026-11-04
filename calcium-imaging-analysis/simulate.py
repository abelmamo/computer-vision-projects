"""
Simulates a two-photon calcium imaging movie of a field of neurons, with the
ground truth kept: every neuron's footprint, spike train and the per-frame
motion of the brain.

The model follows how a GCaMP recording is formed:
  - spikes: each neuron fires as a Poisson process whose rate drifts slowly
    (so there are quiet stretches and bursts), at 0.05 to 1.5 Hz on average;
  - calcium: each spike adds a fixed jump that decays exponentially,
    c[t] = g * c[t-1] + spikes[t], with a decay time of 0.4 to 1.0 s;
  - fluorescence: a ring-shaped soma (the indicator stays out of the nucleus),
    resting brightness plus amplitude * calcium;
  - neuropil: an out-of-focus haze over the whole field whose brightness
    follows the population activity, so it contaminates every cell's signal;
  - photobleaching: the whole movie dims by about 10 percent;
  - motion: the tissue shifts by up to a few pixels (slow drift plus jitter
    from breathing and heartbeat);
  - camera: photon (Poisson) noise.

    python simulate.py --out sample_data --seed 1
writes movie.tif (frames x height x width, uint16) and truth.npz.
"""
import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, shift as nd_shift


@dataclass
class Recording:
    size: int = 160            # pixels per side
    frames: int = 1200
    fps: float = 15.0
    n_neurons: int = 40
    photons: float = 6.0       # photons per pixel per frame at resting neuron brightness
    max_motion_px: float = 3.0


def ring_footprint(size, cy, cx, radius, rng):
    y, x = np.mgrid[0:size, 0:size]
    a = radius * rng.uniform(0.85, 1.15)
    b = radius * rng.uniform(0.85, 1.15)
    angle = rng.uniform(0, np.pi)
    c, s = np.cos(angle), np.sin(angle)
    xr, yr = (x - cx) * c + (y - cy) * s, -(x - cx) * s + (y - cy) * c
    r = np.sqrt((xr / a) ** 2 + (yr / b) ** 2)
    soma = np.clip(1.3 - r, 0, 1) ** 0.5 * (r < 1.15)
    nucleus = np.exp(-(r / 0.5) ** 2)
    fp = gaussian_filter(soma * (1 - 0.6 * nucleus), 0.7)
    return fp / fp.max()


def spike_trains(n, frames, fps, rng):
    mean_rate = np.exp(rng.uniform(np.log(0.05), np.log(1.5), n))  # Hz
    # Slowly varying rate (log-normal modulation, ~2 s correlation time).
    modulation = gaussian_filter1d(rng.normal(0, 1, (n, frames)), 2 * fps, axis=1)
    modulation /= modulation.std(axis=1, keepdims=True)
    rate = mean_rate[:, None] * np.exp(1.0 * modulation - 0.5)
    return rng.poisson(rate / fps).astype(np.float32), mean_rate


def motion_trace(frames, fps, max_px, rng):
    drift = np.cumsum(rng.normal(0, 0.05, (frames, 2)), axis=0)
    drift = gaussian_filter1d(drift, 3 * fps, axis=0)
    t = np.arange(frames) / fps
    breathing = 0.6 * np.sin(2 * np.pi * rng.uniform(0.3, 0.6) * t + rng.uniform(0, 6.3))
    jitter = gaussian_filter1d(rng.normal(0, 0.5, (frames, 2)), 0.7, axis=0)
    shifts = drift - drift.mean(axis=0) + jitter
    shifts[:, 0] += breathing
    scale = np.abs(shifts).max() / max_px
    return (shifts / max(scale, 1.0)).astype(np.float32)  # (frames, 2): dy, dx


def simulate_movie(rec: Recording, seed: int):
    rng = np.random.default_rng(seed)
    size, T = rec.size, rec.frames

    # Neuron positions: centers at least 9 px apart (neighbors can touch).
    centers = []
    for _ in range(5000):
        if len(centers) == rec.n_neurons:
            break
        c = rng.uniform(10, size - 10, 2)
        if all(np.hypot(*(c - q)) > 9 for q in centers):
            centers.append(c)
    centers = np.array(centers)
    n = len(centers)
    radius = rng.uniform(4.0, 6.0, n)
    footprints = np.stack([ring_footprint(size, cy, cx, r, rng)
                           for (cy, cx), r in zip(centers, radius)]).astype(np.float32)

    spikes, rates = spike_trains(n, T, rec.fps, rng)
    tau = rng.uniform(0.4, 1.0, n)                # seconds
    g = np.exp(-1 / (tau * rec.fps))
    calcium = np.zeros_like(spikes)
    for t in range(T):
        calcium[:, t] = (g * calcium[:, t - 1] if t else 0) + spikes[:, t]
    # Indicator rise time ~ 1 frame.
    calcium = gaussian_filter1d(calcium, 0.6, axis=1)
    resting = rng.uniform(0.6, 1.4, n)
    amplitude = rng.uniform(0.6, 1.2, n)          # dF/F per spike at the peak
    activity = resting[:, None] * (1 + amplitude[:, None] * calcium)

    # Neuropil: smooth haze whose brightness tracks overall population activity.
    haze = gaussian_filter(rng.uniform(0, 1, (size, size)), 12)
    haze = 0.35 + 0.3 * (haze - haze.min()) / (haze.max() - haze.min())
    population = gaussian_filter1d(calcium.mean(axis=0), 3)
    neuropil_t = 1 + 0.08 * (population - population.mean()) / (population.std() + 1e-9)
    bleach = np.exp(-np.arange(T) / T * 0.105)
    shifts = motion_trace(T, rec.fps, rec.max_motion_px, rng)

    movie = np.empty((T, size, size), dtype=np.uint16)
    for t in range(T):
        frame = haze * neuropil_t[t] + np.tensordot(activity[:, t], footprints, axes=1)
        frame = nd_shift(frame * bleach[t], shifts[t], order=1, mode="nearest")
        movie[t] = rng.poisson(np.clip(frame, 0, None) * rec.photons)

    return {
        "movie": movie, "footprints": footprints, "centers": centers.astype(np.float32),
        "spikes": spikes, "calcium": calcium, "shifts": shifts, "tau": tau.astype(np.float32),
        "rates": rates.astype(np.float32), "fps": rec.fps,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="sample_data")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    import tifffile

    data = simulate_movie(Recording(), args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(out / "movie.tif", data.pop("movie"))
    np.savez_compressed(out / "truth.npz", **data)
    print(f"{len(data['centers'])} neurons, {int(data['spikes'].sum())} spikes -> {out}/")


if __name__ == "__main__":
    main()

"""
Reconstructs a cell's 3D refractive index (RI) from the light fields measured
at many illumination angles (optical diffraction tomography).

  1. For each angle, compare the field with the sample to the field without
     it. The Rytov approximation turns their ratio into a complex phase:
     log of the amplitude ratio + i x the unwrapped phase difference.
     (The Born approximation, kept as an ablation, uses the ratio minus 1,
     which only holds when the phase delay is much smaller than 1 rad.)
  2. Fourier diffraction theorem: the 2D spectrum of that complex phase,
     measured with illumination k_in, equals the 3D spectrum of the cell's
     scattering potential on a spherical cap (the Ewald sphere) shifted by
     -k_in. Each angle fills a different cap; together they fill a large part
     of 3D Fourier space.
  3. What the caps never reach (the "missing cone" around the optical axis,
     because the objective cannot collect light at all angles) stays empty.
     A direct inverse FFT then underestimates the RI and stretches objects
     along the axis. Gerchberg-Papoulis iterations fill the cone using a
     physical constraint: a cell in medium is never optically thinner than
     the medium (RI >= n_medium), and the potential is real.
  4. Scattering potential F = k0^2 (n^2 - n_medium^2) -> RI.

    python reconstruct.py sample_data/fields.npz --iterations 100
writes outputs/ri_<name>.npy and outputs/slices_<name>.png
"""
import argparse
from pathlib import Path

import numpy as np
from skimage.restoration import unwrap_phase


def complex_phase(sample: np.ndarray, background: np.ndarray, method: str = "rytov") -> np.ndarray:
    ratio = sample / np.where(np.abs(background) > 1e-6, background, 1e-6)
    if method == "born":
        return ratio - 1
    return np.log(np.abs(ratio) + 1e-9) + 1j * unwrap_phase(np.angle(ratio))


def fill_spectrum(phases: np.ndarray, k_in: np.ndarray, dx: float, dz: float, nz: int,
                  wavelength: float, n_medium: float, na_objective: float):
    """Maps every angle's 2D spectrum onto its Ewald cap in the 3D spectrum
    of the scattering potential. Returns (averaged spectrum, measured mask),
    in numpy's FFT layout, scaled so that ifftn gives F on the voxel grid."""
    n = phases.shape[-1]
    k0 = 2 * np.pi / wavelength
    km = k0 * n_medium
    p = 2 * np.pi * np.fft.fftfreq(n, dx)
    py, px = np.meshgrid(p, p, indexing="ij")
    dkz = 2 * np.pi / (nz * dz)
    total = np.zeros((nz, n, n), dtype=np.complex128)
    count = np.zeros((nz, n, n), dtype=np.float64)
    iy, ix = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    for phi, (kx_in, ky_in) in zip(phases, k_in):
        spectrum = np.fft.fft2(phi)
        qx, qy = px + kx_in, py + ky_in          # wave vector of the scattered light
        q2 = qx ** 2 + qy ** 2
        ok = q2 <= (k0 * na_objective) ** 2
        kz = np.sqrt(np.maximum(km ** 2 - q2, 0))
        kz_in = np.sqrt(km ** 2 - kx_in ** 2 - ky_in ** 2)
        Kz = kz - kz_in
        iz = np.round(Kz / dkz).astype(np.int64) % nz
        values = -2j * kz * spectrum / dz
        flat = np.ravel_multi_index((iz[ok], iy[ok], ix[ok]), total.shape)
        np.add.at(total.reshape(-1), flat, values[ok])
        np.add.at(count.reshape(-1), flat, 1)
    measured = count > 0
    total[measured] /= count[measured]
    return total, measured


def gerchberg_papoulis(spectrum: np.ndarray, measured: np.ndarray, iterations: int) -> np.ndarray:
    """Scattering potential with the non-negativity and realness constraints,
    keeping the measured Fourier coefficients fixed."""
    f = np.fft.ifftn(spectrum).real
    for _ in range(iterations):
        f = np.maximum(f, 0)
        F = np.fft.fftn(f)
        F[measured] = spectrum[measured]
        f = np.fft.ifftn(F).real
    return np.maximum(f, 0) if iterations else f


def potential_to_ri(f: np.ndarray, wavelength: float, n_medium: float) -> np.ndarray:
    k0 = 2 * np.pi / wavelength
    return np.sqrt(np.maximum(n_medium ** 2 + f / k0 ** 2, 0)).astype(np.float32)


def reconstruct(sample, background, k_in, dx, dz, nz, wavelength, n_medium, na_objective,
                method: str = "rytov", iterations: int = 100) -> np.ndarray:
    phases = np.array([complex_phase(s, b, method) for s, b in zip(sample, background)])
    spectrum, measured = fill_spectrum(phases, k_in, dx, dz, nz, wavelength, n_medium, na_objective)
    f = gerchberg_papoulis(spectrum, measured, iterations)
    f = np.roll(f, nz // 2, axis=0)  # FFT origin -> focal plane in the middle of the volume
    return potential_to_ri(f, wavelength, n_medium)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("fields", help="npz with sample, background, k_in, dx, dz, wavelength, n_medium, na_objective")
    parser.add_argument("--nz", type=int, default=96, help="number of axial voxels to reconstruct")
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--method", choices=["rytov", "born"], default="rytov")
    parser.add_argument("--out-dir", default="outputs")
    args = parser.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = np.load(args.fields)
    ri = reconstruct(d["sample"], d["background"], d["k_in"], float(d["dx"]), float(d["dz"]), args.nz,
                     float(d["wavelength"]), float(d["n_medium"]), float(d["na_objective"]),
                     args.method, args.iterations)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    name = Path(args.fields).stem
    np.save(out / f"ri_{name}.npy", ri)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    nz, ny, _ = ri.shape
    axes[0].imshow(ri[nz // 2], cmap="inferno", vmin=float(d["n_medium"]))
    axes[0].set_title("xy slice at focus")
    axes[1].imshow(ri[:, ny // 2], cmap="inferno", vmin=float(d["n_medium"]), aspect=float(d["dz"]) / float(d["dx"]))
    axes[1].set_title("xz slice")
    for ax in axes:
        ax.set_axis_off()
    fig.savefig(out / f"slices_{name}.png", dpi=120, bbox_inches="tight")
    print(f"RI {ri.min():.4f} to {ri.max():.4f} -> {out}/ri_{name}.npy")


if __name__ == "__main__":
    main()

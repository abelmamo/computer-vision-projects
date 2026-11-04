"""
Simulates off-axis holograms of cells, with a known ground truth.

A field of view holds several non-overlapping cells. Each cell is a
half-ellipsoid of cytoplasm with an ellipsoidal nucleus inside it, both with
their own refractive index and a smooth texture. The phase delay they add to
a plane wave is

    phase(x, y) = (2 pi / wavelength) * sum over layers of (n - n_medium) * thickness

and the hologram is the camera intensity |object + reference|^2, where the
reference beam is tilted so that it adds straight interference fringes.

The simulated microscope is imperfect in the same ways a real one is:
  - the illumination is a Gaussian beam, so the field is brighter at the center;
  - the optics add an aberration phase of several radians (defocus,
    astigmatism, coma), the same for every acquisition;
  - between the sample and the background acquisition the reference beam
    drifts by a small random tilt and offset;
  - the camera adds photon (Poisson) noise, read noise and 12-bit quantization.

Every field also comes with a background hologram (same optics, no cells),
which is how real off-axis setups remove the aberration phase.

Ground-truth dry mass uses the linear relation between refractive index and
protein concentration, n - n_medium = alpha * C, with alpha = 0.19 um^3/pg.

    python simulate.py --out sample_data --seed 1
writes sample.png, background.png and truth.npz for one field of view.
"""
import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

ALPHA_UM3_PER_PG = 0.19  # refractive increment of protein


@dataclass
class Optics:
    size: int = 512                  # pixels per side
    pixel_um: float = 0.2            # pixel size at the sample plane
    wavelength_um: float = 0.532
    n_medium: float = 1.337
    carrier: tuple = (0.19, 0.11)    # fringe frequency (cycles / pixel), x and y
    photons: float = 1000.0          # mean photons per pixel in the object beam
    read_noise: float = 4.0          # electrons RMS
    beam_waist: float = 0.9          # Gaussian beam 1/e^2 radius, fraction of the field
    aberration_rad: float = 6.0      # peak-to-valley aberration phase


def coordinates(size: int):
    y, x = np.mgrid[0:size, 0:size].astype(np.float64)
    return x, y


def aberration_phase(size: int, amplitude: float, rng: np.random.Generator) -> np.ndarray:
    """Low-order aberration (defocus, astigmatism, coma) with a random mix."""
    x, y = coordinates(size)
    u, v = (x - size / 2) / (size / 2), (y - size / 2) / (size / 2)
    r2 = u ** 2 + v ** 2
    terms = [2 * r2 - 1, u ** 2 - v ** 2, 2 * u * v, (3 * r2 - 2) * u, (3 * r2 - 2) * v]
    weights = rng.normal(0, 1, len(terms))
    weights[0] = abs(weights[0]) + 1.0  # always some defocus
    phase = sum(w * t for w, t in zip(weights, terms))
    phase -= phase.min()
    return amplitude * phase / phase.max()


def smooth_texture(size: int, rng: np.random.Generator, sigma: float, strength: float) -> np.ndarray:
    noise = gaussian_filter(rng.normal(0, 1, (size, size)), sigma)
    return 1 + strength * noise / (noise.std() + 1e-12)


def half_ellipsoid(x, y, cx, cy, a, b, angle, height):
    """Thickness of a half-ellipsoid resting on the coverslip."""
    c, s = np.cos(angle), np.sin(angle)
    xr, yr = (x - cx) * c + (y - cy) * s, -(x - cx) * s + (y - cy) * c
    r2 = (xr / a) ** 2 + (yr / b) ** 2
    return height * np.sqrt(np.clip(1 - r2, 0, None)), r2 < 1


def make_phantom(optics: Optics, rng: np.random.Generator, n_cells: int = 10, margin_px: int = 24):
    """Places up to n_cells non-overlapping cells. Returns the true phase,
    a label map (0 = background, k = k-th cell) and each cell's dry mass."""
    size, px = optics.size, optics.pixel_um
    k0 = 2 * np.pi / optics.wavelength_um
    x, y = coordinates(size)
    phase = np.zeros((size, size))
    labels = np.zeros((size, size), dtype=np.int32)
    texture = smooth_texture(size, rng, sigma=4, strength=0.12)
    placed = []

    for _ in range(400):
        if len(placed) == n_cells:
            break
        a_um, b_um = rng.uniform(5, 10), rng.uniform(5, 10)
        a, b = a_um / px, b_um / px
        reach = max(a, b)
        cx = rng.uniform(margin_px + reach, size - margin_px - reach)
        cy = rng.uniform(margin_px + reach, size - margin_px - reach)
        if any(np.hypot(cx - qx, cy - qy) < reach + qr + 6 for qx, qy, qr in placed):
            continue
        placed.append((cx, cy, reach))

        angle = rng.uniform(0, np.pi)
        height_um = rng.uniform(4, 10)
        dn_cyto = rng.uniform(0.012, 0.025)
        thick_cyto, inside = half_ellipsoid(x, y, cx, cy, a, b, angle, height_um)

        scale = rng.uniform(0.4, 0.55)
        dn_nucleus = rng.uniform(0.005, 0.015)  # on top of the cytoplasm
        ncx = cx + rng.uniform(-0.15, 0.15) * a
        ncy = cy + rng.uniform(-0.15, 0.15) * b
        thick_nuc, _ = half_ellipsoid(x, y, ncx, ncy, scale * a, scale * b, angle,
                                      height_um * rng.uniform(0.6, 0.8))
        thick_nuc = np.minimum(thick_nuc, thick_cyto)

        cell_phase = k0 * (dn_cyto * thick_cyto * texture + dn_nucleus * thick_nuc)
        phase += cell_phase
        labels[inside & (labels == 0)] = len(placed)

    masses = np.array([dry_mass_from_phase(phase, labels == k, optics)
                       for k in range(1, labels.max() + 1)])
    return phase, labels, masses


def dry_mass_from_phase(phase: np.ndarray, mask: np.ndarray, optics: Optics) -> float:
    """Dry mass in picograms: wavelength / (2 pi alpha) * integral of phase."""
    area = optics.pixel_um ** 2
    return float(optics.wavelength_um / (2 * np.pi * ALPHA_UM3_PER_PG) * phase[mask].sum() * area)


def record_hologram(object_phase: np.ndarray, aberration: np.ndarray, optics: Optics,
                    rng: np.random.Generator) -> np.ndarray:
    """Camera image (12-bit) of the object beam interfering with the tilted reference."""
    size = optics.size
    x, y = coordinates(size)
    r2 = ((x - size / 2) ** 2 + (y - size / 2) ** 2) / (optics.beam_waist * size) ** 2
    envelope = np.exp(-r2)

    obj = np.sqrt(envelope) * np.exp(1j * (object_phase + aberration))
    # Reference drifts slightly between acquisitions (tilt + piston).
    drift = rng.normal(0, 2e-4, 2)
    fx, fy = optics.carrier[0] + drift[0], optics.carrier[1] + drift[1]
    ref = np.sqrt(envelope) * np.exp(1j * (2 * np.pi * (fx * x + fy * y) + rng.uniform(0, 2 * np.pi)))

    intensity = np.abs(obj + ref) ** 2 / 4  # mean ~ envelope / 2 at the center
    electrons = rng.poisson(intensity * optics.photons * 2) + rng.normal(0, optics.read_noise, intensity.shape)
    full_well = optics.photons * 4
    return np.clip(np.round(electrons / full_well * 4095), 0, 4095).astype(np.uint16)


def simulate_field(optics: Optics, seed: int, n_cells: int = 10):
    """One field of view: sample hologram, background hologram and the truth."""
    rng = np.random.default_rng(seed)
    phase, labels, masses = make_phantom(optics, rng, n_cells=n_cells)
    aberration = aberration_phase(optics.size, optics.aberration_rad, rng)
    sample = record_hologram(phase, aberration, optics, rng)
    background = record_hologram(np.zeros_like(phase), aberration, optics, rng)
    return {"sample": sample, "background": background, "phase": phase,
            "labels": labels, "masses": masses}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="sample_data")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--photons", type=float, default=1000.0)
    args = parser.parse_args()

    from PIL import Image

    optics = Optics(photons=args.photons)
    field = simulate_field(optics, args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(field["sample"]).save(out / "sample.png")
    Image.fromarray(field["background"]).save(out / "background.png")
    np.savez_compressed(out / "truth.npz", phase=field["phase"], labels=field["labels"],
                        masses=field["masses"])
    print(f"{len(field['masses'])} cells, dry mass {field['masses'].round(1)} pg -> {out}/")


if __name__ == "__main__":
    main()

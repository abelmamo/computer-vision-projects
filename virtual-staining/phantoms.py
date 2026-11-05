"""
Simulated pairs of images of the same cells: a label-free quantitative phase
image (the input) and a fluorescence image of a DNA stain such as Hoechst
(the target), plus the true nucleus outlines.

What makes this hard, and realistic:
  - Cells touch and overlap at their edges, so nuclei of neighbors are close.
  - The nucleus is NOT reliably brighter in phase than the cytoplasm around
    it. Its refractive index is drawn from 0.006 below to 0.008 above the
    cytoplasm's, as in real cells where it varies by cell type and cycle.
  - Lipid droplets are small and very bright in phase, but contain no DNA.
  - Nucleoli are bright in phase (dense protein and RNA) but dark in the DNA
    stain, so the nucleus looks different in the two images.
  - Some cells are dividing: rounded, thick, with condensed chromosomes that
    are very bright in the stain.
  - The phase image has the noise and slight background tilt of a real
    reconstruction; the stain image has blur, background and photon noise.

The phase of a cell is the projection of its refractive index:
  phase = 2 pi / wavelength * sum over z of (n - n_medium) dz
and the stain is the projection of chromatin density inside the nucleus.
"""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter

K0 = 2 * np.pi / 0.532  # rad/um


@dataclass
class Field:
    size: int = 128          # pixels
    pixel_um: float = 0.4
    max_cells: int = 9
    phase_noise: float = 0.04    # rad, white noise before band-limiting
    stain_photons: float = 60.0  # photons at the center of a typical interphase nucleus


def _ellipse_r2(x, y, cx, cy, a, b, angle):
    c, s = np.cos(angle), np.sin(angle)
    xr, yr = (x - cx) * c + (y - cy) * s, -(x - cx) * s + (y - cy) * c
    return (xr / a) ** 2 + (yr / b) ** 2


def _texture(size, rng, sigma, strength):
    t = gaussian_filter(rng.normal(0, 1, (size, size)), sigma)
    return 1 + strength * t / (t.std() + 1e-9)


def make_pair(field: Field, seed: int) -> dict:
    """Returns phase (rad), stain (photons, noisy), stain_clean and nuclei (labels)."""
    rng = np.random.default_rng(seed)
    n, px = field.size, field.pixel_um
    y, x = np.mgrid[0:n, 0:n].astype(np.float64)
    phase = np.zeros((n, n))
    stain = np.zeros((n, n))
    nuclei = np.zeros((n, n), dtype=np.int32)
    occupied = np.zeros((n, n), dtype=bool)

    n_cells = rng.integers(3, field.max_cells + 1)
    centers = []
    for _ in range(200):
        if len(centers) == n_cells:
            break
        c = rng.uniform(8, n - 8, 2)
        # Cells may touch (centers 12 um apart), nuclei never overlap.
        if all(np.hypot(*(c - q)) > 12 / px for q in centers):
            centers.append(c)

    for k, (cy, cx) in enumerate(centers, start=1):
        dividing = rng.random() < 0.12
        angle = rng.uniform(0, np.pi)
        if dividing:
            a = b = rng.uniform(5, 7) / px
            height = rng.uniform(9, 12)
        else:
            a, b = rng.uniform(6, 10) / px, rng.uniform(5, 8) / px
            height = rng.uniform(4, 7)
        r2 = _ellipse_r2(x, y, cx, cy, a, b, angle)
        thickness = height * np.sqrt(np.clip(1 - r2, 0, None))
        dn_cyto = rng.uniform(0.012, 0.025)
        cyto_tex = _texture(n, rng, 2, 0.15)
        cell_phase = K0 * dn_cyto * thickness * cyto_tex

        # Nucleus: offset from the cell center, own RI contrast.
        scale = rng.uniform(0.35, 0.5) if not dividing else rng.uniform(0.4, 0.55)
        ncx = cx + rng.uniform(-0.2, 0.2) * a
        ncy = cy + rng.uniform(-0.2, 0.2) * b
        na, nb = scale * a * rng.uniform(0.85, 1.15), scale * b * rng.uniform(0.85, 1.15)
        nr2 = _ellipse_r2(x, y, ncx, ncy, na, nb, angle + rng.uniform(-0.4, 0.4))
        nuc_thick = np.minimum(height * 0.75 * np.sqrt(np.clip(1 - nr2, 0, None)), thickness)
        nuc_mask = (nr2 < 1) & (thickness > 0)
        dn_nuc = rng.uniform(-0.006, 0.008)
        cell_phase += K0 * dn_nuc * nuc_thick

        chromatin = _texture(n, rng, 1.2, 0.35 if not dividing else 0.9)
        if dividing:
            chromatin = np.clip(chromatin, 0, None) ** 2 * 1.2  # condensed chromosomes
        dna = nuc_thick * np.clip(chromatin, 0, None)

        # Nucleoli: bright in phase, dark in the DNA stain.
        if not dividing:
            for _ in range(rng.integers(1, 4)):
                ox, oy = rng.uniform(-0.45, 0.45) * na, rng.uniform(-0.45, 0.45) * nb
                rr = rng.uniform(0.7, 1.2) / px
                spot = np.clip(1 - ((x - ncx - ox) ** 2 + (y - ncy - oy) ** 2) / rr ** 2, 0, None)
                cell_phase += K0 * 0.02 * spot * 1.5
                dna *= 1 - 0.85 * (spot > 0)

        # Lipid droplets: very bright in phase, no DNA.
        for _ in range(rng.integers(0, 6)):
            for _ in range(20):
                px_, py_ = rng.uniform(-0.8, 0.8) * a + cx, rng.uniform(-0.8, 0.8) * b + cy
                if 0 <= px_ < n and 0 <= py_ < n and r2[int(py_), int(px_)] < 0.8 and nr2[int(py_), int(px_)] > 1.3:
                    break
            rr = rng.uniform(0.4, 0.8) / px
            drop = np.clip(1 - ((x - px_) ** 2 + (y - py_) ** 2) / rr ** 2, 0, None)
            cell_phase += K0 * 0.06 * np.sqrt(drop) * 2 * rr * px

        phase += cell_phase
        stain += dna
        free = nuc_mask & ~occupied
        nuclei[free] = k
        occupied |= nuc_mask

    # Phase reconstruction artifacts: band-limited noise and a slight tilt.
    noise = gaussian_filter(rng.normal(0, field.phase_noise * 3, (n, n)), 1.0)
    tilt = rng.normal(0, 0.03, 2)
    phase_obs = phase + noise + tilt[0] * (x / n - 0.5) + tilt[1] * (y / n - 0.5)

    # Stain: optical blur, background, photon noise.
    clean = gaussian_filter(stain, 1.0) / 4.0  # ~1 at the center of a typical interphase nucleus
    expected = clean * field.stain_photons + 2.0
    noisy = rng.poisson(expected).astype(np.float32)

    return {"phase": phase_obs.astype(np.float32), "stain": noisy, "stain_clean": expected.astype(np.float32),
            "nuclei": nuclei}


def make_set(field: Field, seeds) -> dict:
    pairs = [make_pair(field, s) for s in seeds]
    return {k: np.stack([p[k] for p in pairs]) for k in pairs[0]}


def normalize_phase(phase: np.ndarray) -> np.ndarray:
    return (phase / 2.0).astype(np.float32)


def normalize_stain(stain: np.ndarray, photons: float) -> np.ndarray:
    return (stain / photons).astype(np.float32)

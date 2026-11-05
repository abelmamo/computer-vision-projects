"""
Simulates a holotomography measurement of one cell: the 3D refractive index
(RI) of the cell is known, and the light fields that a microscope would
record are computed for many illumination angles.

The cell: an ellipsoidal body with a textured cytoplasm, an ellipsoidal
nucleus, two or three nucleoli (dense, high RI) and a few lipid droplets
(small, very high RI), in culture medium (n = 1.337).

The light: for each illumination angle, a tilted plane wave goes through the
cell. Propagation uses the multi-slice beam propagation method (BPM): the
volume is cut into 0.1 um slices, each slice delays the light by its RI, and
the light diffracts between slices (angular spectrum method), with the
phase delay of each slice scaled by the illumination's obliquity. This includes
diffraction inside the cell and multiple scattering, which the reconstruction
in reconstruct.py does NOT model (it uses the Rytov approximation), so the
reconstruction is tested against a more complete forward model than its own.

The microscope: the transmitted field is brought back to the focal plane
(the middle of the volume) and filtered by the objective's numerical
aperture (NA 1.2). Fields are assumed to be retrieved from off-axis
holograms (see ../quantitative-phase-imaging); the remaining noise is added
as complex Gaussian noise on the field.

    python simulate.py --out sample_data --seed 1 --angles 48
writes fields.npz (sample and background fields, illumination angles, truth).
"""
import argparse
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter


@dataclass
class Setup:
    nxy: int = 192               # lateral grid (pixels)
    nz: int = 96                 # axial grid (slices)
    dx: float = 0.1              # lateral pixel size (um)
    dz: float = 0.1              # slice thickness (um)
    wavelength: float = 0.532    # um, in vacuum
    n_medium: float = 1.337
    na_objective: float = 1.2
    na_illumination: float = 0.9
    noise: float = 0.03          # complex field noise, relative to the background amplitude

    @property
    def k0(self) -> float:
        return 2 * np.pi / self.wavelength

    @property
    def km(self) -> float:
        return self.k0 * self.n_medium


@dataclass
class Cell:
    ri: np.ndarray                           # (nz, ny, nx)
    masks: dict = field(default_factory=dict)  # region name -> boolean volume


def grid(setup: Setup):
    z = (np.arange(setup.nz) - setup.nz / 2) * setup.dz
    y = (np.arange(setup.nxy) - setup.nxy / 2) * setup.dx
    return np.meshgrid(z, y, y, indexing="ij")  # z, y, x


def ellipsoid(z, y, x, center, radii, angle=0.0):
    c, s = np.cos(angle), np.sin(angle)
    xr = (x - center[2]) * c + (y - center[1]) * s
    yr = -(x - center[2]) * s + (y - center[1]) * c
    return ((z - center[0]) / radii[0]) ** 2 + (yr / radii[1]) ** 2 + (xr / radii[2]) ** 2 <= 1


def make_cell(setup: Setup, rng: np.random.Generator) -> Cell:
    z, y, x = grid(setup)
    nm = setup.n_medium
    angle = rng.uniform(0, np.pi)
    body_r = (rng.uniform(2.5, 3.6), rng.uniform(5.0, 7.0), rng.uniform(5.0, 7.0))
    body = ellipsoid(z, y, x, (0, 0, 0), body_r, angle)

    nuc_c = (rng.uniform(-0.3, 0.3), rng.uniform(-1, 1), rng.uniform(-1, 1))
    nuc_r = (body_r[0] * rng.uniform(0.6, 0.75), body_r[1] * rng.uniform(0.45, 0.55),
             body_r[2] * rng.uniform(0.45, 0.55))
    nucleus = ellipsoid(z, y, x, nuc_c, nuc_r, angle) & body

    texture = gaussian_filter(rng.normal(0, 1, body.shape), 3)
    texture /= texture.std()
    ri = np.full(body.shape, nm)
    ri[body] = rng.uniform(1.355, 1.365) + 0.003 * texture[body]
    ri[nucleus] = rng.uniform(1.350, 1.358) + 0.002 * texture[nucleus]

    nucleoli = np.zeros_like(body)
    for _ in range(rng.integers(2, 4)):
        offset = rng.uniform(-0.4, 0.4, 3) * np.array(nuc_r)
        r = rng.uniform(0.6, 1.0)
        nucleoli |= ellipsoid(z, y, x, np.array(nuc_c) + offset, (r, r * 1.1, r * 1.1)) & nucleus
    ri[nucleoli] = rng.uniform(1.375, 1.385)

    droplets = np.zeros_like(body)
    zs, ys, xs = z[:, 0, 0], y[0, :, 0], x[0, 0, :]
    placed, n_droplets = 0, rng.integers(3, 7)
    while placed < n_droplets:
        p = rng.uniform(-1, 1, 3) * np.array(body_r) * 0.8
        voxel = (np.abs(zs - p[0]).argmin(), np.abs(ys - p[1]).argmin(), np.abs(xs - p[2]).argmin())
        if not body[voxel] or nucleus[voxel]:
            continue  # droplets sit in the cytoplasm
        r = rng.uniform(0.3, 0.5)
        droplets |= ellipsoid(z, y, x, p, (r, r, r)) & body
        placed += 1
    ri[droplets] = rng.uniform(1.40, 1.45)

    # Smooth the edges slightly (no real boundary is one voxel sharp).
    ri = nm + gaussian_filter(ri - nm, 0.6)
    cytoplasm = body & ~nucleus & ~droplets
    return Cell(ri=ri.astype(np.float32), masks={
        "cell": body, "cytoplasm": cytoplasm, "nucleus": nucleus & ~nucleoli,
        "nucleoli": nucleoli, "lipid_droplets": droplets})


def illumination_angles(setup: Setup, n_angles: int) -> np.ndarray:
    """Illumination wave vectors (kx, ky) in rad/um: one on-axis plus a ring
    at the illumination NA, each rounded to the grid's frequency spacing so
    the tilted wave is periodic on the grid."""
    dk = 2 * np.pi / (setup.nxy * setup.dx)
    radius = setup.k0 * setup.na_illumination
    phis = np.linspace(0, 2 * np.pi, n_angles - 1, endpoint=False)
    k = [(0.0, 0.0)] + [(radius * np.cos(p), radius * np.sin(p)) for p in phis]
    return np.round(np.array(k) / dk) * dk


def frequencies(setup: Setup):
    k = 2 * np.pi * np.fft.fftfreq(setup.nxy, setup.dx)
    ky, kx = np.meshgrid(k, k, indexing="ij")
    return ky, kx


def propagator(setup: Setup, distance: float) -> np.ndarray:
    ky, kx = frequencies(setup)
    kz2 = setup.km ** 2 - kx ** 2 - ky ** 2
    kz = np.sqrt(np.maximum(kz2, 0))
    return np.where(kz2 > 0, np.exp(1j * kz * distance), 0)


def pupil(setup: Setup) -> np.ndarray:
    ky, kx = frequencies(setup)
    return (kx ** 2 + ky ** 2) <= (setup.k0 * setup.na_objective) ** 2


def bpm_field(ri: np.ndarray, k_in, setup: Setup) -> np.ndarray:
    """Field at the focal plane (z = 0, middle of the volume) after the
    objective, for a plane wave with transverse wave vector k_in."""
    _, y, x = (a[0] for a in grid(setup))
    kz_in = np.sqrt(setup.km ** 2 - k_in[0] ** 2 - k_in[1] ** 2)
    z_start = -setup.nz / 2 * setup.dz
    u = np.exp(1j * (k_in[0] * x + k_in[1] * y + kz_in * z_start))
    step = propagator(setup, setup.dz)
    # A tilted wave crosses each slice along a path 1/cos(theta) longer than dz.
    # Without this correction, multi-slice BPM underestimates the phase of
    # oblique illumination (by 26% at NA 0.9 in water).
    obliquity = setup.km / kz_in
    for dn in (ri - setup.n_medium):
        u = u * np.exp(1j * setup.k0 * dn * setup.dz * obliquity)
        u = np.fft.ifft2(np.fft.fft2(u) * step)
    # u is now at z_end = +nz/2 * dz; bring it back to z = 0 in the medium.
    back = propagator(setup, -setup.nz / 2 * setup.dz)
    return np.fft.ifft2(np.fft.fft2(u) * back * pupil(setup)).astype(np.complex64)


def measure(cell: Cell, setup: Setup, n_angles: int, rng: np.random.Generator):
    angles = illumination_angles(setup, n_angles)
    background_ri = np.full_like(cell.ri, setup.n_medium)
    sample, background = [], []
    for k_in in angles:
        for volume, out in ((cell.ri, sample), (background_ri, background)):
            u = bpm_field(volume, k_in, setup)
            noise = setup.noise * (rng.normal(size=u.shape) + 1j * rng.normal(size=u.shape)) / np.sqrt(2)
            out.append((u + noise).astype(np.complex64))
    return np.array(sample), np.array(background), angles


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="sample_data")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--angles", type=int, default=48)
    args = parser.parse_args()

    setup = Setup()
    rng = np.random.default_rng(args.seed)
    cell = make_cell(setup, rng)
    sample, background, angles = measure(cell, setup, args.angles, rng)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "fields.npz", sample=sample, background=background, k_in=angles,
                        ri=cell.ri, dx=setup.dx, dz=setup.dz, wavelength=setup.wavelength,
                        n_medium=setup.n_medium, na_objective=setup.na_objective,
                        **{f"mask_{k}": v for k, v in cell.masks.items()})
    print(f"{len(angles)} angles, RI {cell.ri.min():.3f} to {cell.ri.max():.3f} -> {out}/fields.npz")


if __name__ == "__main__":
    main()

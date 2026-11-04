"""
Reconstructs a quantitative phase map from an off-axis hologram and measures
the dry mass of every cell in it.

Steps:
  1. Fourier transform the hologram. The tilted reference beam moves the
     object's spectrum away from the center into two side lobes (+1 / -1).
  2. Find the +1 lobe, keep a circular window around it, move it to the
     center and transform back. That gives the complex object field.
  3. Divide by the field recovered the same way from a background hologram
     (no cells). This cancels the optics' aberration phase and the
     illumination profile.
  4. Unwrap the phase (the angle of a complex number only goes from -pi to pi,
     while thick cells delay the light by more than that).
  5. Level the background: fit a plane to the cell-free pixels and subtract
     it, which removes the small tilt drift between the two acquisitions.
  6. Segment cells by thresholding the phase, and integrate the phase over
     each cell to get its dry mass.

    python reconstruct.py sample.png background.png --pixel-um 0.2 --wavelength-um 0.532
writes outputs/phase_<name>.png and outputs/cells_<name>.csv
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import remove_small_objects
from skimage.restoration import unwrap_phase

ALPHA_UM3_PER_PG = 0.19
HERE = Path(__file__).resolve().parent


def find_sideband(hologram: np.ndarray, dc_radius: float = 0.06) -> tuple:
    """Frequency (fy, fx) in cycles/pixel of the brightest side lobe with fx > 0."""
    h = hologram.astype(np.float64)
    spectrum = np.abs(np.fft.fftshift(np.fft.fft2(h - h.mean())))
    ny, nx = h.shape
    fy = np.fft.fftshift(np.fft.fftfreq(ny))[:, None]
    fx = np.fft.fftshift(np.fft.fftfreq(nx))[None, :]
    spectrum[np.hypot(fx, fy) < dc_radius] = 0
    spectrum[:, : nx // 2 + 1] = 0  # keep the +1 lobe only
    iy, ix = np.unravel_index(np.argmax(spectrum), spectrum.shape)
    return float(fy[iy, 0]), float(fx[0, ix])


def extract_field(hologram: np.ndarray, center: tuple, radius: float) -> np.ndarray:
    """Complex field from the side lobe at `center`, low-passed to `radius` cycles/pixel."""
    h = hologram.astype(np.float64)
    ny, nx = h.shape
    spectrum = np.fft.fft2(h - h.mean())
    fy = np.fft.fftfreq(ny)[:, None]
    fx = np.fft.fftfreq(nx)[None, :]
    window = np.hypot(fx - center[1], fy - center[0]) < radius
    lobe = spectrum * window
    # Move the lobe to zero frequency (integer shift; the leftover sub-pixel
    # carrier is a pure tilt, which the background division removes).
    shift_y, shift_x = int(round(center[0] * ny)), int(round(center[1] * nx))
    lobe = np.roll(lobe, (-shift_y, -shift_x), axis=(0, 1))
    return np.fft.ifft2(lobe)


def fit_plane(phase: np.ndarray, mask: np.ndarray) -> np.ndarray:
    ny, nx = phase.shape
    y, x = np.mgrid[0:ny, 0:nx]
    a = np.column_stack([np.ones(mask.sum()), x[mask], y[mask]])
    coef, *_ = np.linalg.lstsq(a, phase[mask], rcond=None)
    return coef[0] + coef[1] * x + coef[2] * y


def level_background(phase: np.ndarray, threshold: float = 0.3, iterations: int = 3) -> np.ndarray:
    """Subtracts a plane fitted to the pixels that are not cells."""
    background = np.ones(phase.shape, dtype=bool)
    for _ in range(iterations):
        phase = phase - fit_plane(phase, background)
        cells = ndi.binary_dilation(ndi.gaussian_filter(phase, 2) > threshold, iterations=4)
        background = ~cells
    return phase


def reconstruct_phase(sample: np.ndarray, background: np.ndarray | None, radius: float = 0.07,
                      unwrap: bool = True, level: bool = True) -> np.ndarray:
    """Phase map in radians. `background=None` skips the aberration correction
    (used as an ablation in evaluate.py)."""
    center = find_sideband(background if background is not None else sample)
    field = extract_field(sample, center, radius)
    if background is not None:
        field = field / extract_field(background, center, radius)
    phase = np.angle(field)
    if unwrap:
        phase = unwrap_phase(phase)
    if level:
        phase = level_background(phase)
    # Which lobe carries +phase depends on the tilt direction of the reference.
    # Cells always delay the light (n_cell > n_medium), so flip if the strongest
    # features are negative, and level again for the flipped sign.
    if np.percentile(phase, 0.5) < -np.percentile(phase, 99.5):
        phase = level_background(-phase) if level else -phase
    return phase


def segment_cells(phase: np.ndarray, threshold: float = 0.3, min_area: int = 200,
                  grow_px: int = 3, border_px: int = 8) -> np.ndarray:
    """Label map of cells. The mask is grown by a few pixels so that the thin
    cell edges, where the phase is below the threshold, still count."""
    mask = ndi.gaussian_filter(phase, 1.5) > threshold
    mask = remove_small_objects(ndi.binary_fill_holes(mask), max_size=min_area)
    labels, _ = ndi.label(mask)
    # Drop objects touching the frame: a cell cut off by the edge can't be
    # weighed, and the Fourier filtering leaves ringing along the border.
    edge = np.unique(np.concatenate([labels[:border_px].ravel(), labels[-border_px:].ravel(),
                                     labels[:, :border_px].ravel(), labels[:, -border_px:].ravel()]))
    labels[np.isin(labels, edge[edge > 0])] = 0
    labels, _ = ndi.label(labels > 0)
    if grow_px:
        # Grow each label without merging neighbors.
        distance, (iy, ix) = ndi.distance_transform_edt(labels == 0, return_indices=True)
        grown = labels[iy, ix]
        labels = np.where(distance <= grow_px, grown, 0)
    return labels


def dry_mass(phase: np.ndarray, labels: np.ndarray, pixel_um: float, wavelength_um: float) -> np.ndarray:
    """Dry mass (pg) of each labeled cell."""
    sums = ndi.sum(phase, labels, index=np.arange(1, labels.max() + 1))
    return wavelength_um / (2 * np.pi * ALPHA_UM3_PER_PG) * np.asarray(sums) * pixel_um ** 2


def load_settings() -> dict:
    path = HERE / "results" / "settings.json"
    return json.loads(path.read_text()) if path.exists() else {"radius": 0.07}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sample")
    parser.add_argument("background")
    parser.add_argument("--pixel-um", type=float, default=0.2)
    parser.add_argument("--wavelength-um", type=float, default=0.532)
    parser.add_argument("--radius", type=float, default=None,
                        help="side-lobe window radius in cycles/pixel (default: results/settings.json)")
    parser.add_argument("--out-dir", default="outputs")
    args = parser.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    radius = args.radius or load_settings()["radius"]
    sample = np.asarray(Image.open(args.sample))
    background = np.asarray(Image.open(args.background))
    phase = reconstruct_phase(sample, background, radius=radius)
    labels = segment_cells(phase)
    masses = dry_mass(phase, labels, args.pixel_um, args.wavelength_um)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    name = Path(args.sample).stem
    plt.imsave(out / f"phase_{name}.png", phase, cmap="viridis", vmin=0)
    centroids = ndi.center_of_mass(np.ones_like(phase), labels, range(1, labels.max() + 1))
    with open(out / f"cells_{name}.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["cell", "centroid_x_um", "centroid_y_um", "area_um2", "dry_mass_pg", "mean_phase_rad"])
        for k, (m, (cy, cx)) in enumerate(zip(masses, centroids), start=1):
            area = int((labels == k).sum())
            writer.writerow([k, round(cx * args.pixel_um, 2), round(cy * args.pixel_um, 2),
                             round(area * args.pixel_um ** 2, 1), round(float(m), 2),
                             round(float(phase[labels == k].mean()), 3)])
    print(f"{labels.max()} cells, total dry mass {masses.sum():.1f} pg -> {out}/")


if __name__ == "__main__":
    main()

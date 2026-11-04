# Quantitative Phase Imaging: Holograms to Cell Dry Mass

Reconstructs a quantitative phase map from an off-axis digital hologram and
measures the dry mass of every cell in it, without labels or stains. Living
cells are almost transparent, but they slow down the light that passes
through them. The phase delay is proportional to the cell's protein content,
so a phase map is also a map of dry mass (Barer, 1952; Popescu et al., 2008).
This is the measurement behind holotomography and label-free cell imaging.

The data are simulated, which is what makes the error measurable: every
field of view comes with its true phase map and the true dry mass of each
cell. `simulate.py` describes the model and its imperfections.

## Results

20 test fields of view (102 x 102 µm, 200 cells), 1000 photons per pixel,
reconstructed with the window radius chosen on separate calibration fields.

| Method | Phase RMSE (rad) | Cells found (IoU > 0.5) | Median dry-mass error |
|---|---|---|---|
| No background hologram (no aberration correction) | 1.389 | 10 / 200 | 16.2% |
| No phase unwrapping | 0.805 | 145 / 200 | 0.36% (mean +55.8%) |
| No background leveling | 1.642 | 29 / 200 | 31.6% |
| **Full pipeline** | **0.025** | **200 / 200** | **0.23%** |

Each ablation row drops one step and keeps the others. The background
hologram matters most: without it, the optics' aberration phase (several
radians of defocus and astigmatism) is larger than the cells themselves.
Without unwrapping, cells whose phase stays below π are fine (median error
0.36%). The thick ones wrap around: their phase jumps by 2π inside the cell,
which splits them apart during segmentation (55 cells lost) and leaves the
rest with errors of tens to hundreds of percent (mean error +55.8%). Leveling removes the
small tilt and offset drift of the reference beam between the two
acquisitions; without it, the threshold that finds cells no longer works.

![Hologram, spectrum, raw phase, reconstruction, truth and error](results/examples.png)

The remaining error (bottom right) sits on the cell edges: the Fourier
window keeps a band of spatial frequencies around the carrier, so the
sharpest edges are slightly blurred. The dry mass is barely affected, because
the blur moves phase across the edge without removing it.

![Measured against true dry mass](results/dry_mass.png)

Across 200 test cells (20 to 220 pg), dry mass has R² 0.9999 and a mean bias
of +0.19%.

## Choosing the window radius

The only free parameter of the reconstruction is the radius of the window
around the +1 side lobe. A wider window keeps finer detail but also lets in
more noise, so the best radius depends on how much light there is.
`evaluate.py` picks it on 8 calibration fields (seeds 1000 to 1007), never on
the test fields.

![Phase error against window radius](results/window_tradeoff.png)

| Photons per pixel | Best radius (cycles/px) | Phase RMSE | Cells found | Median dry-mass error |
|---|---|---|---|---|
| 30 | 0.05 | 0.127 rad | 190 / 200 | 1.26% |
| 100 | 0.08 | 0.046 rad | 200 / 200 | 0.68% |
| 300 | 0.10 | 0.034 rad | 200 / 200 | 0.46% |
| 1000 | 0.14 | 0.025 rad | 200 / 200 | 0.23% |
| 3000 | 0.18 | 0.019 rad | 200 / 200 | 0.12% |

At 30 photons per pixel the curve is not smooth: past radius 0.05, noise
creates phase singularities that the unwrapping algorithm cannot resolve,
and whole regions jump by 2π. In very low light, a narrow window is
required, not just better.

## How it works

1. **Find the side lobe.** The tilted reference beam shifts the object's
   spectrum to the carrier frequency (bright spots in the spectrum above).
   `find_sideband` locates the +1 lobe automatically.
2. **Filter and demodulate.** Keep a circular window around the lobe, move
   it to the center of the spectrum and transform back. The result is the
   complex field of the light that went through the sample.
3. **Divide by the background field.** The same steps on a hologram taken
   without cells give the field of the empty microscope. Dividing removes
   the aberration phase and the uneven illumination.
4. **Unwrap** the phase with the algorithm of Herráez et al. (2002), via
   scikit-image.
5. **Level the background.** Fit a plane to the cell-free pixels and
   subtract it, repeating three times as the cell mask improves.
6. **Segment and weigh.** Threshold the phase at 0.3 rad, grow each cell by
   3 pixels to include its thin edge, and drop cells touching the frame.
   Dry mass is `λ / (2π α) × Σ φ × pixel area`, with α = 0.19 µm³/pg.

## What the simulation includes, and what it leaves out

Included: cells as half-ellipsoids of cytoplasm with an ellipsoidal nucleus,
each with its own refractive index and a smooth texture; a Gaussian
illumination beam; aberrations of up to 6 rad; random drift of the reference
beam between acquisitions; photon noise, read noise and 12-bit quantization.

Left out: multiple scattering, out-of-focus cells, debris and dust, and
vibration during exposure. Real measurements also depend on the value of α,
which varies by a few percent between proteins. The numbers above are the
error of the reconstruction method alone; on real cells the total error is
larger.

## Setup

```bash
pip install -r requirements.txt
```

## Reproduce the results

```bash
python evaluate.py --n-test 20 --n-calib 8
```

Takes about 4 minutes on CPU and rewrites everything in `results/`.

## Reconstruct a hologram

```bash
python simulate.py --out sample_data --seed 1      # or use your own holograms
python reconstruct.py sample_data/sample.png sample_data/background.png --pixel-um 0.2
```

Writes `outputs/phase_sample.png` and `outputs/cells_sample.csv` (one row per
cell: centroid, area, dry mass, mean phase). Set `--pixel-um` and
`--wavelength-um` for your microscope.

## Files

| File | Contents |
|---|---|
| `simulate.py` | Cell phantoms, aberrations, hologram recording with camera noise |
| `reconstruct.py` | Side-lobe filtering, background division, unwrapping, leveling, segmentation, dry mass |
| `evaluate.py` | Window radius calibration, test metrics, ablations, figures |
| `results/` | Metrics, chosen setting and the figures above |

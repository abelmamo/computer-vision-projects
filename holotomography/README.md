# Holotomography: 3D Refractive Index of a Cell from Many Angles

Reconstructs the 3D refractive index (RI) of a living cell from light
fields measured at many illumination angles (optical diffraction
tomography). A single phase image (see
[`quantitative-phase-imaging`](../quantitative-phase-imaging)) only gives the
RI summed through the cell's thickness. Tilting the illumination shows the
cell from different directions, and combining those views separates the
cytoplasm, nucleus, nucleoli and lipid droplets in 3D, without any label.
This is the principle of holotomographic microscopes such as Tomocube's.

The data are simulated with a more complete physical model than the
reconstruction assumes (see below), and every cell comes with its true 3D
RI, so the error can be measured.

## Results

8 test cells (19.2 x 19.2 x 9.6 µm volumes at 0.1 µm voxels), 49
illumination angles at NA 0.9, objective NA 1.2, field noise 3% of the
background amplitude. RMSE is measured within 1 µm of the cell, so that RI
smeared outside the cell counts as error.

| Method | RI RMSE | Cytoplasm | Nucleus | Nucleoli | Lipid droplets | Dry mass within 1 µm of the cell |
|---|---|---|---|---|---|---|
| Born, direct inversion | 0.0112 | -0.0125 | -0.0101 | -0.0394 | -0.0619 | -51.0% |
| Rytov, direct inversion | 0.0083 | -0.0085 | -0.0041 | -0.0116 | -0.0308 | -28.1% |
| **Rytov + 10 Gerchberg-Papoulis iterations** | **0.0049** | **-0.0032** | **+0.0032** | **-0.0031** | **-0.0217** | **-4.5%** |

The region columns are the mean RI error in that region (reconstructed
minus true), averaged over the 8 cells.

![True and reconstructed RI, xy and xz slices](results/slices.png)

- **Born vs. Rytov.** The Born approximation assumes the cell barely changes
  the light. These cells delay it by up to 2 rad, so Born loses most of the
  contrast, especially in dense structures. The Rytov approximation works
  on the phase directly and handles that.
- **The missing cone.** The objective cannot collect light scattered close
  to the axis from tilted beams, so a cone of 3D spatial frequencies around
  the optical axis is never measured. The direct Rytov reconstruction puts
  the right total amount of RI in the volume (total dry mass within +0.2%),
  but 28% of it ends up above and below the cell. That is the vertical
  smearing in the xz slice, and it makes every region look less dense than
  it is.
- **Filling the cone.** Gerchberg-Papoulis alternates between the measured
  Fourier coefficients and a physical constraint: RI is never below the
  medium's. Ten iterations pull the smeared RI back into the cell (only -4.5%
  missing near the cell) and cut the RMSE by 41%. Lipid droplets, 0.6 to
  1 µm across, stay the hardest: they are close to the resolution limit.

### How many iterations

![RMSE against iteration count](results/iterations.png)

The iteration count is chosen on 3 calibration cells. A few iterations fill
the missing cone; after about 20, the iterations start fitting the noise in
the measured coefficients and the error rises again. The constraint also
has a cost: clipping negative noise everywhere in the empty volume adds a
small positive RI throughout, so the dry mass of the whole volume comes out
14% too high. Dry mass should be measured over the cell, not the full
volume.

### How many angles

![RMSE against the number of illumination angles](results/angles.png)

Each test cell was measured at 97 angles, and fewer angles are evenly
spaced subsets. Going from 7 to 97 angles fills 1.1% to 5.0% of the 3D
Fourier space, but past about 25 angles the error barely changes. With this
ring of angles, the unmeasured missing cone limits the result more than the
gaps between the measured caps.

## How it works

1. **Complex phase per angle.** Divide the field with the cell by the field
   without it. Rytov: log of the amplitude ratio + i x the unwrapped phase
   difference.
2. **Fourier diffraction theorem.** The 2D spectrum of that complex phase,
   for illumination with transverse wave vector k_in, gives the 3D spectrum
   of the scattering potential F = k0² (n² - n_medium²) on a spherical cap
   (part of the Ewald sphere), shifted by the illumination:
   `F̃(q - k_in, kz(q) - kz_in) = -2i kz(q) Φ̂(q - k_in)`, for every
   transverse frequency q inside the objective's NA.
3. **Gridding.** Each cap is placed on the 3D frequency grid (nearest
   voxel), averaging where caps overlap.
4. **Gerchberg-Papoulis.** Inverse FFT, clip the potential at zero, FFT,
   restore the measured coefficients; repeat.
5. **RI** = sqrt(n_medium² + F / k0²).

## The simulation

The cell: a flattened ellipsoid (RI 1.355 to 1.365 with a smooth
texture), an ellipsoidal nucleus (1.350 to 1.358), 2 to 3 nucleoli (1.375 to
1.385) and 3 to 6 lipid droplets (1.40 to 1.45), in medium at 1.337.

The light: multi-slice beam propagation. Each 0.1 µm slice delays the light
by its RI (scaled by 1/cos θ for the tilted beam's longer path through the
slice), and the light diffracts between slices by the angular spectrum
method. This includes diffraction inside the cell and multiple scattering,
which the Rytov reconstruction does not model, so the reconstruction is not
tested against its own assumptions. The field is then brought back to the
focal plane, filtered by the NA 1.2 objective, and given complex Gaussian
noise.

Left out: the off-axis hologram step (covered in the phase imaging project),
sample drift between angles, and the slight absorption of real cells.

## Setup

```bash
pip install -r requirements.txt
```

## Reproduce the results

```bash
python evaluate.py --n-test 8 --n-calib 3
```

About 30 minutes on CPU. The simulated fields are cached in `.cache/`, so
later runs only redo the reconstructions.

## Reconstruct a measurement

```bash
python simulate.py --out sample_data --seed 1 --angles 49
python reconstruct.py sample_data/fields.npz --iterations 10
```

`fields.npz` holds the sample and background fields (angles x height x
width, complex), the illumination wave vectors `k_in` (rad/µm), and `dx`,
`dz`, `wavelength`, `n_medium`, `na_objective`. Writes the RI volume to
`outputs/ri_fields.npy` and an xy/xz slice preview.

## Files

| File | Contents |
|---|---|
| `simulate.py` | 3D cell phantoms, multi-slice beam propagation, objective and noise |
| `reconstruct.py` | Rytov/Born phase, Fourier diffraction theorem gridding, Gerchberg-Papoulis, RI |
| `evaluate.py` | Iteration calibration, method comparison, angle sweep, figures |
| `results/` | Metrics, chosen setting and the figures above |

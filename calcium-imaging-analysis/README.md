# Calcium Imaging Analysis: Neurons and Spikes from Two-Photon Movies

Turns a raw two-photon calcium imaging movie into a list of neurons and the
times each one fired. Neurons that fire take up calcium, and a fluorescent
indicator (GCaMP) makes that calcium visible, so a movie of the brain becomes
a recording of hundreds of neurons at once. Getting from pixels to spikes
takes four steps, each with its own failure mode: the brain moves, neurons
overlap with an out-of-focus haze, the indicator is slow, and the light is
dim.

The movies are simulated, so every step can be scored against the truth:
true motion, true neuron outlines and true spike times. `simulate.py`
describes the model.

## Results

10 test movies, each 160 x 160 pixels, 80 s at 15 Hz, with 40 neurons
(400 neurons, 13,812 spikes in total). All thresholds were chosen on 4
separate calibration movies, and the spike CNN was trained on 8 more
training movies. The three sets use different random seeds.

**Motion correction.** The simulated brain moves 0.96 px RMS (slow drift,
breathing, jitter). After correction, the error left is **0.077 px RMS**.

![True and estimated motion](results/motion.png)

**Neuron detection.** A neuron is found if a detected region's center is
within 4 px of the true center (one-to-one matching).

| Image used for detection | Precision | Recall | F1 |
|---|---|---|---|
| Mean image (what the neurons look like) | 0.702 | 0.735 | 0.718 |
| **Correlation image (how their pixels move together)** | **0.774** | **0.908** | **0.835** |

![Neurons detected on the mean image and on the correlation image](results/detection.png)

On the mean image, bright resting neurons stand out and dim ones fade into
the haze. On the correlation image, a pixel is bright when it rises and falls
with its neighbors, so any neuron that fires shows up however dim it is at
rest. Most remaining false detections are second regions placed on one
large or very active neuron, and most misses are neurons pressed against a
neighbor.

**Spike inference** on the 363 detected neurons. A predicted spike counts as
correct within ±2 frames (±133 ms) of a true spike (one-to-one). Correlation
is between the predicted and true spike trains, both smoothed over 2 frames.

| Method | Precision | Recall | F1 | Median correlation |
|---|---|---|---|---|
| Threshold on the trace's rise (derivative) | 0.937 | 0.770 | 0.845 | 0.925 |
| OASIS deconvolution | 0.904 | 0.801 | 0.849 | 0.950 |
| **1D CNN (`spike_cnn.py`)** | **0.948** | **0.944** | **0.946** | **0.982** |

![dF/F traces with true, OASIS and CNN spikes](results/traces.png)

Both classical methods lose recall in bursts, when a new spike arrives
before the calcium from the last one has decayed (bottom trace: during the
long burst from 37 to 45 s, OASIS finds almost none of the spikes). The CNN sees ±2 s around each frame
and learned how much a trace rises per spike at each level of activity.

**What the CNN result means.** The CNN was trained on traces from the same
simulator it is tested on, so it learned this simulator's spike shape, decay
times and noise exactly. OASIS assumes only an exponential decay. On real
recordings, where the indicator's response varies between cells and is not
linear in the number of spikes, the gap between learned and model-based
methods is much smaller (Berens et al., 2018, the spikefinder challenge).
The comparison here shows the pipeline works end to end; it does not show
that this CNN would beat OASIS on real data.

## How it works

1. **Motion correction** (`pipeline.motion_correct`). Every frame is aligned
   to the mean of the first 200 frames by phase cross-correlation with
   1/10-pixel precision and shifted in the Fourier domain. The reference is
   then rebuilt from the aligned movie and the alignment runs again.
2. **Correlation image.** The movie is binned to 7.5 Hz, slow changes
   (bleaching, haze) are removed with a 2 s high-pass, and each pixel's
   activity is correlated with its 8 neighbors.
3. **Neuron outlines.** Peaks of the correlation image, more than 2 robust
   standard deviations above its median, seed a watershed. Each region is
   limited to 8 px from its seed and must be at least 20 pixels.
4. **Traces.** Mean fluorescence in each region minus 0.7 times a
   surrounding ring (the neuropil, excluding other neurons), converted to
   dF/F with a baseline that is the 8th percentile over a 30 s window, which
   also follows photobleaching.
5. **Spikes.** OASIS (Friedrich et al., 2017) solves for the non-negative
   spike train that, through an exponential decay estimated from each trace,
   best fits it, with an L1 penalty for sparsity. Events above a threshold
   become spike counts: each event's size divided by the median event size,
   since most events are single spikes. The CNN outputs an expected spike
   count per frame directly, and its local peaks above 0.1 become spikes.

## Choosing the settings

All on the 4 calibration movies (`evaluate.py`):

| Setting | Values tried | Chosen |
|---|---|---|
| Detection peak threshold (both images) | 1.0 to 6.0 robust SD | 2.0 |
| OASIS penalty | 0 to 24 × noise SD | 12 |
| OASIS event threshold | 0.75 to 5.0 × noise SD | 1.0 |
| Derivative threshold | 0.75 to 5.0 × noise SD | 2.5 |
| CNN event threshold | 0.02 to 0.5 spikes | 0.1 |

## The spike CNN

| Setting | Value |
|---|---|
| Architecture | 1D convolutions, 32 channels, dilations 1 to 16 (±2 s receptive field), 15,745 parameters |
| Input | dF/F trace divided by its own noise level |
| Target | true spike count per frame, Poisson loss |
| Data | 292 traces extracted by this pipeline from 8 training movies |
| Training | 2,000 steps of 64 random 256-frame crops, Adam 2e-3 with cosine decay, about 2 minutes on CPU |

## What the simulation includes, and what it leaves out

Included: ring-shaped somata (GCaMP stays out of the nucleus) that can
touch; firing rates from 0.05 to 1.5 Hz with slow rate changes that give
bursts; decay times from 0.4 to 1.0 s; neuropil haze whose brightness follows
population activity; about 10% photobleaching; drift, breathing and jitter
motion; photon noise at 6 photons per pixel per frame at rest.

Left out: non-rigid motion and motion in depth, dendrites and axons crossing
the field, the nonlinear and cell-to-cell variable response of real
indicators, and neurons that never fire (invisible to the correlation image
by design).

## Setup

```bash
pip install -r requirements.txt
```

## Reproduce the results

```bash
python evaluate.py --n-test 10 --n-calib 4 --n-train 8
```

The first run simulates and processes 22 movies (about a minute each on CPU)
and caches the processed results in `.cache/`. Later runs reuse the cache.

## Analyze a movie

```bash
python simulate.py --out sample_data --seed 1       # or use your own TIFF stack
python pipeline.py sample_data/movie.tif --fps 15
python pipeline.py sample_data/movie.tif --fps 15 --cnn
```

Writes `outputs/rois_movie.png` (outlines on the correlation image) and
`outputs/traces_movie.npz` (dF/F traces, spike counts, region labels,
motion, correlation image). The movie should be a TIFF stack of frames x
height x width.

## Files

| File | Contents |
|---|---|
| `simulate.py` | Neurons, spikes, calcium, neuropil, bleaching, motion and photon noise |
| `pipeline.py` | Motion correction, correlation image, watershed outlines, neuropil-corrected dF/F, OASIS |
| `spike_cnn.py` | The 1D CNN and its training loop |
| `evaluate.py` | Calibration, CNN training, test metrics, figures |
| `results/` | Metrics, chosen settings, the trained CNN and the figures above |

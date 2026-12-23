# Unsupervised Surface Defect Detection (PatchCore)

Flags defective magnetic tiles and shows where the defect is, after training
on defect-free tiles only. On a production line, defects are rare, varied,
and new kinds keep appearing, so collecting labeled examples of every defect
is slow and never complete. An anomaly detector only needs examples of
normal parts: it learns what normal looks like and flags anything else.

The model is PatchCore ([Roth et al., CVPR 2022](https://arxiv.org/abs/2106.08265)),
implemented from scratch in PyTorch, with an autoencoder as the baseline and
one tested addition, a per-position normalization of the anomaly scores.

The most important finding is about evaluation. This dataset photographs
each physical tile about six times. Split at random by image, the test set
contains tiles whose other photos are in the training set, and the final
pipeline scores an image AUROC of 0.966. Split by physical tile, so every test tile is
new, the same pipeline scores 0.836. All results below use the split by tile.

## Results

The test set is 494 images (251 defect-free, 243 defective) of 67 physical
tiles that were never used for any choice. Each method's alarm threshold is
set on the validation set so that it catches 95% of the defective validation
images, then applied unchanged to the test set. The intervals are 95%
bootstrap intervals that resample whole tiles, because photos of one tile
are not independent.

| Method | Test image AUROC [95% CI] | Validation image AUROC | Defects caught | Good tiles flagged | Pixel AUROC | Pixel AP | CPU time per image |
|---|---|---|---|---|---|---|---|
| Convolutional autoencoder (baseline) | 0.603 [0.52, 0.69] | 0.429 | 93.8% | 90.0% | 0.586 | 0.060 | 8 ms |
| PatchCore, raw score (original method) | 0.822 [0.75, 0.89] | 0.657 | 95.5% | 71.7% | **0.776** | 0.203 | 0.23 s |
| PatchCore + position normalization | **0.836** [0.74, 0.91] | **0.743** | 96.7% | 81.3% | 0.752 | **0.253** | 0.27 s |

What the numbers support:

- **PatchCore clearly beats the autoencoder.** The AUROC difference between
  raw PatchCore and the autoencoder is +0.14 to +0.30 on test (95% CI) and
  +0.11 to +0.34 on validation.
- **The position normalization is not a clear gain.** It adds +0.014 test
  AUROC (CI of the difference: -0.08 to +0.11) and +0.086 validation AUROC
  (-0.05 to +0.21). It raises pixel AP and lowers pixel AUROC. On the leaky
  random split it looked like a large gain (next section).
- **The 95% recall operating point is not usable.** It flags 72% to 81% of
  good tiles. Validation turned out harder than test (AUROC 0.743 vs 0.836),
  so the threshold chosen there is low. Read off the test ROC curve (a
  description, not a tuned operating point), the normalized model catches
  50% of defective tiles at 7% false alarms, 80% at 29% and 90% at 49%. As it
  stands, this is a screening aid that orders tiles for inspection, not an
  automatic reject.

Defect pixels are 4.3% of all test pixels, which is the pixel AP of a random
map. The normalization is one subtraction and one division per patch, so
the time difference between the two PatchCore rows is measurement noise.
Most of the 0.23 s is the WideResNet-50 forward pass.

![ROC curves on the test set](results/roc.png)

![Test tiles: input, ground truth and the three anomaly maps](results/examples.jpg)

One test image per defect type, chosen as the median-scoring image of that
type under the normalized model (typical, not the best), and one defect-free
image. Red means at or above the method's alarm threshold. Because the
thresholds are low, the raw PatchCore maps are above it almost everywhere.
The normalized maps cover the fray and follow the uneven band, but on the
blowhole tile the strongest response is a dark streak beside the tiny marked
blowhole, and the defect-free tile is flagged because of one bright spot.

| Defect | Test images | Image AUROC, raw | Image AUROC, normalized | Caught at threshold | Pixel AUROC, normalized |
|---|---|---|---|---|---|
| Blowhole | 71 | 0.856 | 0.901 | 100% | 0.990 |
| Break | 50 | 0.969 | 0.887 | 98.0% | 0.946 |
| Crack | 35 | 0.685 | 0.654 | 80.0% | 0.813 |
| Fray | 20 | 0.944 | 0.871 | 100% | 0.976 |
| Uneven | 67 | 0.713 | 0.814 | 100% | 0.619 |

Image AUROC per type compares that type against all 251 defect-free test
images. The normalization helps on blowholes and the uneven band and hurts
on breaks, which sit on the tile edge where the normalization divides by the
largest spread, and on frays. Cracks are the hardest type either way: they
are thin lines about one 8 x 8 pixel cell wide. The per-type counts are
small (Fray is 20 images of a few tiles), so these differences are rough.

## Why the split matters

![Test image AUROC under the two splits](results/split_comparison.png)

The file names hold a run prefix and a frame number (`exp3_num_264225.jpg`),
and photos of the same tile have frame numbers close together. Split by
image at random, 245 of the 250 defect-free test images (98%) had at least
one other photo of the same tile in the memory bank, with a median of 3,
but only 49 of the 262 defective test images (19%) did. Defect-free test
images could be matched against near-copies of themselves and defective ones
could not, so the test measured recognition of known tiles more than
detection of defects. `compare_splits.py` counts this overlap for both
splits.

Splitting by physical tile changes more than the headline number:

- **Final model: 0.966 to 0.836** test image AUROC.
- **Position normalization: from +0.09 to +0.01.** On the random split it
  took raw PatchCore from 0.874 to 0.966; on new tiles the gain is within
  noise. A likely reason: with near-copies in the bank, the inside of a
  defect-free tile matched closely and the border, which every photo crops
  differently, was the main source of high scores. Discounting the border
  removed most false alarms. On new tiles the inside of the tile does not
  match as closely either, so discounting the border helps much less.
- **Memory bank size: larger was better, now it is worse.** On the random
  split the 10% bank had the best validation AUROC (0.971 vs 0.937 at 1%).
  On the tile split it has the worst (0.726 vs 0.743 at 1%). A larger bank
  stores more near-copies of the test tiles, which only helps if they exist.
- **The autoencoder went from 0.525 to 0.603**, but its validation AUROC is
  0.429, so it is near chance in every setting and neither number means much.

The random-split results are kept in `results/random_split/` for this
comparison only.

## Where it fails

![Highest-scoring defect-free tiles and lowest-scoring defective tiles](results/failures.jpg)

The eight highest-scoring defect-free test images are photos of only two
physical tiles. The top row shows four of them: both tiles have a bright,
compact patch near the center that the model scores far above the
threshold (4.5 times). Whether that patch is a surface mark, a reflection or
an unlabeled defect cannot be told from the image, but each such tile adds
several false alarms at once because it was photographed several times.

All eight missed defective images (bottom row shows four) are cracks, apart
from one break, and they come from three tiles. The missed cracks are thin
vertical lines reaching the bottom edge, and the break is a thin chip along
the right edge. Both are narrow features at the border, where the patch grid
is coarse and the normalization discounts scores.

## Position normalization

The image score is the highest patch score in the tile, so whatever part of
a normal tile looks least normal sets the score that every defect has to
beat. With raw scores, that part is almost always the border: for 94.4% of
the defect-free test images, the highest raw patch score lies on the outer
ring of the 32 x 32 grid, which holds 12.1% of the positions. Every tile is
cropped differently, so its edges show different slivers of background,
chamfer and shadow.

![Mean and spread of distances on defect-free calibration tiles](results/position_stats.png)

On the 53 calibration images (separate defect-free tiles, not in the bank),
border patches are farther from the bank (mean distance 23.2 vs 21.1) and
more variable (standard deviation 2.76 vs 1.60) than interior ones. The
normalization measures each patch against what is normal for its position,
as a z-score. After it, the highest patch of a defect-free test image is on
the border for 10.4% of images, close to the ring's 12.1% share of
positions. So it does what it was designed to do. On new tiles that is just
not enough to change the detection rate much (previous sections). The idea
is related to PaDiM ([Defard et al., 2021](https://arxiv.org/abs/2011.08785)),
which models features separately at each position. Here only the distances
are normalized, so the memory bank stays position-free.

![Test scores per type, relative to the alarm threshold](results/scores.png)

## Choosing the memory bank size

![Validation AUROC against memory bank size](results/coreset.png)

`tune.py` compares bank sizes of 0.1%, 1% and 10% of the 505,856 training
patches on the validation set, each built by greedy coreset selection and,
for comparison, as a random subset of the same size. The rule, fixed before
running, takes the best validation image AUROC and only prefers a larger
bank if it wins by more than 0.005. It chose 1% (5,059 patches, validation
AUROC 0.743), which beat 0.1% (0.738) by just over that margin. 10% scored
0.726.

- **Greedy selection beats random sampling** at every size, for image AUROC
  (0.738 vs 0.699 at 0.1%) and for pixel AUROC (0.803 vs 0.746 at 0.1%).
  Random sampling keeps mostly the most common texture and drops rare but
  normal patterns, which then look anomalous.
- **On validation, normalized scores beat raw scores at every bank size**
  (solid vs dashed lines), by about 0.09 for greedy banks. The test set
  did not confirm a gain of that size.
- **Speed.** Nearest-neighbor search takes 52 ms per image with the 1% bank
  and 520 ms with the 10% bank (2 CPU cores, exact search).

A 384 x 384 input was tried early on, with the random split and raw scores,
and did worse than 256 x 256. It was not re-tested on the tile split, and
256 x 256 is used throughout.

## The autoencoder baseline

A convolutional autoencoder (`autoencoder.py`, 8 x 8 x 32 bottleneck)
trained from scratch for 40 epochs on the same 494 defect-free training
images, with squared reconstruction error as the anomaly map. Its maps do
mark small dark defects (pixel AUROC 0.921 on blowholes and 0.909 on
cracks), but it also reconstructs fine bright texture and tile edges
blurrily on good tiles, and those errors are as large as the ones on
defects. With the maximum error as the image score it cannot tell the two
apart (test AUROC 0.603, validation 0.429). This is the usual weakness of
pixel reconstruction on textured surfaces, and the reason feature-based
methods such as PatchCore replaced it.

## Limitations

- **Small effective sample.** The test set is 67 physical tiles (43 with a
  defect) and validation is 49. The confidence intervals are about ±0.08
  wide, and per-type results rest on a handful of tiles. The per-position
  statistics come from 53 calibration images of only 9 physical tiles.
- **The tile grouping is a heuristic.** Images whose frame numbers are
  within 200 of each other form one group. This can merge different tiles
  (the largest group has 24 images), which only makes the split stricter,
  but two photos of one tile with far-apart frame numbers would not be
  caught.
- **The threshold does not transfer.** Validation is harder than test, so a
  threshold for 95% recall on validation gives 96.7% recall but 81.3% false
  alarms on test.
- **Coarse localization.** Patches are 8 x 8 pixel cells, then smoothed.
  Large, low-contrast regions such as the uneven band are detected but not
  outlined well (pixel AUROC 0.619), and thin cracks are often missed.
- One dataset, one camera setup, one split seed.

## How it works

1. **Patch features** (`patchcore.py`). A WideResNet-50 pretrained on
   ImageNet, frozen, never fine-tuned. The layer2 and layer3 activations
   are averaged over each 3 x 3 neighborhood and combined, giving one
   1024-dimensional feature per 8 x 8 pixel cell (a 32 x 32 grid for a
   256 x 256 image). Mid-level layers describe local texture well and are
   not yet specific to ImageNet classes.
2. **Memory bank.** The features of all 505,856 patches of the 494 training
   images, reduced to a 1% subset by greedy k-center selection (the
   coreset): each step adds the patch farthest from everything chosen so
   far, so rare but normal patterns stay covered.
3. **Patch score.** The distance from a test patch to its nearest patch in
   the bank. A patch that looks like nothing seen on a good tile is far
   from all of them.
4. **Position normalization** (the tested addition). Each patch distance is
   converted to a z-score with the mean and standard deviation of distances
   at that grid position, measured on 53 separate defect-free calibration
   images that are not in the bank.
5. **Decision and map.** The image score is the largest patch score. The
   anomaly map is the 32 x 32 grid upsampled to the image and smoothed
   (Gaussian, sigma 4 px). A tile is flagged when its score reaches the
   threshold chosen on validation data.

Nothing in steps 1 to 4 sees a defective tile. Defects are only used to
choose the bank size and the alarm threshold (validation set) and to report
results (test set).

## Setup

```bash
pip install -r requirements.txt
```

The backbone weights are the timm ImageNet WideResNet-50
(`wide_resnet50_racm-8234f177.pth`, 276 MB), hosted on GitHub:

```bash
curl -L -O https://github.com/huggingface/pytorch-image-models/releases/download/v0.1-weights/wide_resnet50_racm-8234f177.pth
```

## Data

The [Magnetic Tile Defect dataset](https://github.com/abin24/Magnetic-tile-defect-datasets.)
([Huang, Qiu and Yuan, 2020](https://doi.org/10.1007/s00371-018-1588-5)):
1,344 grayscale crops of magnetic tiles, 952 defect-free and 392 with one of
five defects (blowhole, break, crack, fray, uneven), each with a pixel mask.

```bash
git clone https://github.com/abin24/Magnetic-tile-defect-datasets.
```

The dataset photographs each physical tile about six times (file name
prefixes `exp1` to `exp6`, consecutive frame numbers), and sometimes crops
a defect-free region and a defective region from the same photo. So
`dataset.py` splits by tile, not by image: images whose frame numbers lie
within 200 of each other form one group (202 groups, median size 6), and
each group goes entirely to one split (seed 0):

| Split | Defect-free | Defective | Tiles | Used for |
|---|---|---|---|---|
| Train | 494 | 0 | 77 | Memory bank, autoencoder training |
| Calibration | 53 | 0 | 9 | Per-position score statistics |
| Validation | 154 | 149 | 49 | Bank size, alarm threshold |
| Test | 251 | 243 | 67 | Reported results only |

About 1/3 of each defect type goes to validation and the rest to test.
Images are resized to 256 x 256 (width-to-height ratios range from 0.36 to
2.68, and defect-free and defective tiles cover the same range, so the
stretching does not give away the label). Mask pixels count as defect at
values of 128 and above. Four Uneven tiles have empty masks: they count as
defective for image-level metrics and add no defect pixels.

## Reproduce the results

```bash
DATA=Magnetic-tile-defect-datasets.
W=wide_resnet50_racm-8234f177.pth
python tune.py --data-dir $DATA --weights $W --cache-dir cache        # bank size, on validation
python fit.py --data-dir $DATA --weights $W --cache-dir cache --coreset 0.01
python train_ae.py --data-dir $DATA --epochs 40                          # baseline
python evaluate.py --data-dir $DATA --weights $W --cache-dir cache     # test set
```

`--cache-dir` stores the patch features so the scripts do not recompute
them (2.7 GB for all splits, float16). On 2 CPU cores, `tune.py` takes about
25 minutes (most of it the 10% greedy coreset), `fit.py` 2 minutes,
`train_ae.py` 6 minutes and `evaluate.py` 5 minutes.

The random-split comparison runs the same scripts with `--random-split`
(the 10% bank is what `tune.py` picks on that split), then
`compare_splits.py` reads both results:

```bash
R=results/random_split
python tune.py --data-dir $DATA --weights $W --cache-dir cache_random --random-split --results-dir $R
python fit.py --data-dir $DATA --weights $W --cache-dir cache_random --random-split --coreset 0.1 \
    --out patchcore_bank_random.pt --results-dir $R
python train_ae.py --data-dir $DATA --epochs 40 --random-split --out autoencoder_random.pt \
    --log $R/ae_training_log.csv
python evaluate.py --data-dir $DATA --weights $W --cache-dir cache_random --random-split \
    --bank patchcore_bank_random.pt --autoencoder autoencoder_random.pt --results-dir $R
python compare_splits.py --data-dir $DATA
```

## Inspect your own image

After `fit.py` has written `patchcore_bank.pt` (model files are not stored
in the repository):

```bash
python detect.py tile.jpg --weights $W        # one image
python detect.py path/to/tiles --weights $W   # every image in a folder
```

Prints the score as a multiple of the alarm threshold and a verdict, and
writes `outputs/heatmap_<name>.png`. `outputs/report.csv` lists all images with
the highest score first, so the tiles to check by hand are at the top.

## Files

| File | Contents |
|---|---|
| `dataset.py` | Loading, masks, tile grouping, the fixed train / calibration / validation / test split |
| `patchcore.py` | Feature extractor, greedy coreset, nearest-neighbor search, position normalization |
| `autoencoder.py` | Convolutional autoencoder baseline and its anomaly maps |
| `metrics.py` | Image and pixel AUROC / AP, threshold at a target recall, tile-level bootstrap |
| `tune.py` | Bank size ablation on validation data |
| `fit.py` | Builds the memory bank and the calibration statistics |
| `train_ae.py` | Trains the autoencoder baseline |
| `evaluate.py` | Test-set evaluation of all three methods, confidence intervals, figures |
| `compare_splits.py` | Image-level vs tile-level split: overlap counts and AUROC comparison |
| `detect.py` | Inference on new images |
| `results/` | Metrics, per-image test scores, threshold, logs and figures |
| `results/random_split/` | The same evaluation on the leaky image-level split, for comparison |

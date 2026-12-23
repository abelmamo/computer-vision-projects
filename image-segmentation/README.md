# Image Segmentation (U-Net)

A from-scratch PyTorch implementation of U-Net for binary semantic
segmentation (e.g. foreground/background, object masks), trainable on any
image/mask dataset.

## Architecture

Classic U-Net encoder-decoder with skip connections (`unet.py`): 4 downsampling
blocks, a bottleneck, 4 upsampling blocks with concatenated skip features from
the encoder, and a 1x1 conv output head.

## Setup

```bash
pip install -r requirements.txt
```

## Dataset format

Two directories with matching filenames (by stem, extension can differ):

```
dataset/
  images/  0001.jpg  0002.jpg  ...
  masks/   0001.png  0002.png  ...   (white = foreground, black = background)
```

`dataset.py` (`SegmentationDataset`) pairs files automatically.

## Train

```bash
python train.py --images-dir dataset/images --masks-dir dataset/masks \
    --img-size 256 --epochs 30 --batch-size 8
```

Trains with BCE-with-logits loss (or BCE plus soft Dice loss with
`--loss bce_dice`, which gives small foregrounds more weight), tracks Dice coefficient on a held-out
validation split, and saves the best checkpoint to `unet.pt`. The split is
fixed by `--seed` (default 0), and the names of the validation images are
written to `val_files.txt`, so a later evaluation can use exactly the images
the model was not trained on.

`--base-channels` sets the width of the network (64 by default, 16 is
practical on a CPU). It is stored in the checkpoint, so `predict.py` and
`evaluate.py` rebuild the right network on their own. Loss, validation Dice and
time per epoch are logged to `training_log.csv`.

Add `--augment` for random flips and 90-degree rotations of the training
images. It suits microscopy, aerial and similar images that have no fixed
"up", and should stay off for street scenes or portraits.

## Evaluate

```bash
python evaluate.py --images-dir dataset/images --masks-dir dataset/masks \
    --checkpoint unet.pt --only val_files.txt
```

Compares each predicted mask with the ground truth at the image's original
resolution, not at the size the network works in. Writes IoU, Dice, precision
and recall to `results/metrics.json`, both as the mean over images and with the
pixels of all images pooled. The two differ when object sizes vary: the mean
counts every image equally, and the pooled score is dominated by large
objects. Leave out `--only` to score a separate test folder.

## Predict

```bash
python predict.py path/to/image.jpg --checkpoint unet.pt
```

Saves `mask.png` (binary mask) and `overlay.png` (mask overlaid in red on the
original image).

## Files

- `unet.py`: U-Net architecture
- `dataset.py`: generic image/mask dataset loader
- `train.py`: training loop with Dice-based validation
- `losses.py`: BCE + soft Dice loss
- `evaluate.py`: IoU, Dice, precision and recall on held-out images
- `predict.py`: inference + mask/overlay visualization
- `requirements.txt`: dependencies

# Image Segmentation (U-Net)

A from-scratch PyTorch implementation of U-Net for binary semantic
segmentation (e.g. foreground/background, object masks), trainable on any
image/mask dataset.

## Results: nucleus or background

Trained on the DSB2018 fluorescence microscopy subset released with
[StarDist](https://github.com/stardist/stardist/releases/tag/0.1.0) and tested
on its 50 held-out images, at their original resolution.

| Test set (50 images) | IoU | Dice | Precision | Recall |
|---|---|---|---|---|
| Mean over images | 0.863 | 0.924 | 0.928 | 0.926 |
| All pixels pooled | 0.874 | 0.933 | 0.933 | 0.932 |

![Worst, median and best test image](results/examples.png)

The figure shows the worst, median and best test image by Dice.

This task only asks whether a pixel belongs to any nucleus. Telling touching
nuclei apart is harder, and
[`biomedical-cell-segmentation`](../biomedical-cell-segmentation) does that on
the same images.

To reproduce it, unzip `dsb2018.zip` from the StarDist release, then:

```bash
python prepare_dsb2018.py path/to/dsb2018 --out data/nuclei
python train.py --images-dir data/nuclei/train/images --masks-dir data/nuclei/train/masks \
    --epochs 12 --lr 1e-3 --base-channels 16 --augment --seed 0
python evaluate.py --images-dir data/nuclei/test/images --masks-dir data/nuclei/test/masks
```

The network has 1.9 million parameters. 380 images were used for training and
67 for choosing the checkpoint (epoch 10 of 12, validation Dice 0.911), and the
test images for neither. An epoch takes about 90 seconds on 2 CPU cores.

### Does adding Dice loss help?

The same run with `--loss bce_dice`, everything else unchanged:

| Loss | Mean IoU | Mean Dice | Precision | Recall |
|---|---|---|---|---|
| BCE | 0.863 | 0.924 | 0.928 | 0.926 |
| BCE + Dice | 0.866 | 0.926 | 0.939 | 0.920 |

Not in a way that matters here. Dice improves by 0.002 on average, and on 33 of
the 50 test images. Each loss was trained once, with one seed, and a gap this
small could come from the seed alone. Dice loss is meant for small foregrounds,
and nuclei cover 14% of the pixels in these images, so cross-entropy already
sees plenty of foreground. The default stays BCE. The numbers for the second
run are in `results/bce_dice/`.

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
and recall to `results/metrics.json` and the worst, median and best image to
`results/examples.png`. The scores are given both as the mean over images and with the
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
- `prepare_dsb2018.py`: converts the nucleus dataset to the layout above
- `results/`: metrics, example figure and training log of the reported run
- `predict.py`: inference + mask/overlay visualization
- `requirements.txt`: dependencies

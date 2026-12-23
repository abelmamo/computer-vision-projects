# Computer vision projects

[![tests](https://github.com/abelmamo/computer-vision-projects/actions/workflows/tests.yml/badge.svg)](https://github.com/abelmamo/computer-vision-projects/actions/workflows/tests.yml)

Six computer vision projects in PyTorch, from a CNN trained from scratch to a
nucleus instance segmentation pipeline for microscopy and an unsupervised
defect detector. Each folder has its own README with setup, training and
inference commands, and the five trained projects include their measured
results in a `results/` folder.

| Project | Task | Approach | Result |
|---|---|---|---|
| [`biomedical-cell-segmentation`](./biomedical-cell-segmentation) | Nucleus instance segmentation | U-Net predicting foreground + boundary maps, watershed splitting, per-nucleus morphology export | F1 0.809 at IoU 0.5 on 50 held-out DSB2018 images (0.731 without the boundary map) |
| [`surface-defect-detection`](./surface-defect-detection) | Unsupervised anomaly detection and localization | PatchCore written from scratch (frozen WideResNet-50 patch features, greedy coreset memory bank), trained on defect-free tiles only, autoencoder baseline | Image AUROC 0.836 (95% CI 0.74 to 0.91) on 67 unseen magnetic tiles; a random image split, which leaks photos of the same tile, would report 0.966 |
| [`image-classifier`](./image-classifier) | Image classification | CNN trained from scratch on CIFAR-10 | 80.8% test accuracy |
| [`object-detection`](./object-detection) | Object detection | YOLOv8n fine-tuned with Ultralytics | mAP50 0.994 on the medical-pills validation set |
| [`image-segmentation`](./image-segmentation) | Binary semantic segmentation | U-Net trained from scratch | Dice 0.924, IoU 0.863 on 50 held-out DSB2018 images |
| [`face-detection-recognition`](./face-detection-recognition) | Face detection + recognition | OpenCV Haar cascade + `face_recognition` embeddings | Code only |

![Nucleus segmentation on crowded test images](biomedical-cell-segmentation/results/examples.png)

## How the results were produced

All numbers come from the scripts in this repository, run on CPU with a fixed
seed (`--seed 0`). Test sets are used only for reporting, never for choosing
a checkpoint or a setting. The pill dataset has no test split, so that project
reports validation numbers. The magnetic tile dataset photographs each tile
several times, so that project splits by physical tile rather than by image.
Each project's README lists the exact commands, and its `results/` folder holds the metrics file, training log and figures.

## Tests

`tests/` has fast CPU checks with synthetic data: model output shapes, the
foreground and boundary targets built from instance labels, the watershed
split of touching nuclei, the filtering of small seed fragments, the IoU
matching used for evaluation, and for PatchCore the greedy coreset,
nearest-neighbor search, position normalization, tile-grouped split and
tile-level bootstrap. They also cover the segmentation scores, split and
augmentation, face matching and its error rates, and saving detections on a
video. They run on every push through GitHub Actions.

```bash
pip install torch torchvision scikit-image scikit-learn scipy pillow numpy matplotlib opencv-python-headless pytest
pytest -q tests
```

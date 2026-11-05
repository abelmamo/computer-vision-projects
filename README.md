# Computer vision projects

[![tests](https://github.com/abelmamo/computer-vision-projects/actions/workflows/tests.yml/badge.svg)](https://github.com/abelmamo/computer-vision-projects/actions/workflows/tests.yml)

Nine computer vision and biomedical imaging projects, from a CNN trained
from scratch to label-free 3D cell imaging and two-photon neuroscience data.
Each folder has its own README with setup, training and inference commands,
and seven of them include their measured results in a `results/` folder.

| Project | Task | Approach | Result |
|---|---|---|---|
| [`biomedical-cell-segmentation`](./biomedical-cell-segmentation) | Nucleus instance segmentation | U-Net predicting foreground + boundary maps, watershed splitting, per-nucleus morphology export | F1 0.809 at IoU 0.5 on 50 held-out DSB2018 images (0.731 without the boundary map) |
| [`quantitative-phase-imaging`](./quantitative-phase-imaging) | Label-free cell imaging | Off-axis hologram reconstruction: side-lobe filtering, background division, unwrapping, dry mass | Phase RMSE 0.025 rad, dry mass within 0.23% (median) on 200 simulated test cells |
| [`holotomography`](./holotomography) | 3D label-free cell imaging | Optical diffraction tomography: Rytov approximation, Fourier diffraction theorem, Gerchberg-Papoulis to fill the missing cone | RI RMSE 0.0049 on 8 simulated cells (0.0083 without the constraint, 0.0112 with Born) |
| [`virtual-staining`](./virtual-staining) | Predicting a nuclear stain from phase | U-Net trained on phase / DNA-stain pairs, watershed nucleus segmentation | Nucleus F1 0.993 from the virtual stain (0.995 from the real stain, 0.245 for a linear baseline) |
| [`calcium-imaging-analysis`](./calcium-imaging-analysis) | Two-photon neuron and spike detection | Motion correction, correlation-image ROI detection, neuropil correction, OASIS deconvolution vs. a 1D CNN | Neuron detection F1 0.835 (0.718 from the mean image); spike F1 0.946 with the CNN, 0.849 with OASIS, on 10 simulated test movies |
| [`image-classifier`](./image-classifier) | Image classification | CNN trained from scratch on CIFAR-10 | 80.8% test accuracy |
| [`object-detection`](./object-detection) | Object detection | YOLOv8n fine-tuned with Ultralytics | mAP50 0.994 on the medical-pills validation set |
| [`image-segmentation`](./image-segmentation) | Binary semantic segmentation | U-Net trained from scratch | Code only |
| [`face-detection-recognition`](./face-detection-recognition) | Face detection + recognition | OpenCV Haar cascade + `face_recognition` embeddings | Code only |

![Nucleus segmentation on crowded test images](biomedical-cell-segmentation/results/examples.png)

## How the results were produced

All numbers come from the scripts in this repository, run on CPU with a fixed
seed (`--seed 0`). Test sets are used only for reporting, never for choosing
a checkpoint or a setting. The pill dataset has no test split, so that project
reports validation numbers. The phase imaging, holotomography, virtual
staining and calcium imaging projects use simulated data with a known ground truth (each README describes the
simulation and what it leaves out), with separate random seeds for
calibration and testing. Each project's README lists the exact commands,
and its `results/` folder holds the metrics file, training log and figures.

## Tests

`tests/` has fast CPU checks with synthetic data: model output shapes, the
foreground and boundary targets built from instance labels, the watershed
split of touching nuclei, the filtering of small seed fragments, the IoU
matching used for evaluation, hologram phase reconstruction and dry mass,
3D refractive index reconstruction, virtual staining data and nucleus
splitting, motion correction, neuron detection and spike deconvolution. They run on every push through GitHub Actions.

```bash
pip install torch torchvision scikit-image scipy pillow numpy matplotlib pytest
pytest -q tests
```

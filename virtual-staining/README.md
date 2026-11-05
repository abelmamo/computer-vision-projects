# Virtual Staining: Predicting a Nuclear Stain from Label-Free Phase Images

A U-Net that looks at a quantitative phase image of unlabeled cells and
predicts what a DNA stain (such as Hoechst) would show, then finds the nuclei
in that prediction. Staining is the usual way to find nuclei, but dyes take
time, can harm living cells, and use up a fluorescence channel. Phase
imaging needs no label at all. If a network can read the nuclei from phase,
the stain becomes optional.

The image pairs are simulated, so the noise-free stain and the true nucleus
outlines are known (`phantoms.py`). The simulation is built so that phase
alone is ambiguous:

- the nucleus's refractive index ranges from slightly below to slightly
  above the cytoplasm's, so it can be invisible as a brightness change;
- lipid droplets are small and very bright in phase, but hold no DNA;
- nucleoli are bright in phase and dark in the DNA stain;
- about 12% of cells are dividing: rounded and thick, with condensed,
  very bright chromosomes;
- the phase has reconstruction noise and a slight background tilt, and the
  stain has blur, background and photon noise.

## Results

200 test pairs (1,242 nuclei), never seen in training or validation. The
same nucleus segmentation (`segment.py`: threshold, then a distance-transform
watershed) runs on three inputs, each with its threshold chosen on 200
validation pairs. A nucleus is found if a predicted one overlaps it with
IoU above 0.5.

| Input to segmentation | Correlation with the noise-free stain | Precision | Recall | F1 | Count error per image |
|---|---|---|---|---|---|
| Linear prediction from phase (baseline) | 0.524 | 0.262 | 0.231 | 0.245 | 1.22 |
| **Virtual stain (U-Net on phase)** | **0.826** | **0.993** | **0.993** | **0.993** | **0.00** |
| Real stain (reference) | 0.985 | 0.993 | 0.998 | 0.995 | 0.03 |

The linear baseline predicts the stain from the phase and its local
contrast, fitted by least squares on 300 training pairs. It can only follow
phase brightness, which also rises at lipid droplets, nucleoli and thick
cytoplasm, and stays flat over nuclei that match their cytoplasm, so its
segmentation fails.
The U-Net learned where nuclei are from context: their position in the cell,
the nucleoli inside them and the shape of the cell around them. Its
segmentation is within 0.002 F1 of segmenting the real stain.

![Phase input, real stain, virtual stain and nuclei found](results/examples.png)

The correlation of 0.826 shows what the network cannot do. It predicts
where the DNA is and roughly how much, but not the grain of the chromatin
or the shape of condensed chromosomes in dividing cells (top and bottom
rows). In the simulation, that texture is not present in the phase image
at all, so no method could recover it from phase. The virtual stain is
reliable for finding and counting nuclei, not for studying chromatin.

**What these numbers mean.** The cells, the nuclei and both images come from
one simulator, and the network was trained on it. Real phase images have
cell types, focus changes and artifacts that the simulation leaves out, and
published virtual staining on real cells needs real paired training data
(for example Christiansen et al., 2018; Ounkomol et al., 2018). This project
shows the full method and how to evaluate it honestly; a model for real
microscopes would be trained on real image pairs with the same code.

## Training

![Training and validation curves](results/training_curves.png)

| Setting | Value |
|---|---|
| Data | 1,500 training pairs (seeds 10000+), 200 validation pairs (seeds 5000+) |
| Input | Phase in radians / 2 |
| Target | The noisy stain image (as a real experiment would have), in units of a typical nucleus |
| Model | U-Net, 3 downsampling levels, 16 to 128 channels, 482,449 parameters |
| Augmentation | Random 64 x 64 crops, 90-degree rotations, flips |
| Loss | L1 |
| Optimizer | Adam, learning rate 1e-3 with cosine decay, batch 16, 3,000 steps |
| Hardware | CPU, about 9 minutes on 2 cores |

The checkpoint with the best validation correlation (step 2,750) is used for
everything above. Training error is higher than validation error because
training is measured on 64-pixel crops, which hold more cell and less empty
background than the full validation images.

## Setup

```bash
pip install -r requirements.txt
```

## Reproduce the results

```bash
python train.py --n-train 1500 --steps 3000 --log results/training_log.csv
python evaluate.py --checkpoint stain_unet.pt --log results/training_log.csv
```

## Files

| File | Contents |
|---|---|
| `phantoms.py` | Simulated phase and stain pairs, with true nucleus outlines |
| `unet.py` | U-Net with a linear output |
| `train.py` | Training loop with a CSV log and best-checkpoint saving |
| `segment.py` | Threshold + watershed nucleus segmentation, instance F1 |
| `evaluate.py` | Linear baseline, threshold choice on validation, test metrics, figures |
| `results/` | Metrics, chosen thresholds, training log and figures |

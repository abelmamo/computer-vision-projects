"""
Trains the U-Net to predict the DNA stain from the phase image.

Training pairs (seeds 10000+) and validation pairs (seeds 5000+) never
overlap with the test pairs (seeds 0+) used in evaluate.py. The network
trains on random 64 x 64 crops with random 90-degree rotations and flips,
and is validated on full 128 x 128 images. Like a real experiment, the
target is the noisy stain image; the noise-free stain is only used in
evaluate.py, to measure how close the prediction gets to the truth.

    python train.py --n-train 1500 --steps 3000 --log results/training_log.csv
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from phantoms import Field, make_set, normalize_phase, normalize_stain
from unet import StainUNet

HERE = Path(__file__).resolve().parent


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.ravel() - a.mean(), b.ravel() - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12))


@torch.no_grad()
def predict(model, phases: np.ndarray, batch: int = 32) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(phases), batch):
        x = torch.from_numpy(normalize_phase(phases[i: i + batch]))[:, None]
        out.append(model(x)[:, 0].numpy())
    return np.concatenate(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-train", type=int, default=1500)
    parser.add_argument("--n-val", type=int, default=200)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--crop", type=int, default=64)
    parser.add_argument("--base", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val-every", type=int, default=250)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log", default="results/training_log.csv")
    parser.add_argument("--out", default="stain_unet.pt")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    field = Field()
    train = make_set(field, range(10000, 10000 + args.n_train))
    val = make_set(field, range(5000, 5000 + args.n_val))
    x_train = normalize_phase(train["phase"])
    y_train = normalize_stain(train["stain"], field.stain_photons)
    y_val = normalize_stain(val["stain"], field.stain_photons)
    print(f"{args.n_train} training and {args.n_val} validation pairs")

    model = StainUNet(base=args.base)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    best = -1.0
    Path(args.log).parent.mkdir(parents=True, exist_ok=True)
    with open(args.log, "w", newline="") as f:
        csv.writer(f).writerow(["step", "train_l1", "val_l1", "val_pearson"])

    n, c = x_train.shape[-1], args.crop
    running = []
    for step in range(1, args.steps + 1):
        model.train()
        idx = rng.integers(0, len(x_train), args.batch)
        ys, xs = rng.integers(0, n - c + 1, args.batch), rng.integers(0, n - c + 1, args.batch)
        xb = np.stack([x_train[i, a: a + c, b: b + c] for i, a, b in zip(idx, ys, xs)])
        yb = np.stack([y_train[i, a: a + c, b: b + c] for i, a, b in zip(idx, ys, xs)])
        k, flip = rng.integers(0, 4), rng.random() < 0.5
        xb, yb = np.rot90(xb, k, axes=(1, 2)), np.rot90(yb, k, axes=(1, 2))
        if flip:
            xb, yb = xb[:, :, ::-1], yb[:, :, ::-1]
        x = torch.from_numpy(np.ascontiguousarray(xb))[:, None]
        y = torch.from_numpy(np.ascontiguousarray(yb))[:, None]
        loss = (model(x) - y).abs().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        running.append(loss.item())

        if step % args.val_every == 0 or step == args.steps:
            pred = predict(model, val["phase"])
            val_l1 = float(np.abs(pred - y_val).mean())
            val_r = float(np.mean([pearson(p, t) for p, t in zip(pred, y_val)]))
            with open(args.log, "a", newline="") as f:
                csv.writer(f).writerow([step, round(float(np.mean(running)), 5), round(val_l1, 5), round(val_r, 5)])
            note = ""
            if val_r > best:
                best = val_r
                torch.save({"model": model.state_dict(), "base": args.base, "step": step}, args.out)
                note = " (saved)"
            print(f"step {step}: train L1 {np.mean(running):.4f}, val L1 {val_l1:.4f}, val r {val_r:.4f}{note}")
            running = []


if __name__ == "__main__":
    main()

"""
Trains the autoencoder baseline on the defect-free training tiles (the same
tiles that build the PatchCore memory bank).

    python train_ae.py --data-dir Magnetic-tile-defect-datasets. --epochs 40
"""
import argparse
import csv
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from autoencoder import ConvAutoencoder
from dataset import TileDataset, find_samples, split_samples


def main():
    parser = argparse.ArgumentParser(description="Train the autoencoder baseline")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--img-size", type=int, default=256)
    parser.add_argument("--latent-channels", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--random-split", action="store_true",
                        help="Split by image instead of by tile (leaks; for comparison only)")
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--out", default="autoencoder.pt")
    parser.add_argument("--log", default="results/ae_training_log.csv")
    args = parser.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    split = split_samples(find_samples(args.data_dir), seed=args.seed, by_tile=not args.random_split)
    train_loader = DataLoader(TileDataset(split["train"], args.img_size, augment=True),
                              batch_size=args.batch_size, shuffle=True, drop_last=True)
    # Reconstruction loss on the defect-free validation tiles, for monitoring only.
    val_good = [s for s in split["val"] if not s.is_defect]
    val_loader = DataLoader(TileDataset(val_good, args.img_size), batch_size=args.batch_size)

    model = ConvAutoencoder(args.latent_channels)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.MSELoss()

    with open(args.log, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_mse", "val_good_mse", "seconds"])

    for epoch in range(1, args.epochs + 1):
        model.train()
        start, total, count = time.time(), 0.0, 0
        for images, _, _ in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(images), images)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(images)
            count += len(images)
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_mse = np.mean([criterion(model(x), x).item() for x, _, _ in val_loader])
        elapsed = time.time() - start
        print(f"Epoch {epoch:02d}/{args.epochs} | train MSE {total / count:.5f} | "
              f"val (good) MSE {val_mse:.5f} | {elapsed:.0f}s", flush=True)
        with open(args.log, "a", newline="") as f:
            csv.writer(f).writerow([epoch, round(total / count, 6), round(float(val_mse), 6), round(elapsed, 1)])

    torch.save({"state_dict": model.state_dict(), "latent_channels": args.latent_channels,
                "img_size": args.img_size, "split": "by_image" if args.random_split else "by_tile",
                "seed": args.seed}, args.out)
    print(f"Saved {args.out} (final epoch)")


if __name__ == "__main__":
    main()

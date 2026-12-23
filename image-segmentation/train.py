import argparse
import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
from torch.utils.data import DataLoader, random_split

from dataset import Augmented, SegmentationDataset
from losses import BCEDiceLoss
from unet import UNet


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def split_dataset(dataset, val_split: float, seed: int):
    """Seeded train/validation split. It does not depend on any other random call."""
    val_size = max(1, int(len(dataset) * val_split))
    generator = torch.Generator().manual_seed(seed)
    return random_split(dataset, [len(dataset) - val_size, val_size], generator=generator)


def make_mask_transform(img_size: int):
    """Resize a PIL mask and convert to a binary (0/1) float tensor of shape (1, H, W)."""

    def transform(mask):
        mask = TF.resize(mask, (img_size, img_size), interpolation=TF.InterpolationMode.NEAREST)
        mask = TF.to_tensor(mask)  # (1, H, W), values in [0, 1]
        return (mask > 0.5).float()

    return transform


def dice_coefficient(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    pred = torch.sigmoid(pred)
    pred = (pred > 0.5).float()
    intersection = (pred * target).sum(dim=(1, 2, 3))
    union = pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    dice = (2 * intersection + eps) / (union + eps)
    return dice.mean()


def evaluate(model, loader, device):
    model.eval()
    total_dice = 0.0
    with torch.no_grad():
        for images, masks in loader:
            images, masks = images.to(device), masks.to(device)
            preds = model(images)
            total_dice += dice_coefficient(preds, masks).item() * images.size(0)
    return total_dice / len(loader.dataset)


def main():
    parser = argparse.ArgumentParser(description="Train a U-Net for binary image segmentation")
    parser.add_argument("--images-dir", required=True, help="Directory of input images")
    parser.add_argument("--masks-dir", required=True, help="Directory of ground-truth masks")
    parser.add_argument("--img-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--val-split", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--base-channels", type=int, default=64,
                        help="Width of the first U-Net level (16 trains quickly on CPU)")
    parser.add_argument("--loss", choices=("bce", "bce_dice"), default="bce")
    parser.add_argument("--augment", action="store_true",
                        help="Random flips and 90-degree rotations (for images with no fixed 'up')")
    parser.add_argument("--out", default="unet.pt")
    parser.add_argument("--log", default="training_log.csv",
                        help="Per-epoch loss and validation Dice are written here")
    parser.add_argument("--val-list", default="val_files.txt",
                        help="The names of the validation images are written here")
    args = parser.parse_args()

    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    image_transform = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
    ])
    mask_transform = make_mask_transform(args.img_size)

    full_dataset = SegmentationDataset(
        args.images_dir, args.masks_dir,
        image_transform=image_transform, mask_transform=mask_transform,
    )

    train_set, val_set = split_dataset(full_dataset, args.val_split, args.seed)
    val_names = sorted(full_dataset.pairs[i][0].stem for i in val_set.indices)
    Path(args.val_list).write_text("\n".join(val_names) + "\n")
    print(f"Train images: {len(train_set)} | validation images: {len(val_set)}")

    if args.augment:
        train_set = Augmented(train_set)

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=2)

    model = UNet(in_channels=3, num_classes=1, base_channels=args.base_channels).to(device)
    criterion = BCEDiceLoss() if args.loss == "bce_dice" else nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    with open(args.log, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "val_dice", "seconds"])

    best_dice = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        start = time.time()

        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)

            optimizer.zero_grad()
            preds = model(images)
            loss = criterion(preds, masks)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)

        train_loss = running_loss / len(train_loader.dataset)
        val_dice = evaluate(model, val_loader, device)

        elapsed = time.time() - start
        print(f"Epoch {epoch:02d}/{args.epochs} | loss: {train_loss:.4f} | "
              f"val_dice: {val_dice:.4f} | {elapsed:.1f}s", flush=True)
        with open(args.log, "a", newline="") as f:
            csv.writer(f).writerow([epoch, round(train_loss, 5), round(val_dice, 5), round(elapsed, 1)])

        if val_dice > best_dice:
            best_dice = val_dice
            torch.save({"model_state": model.state_dict(), "base_channels": args.base_channels,
                        "epoch": epoch}, args.out)
            print(f"  -> saved new best model ({best_dice:.4f}) to {args.out}")

    print(f"Training done. Best val Dice: {best_dice:.4f}")


if __name__ == "__main__":
    main()

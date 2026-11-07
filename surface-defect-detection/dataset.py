"""
Magnetic Tile Defect dataset (Huang et al., 2020): loading and the fixed
train / validation / test split.

Layout, as in https://github.com/abin24/Magnetic-tile-defect-datasets.
  <data-dir>/MT_Free/Imgs/<name>.jpg       defect-free tile
  <data-dir>/MT_<Type>/Imgs/<name>.jpg     tile with a defect of that type
  <data-dir>/MT_<Type>/Imgs/<name>.png     pixel mask of the defect

The split is the only place where labels decide which image goes where.
Training and calibration see defect-free tiles only. Validation and test
both hold defect-free and defective tiles, and about 1/3 of each defect
type goes to validation, the rest to test.

The dataset photographs each physical tile several times (file prefixes
exp1 to exp6, consecutive frame numbers), and sometimes crops both a
defective and a defect-free region from the same photo. So the split is
made by tile, not by image: images whose frame numbers lie within 200 of
each other form one group, and every group goes entirely to one split.
Splitting by image would put other photos of a test tile into the memory
bank, which makes the test easier than new tiles would be.
"""
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

DEFECT_TYPES = ["Blowhole", "Break", "Crack", "Fray", "Uneven"]
GOOD = "good"


@dataclass(frozen=True)
class Sample:
    image_path: Path
    mask_path: Path
    defect_type: str  # "good" or one of DEFECT_TYPES

    @property
    def is_defect(self) -> bool:
        return self.defect_type != GOOD


def find_samples(data_dir: str) -> list[Sample]:
    root = Path(data_dir)
    folders = [("MT_Free", GOOD)] + [(f"MT_{t}", t) for t in DEFECT_TYPES]
    samples = []
    for folder, defect_type in folders:
        image_dir = root / folder / "Imgs"
        if not image_dir.is_dir():
            raise FileNotFoundError(f"Missing folder: {image_dir}")
        for image_path in sorted(image_dir.glob("*.jpg")):
            samples.append(Sample(image_path, image_path.with_suffix(".png"), defect_type))
    return samples


def frame_number(sample: Sample) -> int | None:
    """The frame number in names like exp3_num_321466.jpg, or None."""
    match = re.search(r"num_(\d+)", sample.image_path.stem)
    return int(match.group(1)) if match else None


def tile_groups(samples: list[Sample], max_gap: int = 200) -> list[list[int]]:
    """Indices of samples grouped by physical tile, across all classes.

    Sorted by frame number, a new group starts wherever the gap to the
    previous frame exceeds `max_gap`. Samples without a frame number are
    groups of their own.
    """
    numbered = sorted((n, i) for i, s in enumerate(samples) if (n := frame_number(s)) is not None)
    groups = [[i] for i, s in enumerate(samples) if frame_number(s) is None]
    previous = None
    for n, i in numbered:
        if previous is None or n - previous > max_gap:
            groups.append([])
        groups[-1].append(i)
        previous = n
    return groups


def split_samples(samples: list[Sample], seed: int = 0, n_val_good: int = 150,
                  n_test_good: int = 250, n_calibration: int = 52,
                  val_defect_fraction: float = 1 / 3, by_tile: bool = True) -> dict:
    """Seeded split into {"train", "calibration", "val", "test"} lists of samples.

    "train" builds the memory bank (and trains the autoencoder baseline).
    "calibration" is a separate set of defect-free tiles used only to measure
    the normal spread of PatchCore scores at each position. With by_tile,
    sizes are reached group by group, so they can be slightly larger than
    requested. by_tile=False gives the image-level random split, kept only
    to measure how much it overstates the results.
    """
    if not by_tile:
        return _split_by_image(samples, seed, n_val_good, n_test_good, n_calibration, val_defect_fraction)

    rng = np.random.RandomState(seed)
    groups = tile_groups(samples)
    groups = [groups[i] for i in rng.permutation(len(groups))]
    split = {"train": [], "calibration": [], "val": [], "test": []}

    # Groups with a defect go to validation or test, about 1/3 of each
    # type's images to validation. Defect-free crops of those tiles go along.
    totals = Counter(s.defect_type for s in samples if s.is_defect)
    in_val = Counter()
    for group in groups:
        types = Counter(samples[i].defect_type for i in group if samples[i].is_defect)
        if not types:
            continue
        main_type = types.most_common(1)[0][0]
        part = "val" if in_val[main_type] < val_defect_fraction * totals[main_type] else "test"
        if part == "val":
            in_val.update(types)
        split[part] += [samples[i] for i in group]

    def n_good(part):
        return sum(not s.is_defect for s in split[part])

    for group in groups:
        if any(samples[i].is_defect for i in group):
            continue
        if n_good("test") < n_test_good:
            part = "test"
        elif n_good("val") < n_val_good:
            part = "val"
        elif n_good("calibration") < n_calibration:
            part = "calibration"
        else:
            part = "train"
        split[part] += [samples[i] for i in group]
    if not split["train"]:
        raise ValueError("Not enough defect-free images left for training")
    return split


def _split_by_image(samples, seed, n_val_good, n_test_good, n_calibration, val_defect_fraction):
    rng = np.random.RandomState(seed)
    good = [s for s in samples if not s.is_defect]
    order = rng.permutation(len(good))
    good = [good[i] for i in order]
    held_out = n_test_good + n_val_good + n_calibration
    if held_out >= len(good):
        raise ValueError("Not enough defect-free images left for training")

    split = {
        "test": good[:n_test_good],
        "val": good[n_test_good:n_test_good + n_val_good],
        "calibration": good[n_test_good + n_val_good:held_out],
        "train": good[held_out:],
    }
    for defect_type in DEFECT_TYPES:
        of_type = [s for s in samples if s.defect_type == defect_type]
        order = rng.permutation(len(of_type))
        n_val = int(round(len(of_type) * val_defect_fraction))
        split["val"] += [of_type[i] for i in order[:n_val]]
        split["test"] += [of_type[i] for i in order[n_val:]]
    return split


def load_image(path: Path, img_size: int) -> np.ndarray:
    """Grayscale image resized to img_size x img_size, float32 in [0, 1]."""
    image = Image.open(path).convert("L").resize((img_size, img_size), Image.BILINEAR)
    return np.asarray(image, dtype=np.float32) / 255.0


def load_mask(path: Path, img_size: int) -> np.ndarray:
    """Binary defect mask at img_size x img_size. Defect-free tiles get all zeros."""
    if not path.exists():
        return np.zeros((img_size, img_size), dtype=bool)
    # The masks hold soft edges (values 1..254), so binarize at the midpoint
    # before and after resizing.
    mask = (np.asarray(Image.open(path).convert("L")) >= 128).astype(np.float32)
    mask = Image.fromarray(mask).resize((img_size, img_size), Image.BILINEAR)
    return np.asarray(mask) >= 0.5


class TileDataset(Dataset):
    """Returns (image 1xHxW in [0, 1], mask HxW bool, label 0/1)."""

    def __init__(self, samples: list[Sample], img_size: int = 256, augment: bool = False):
        self.samples = samples
        self.img_size = img_size
        self.augment = augment

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        image = load_image(sample.image_path, self.img_size)
        mask = load_mask(sample.mask_path, self.img_size)
        if self.augment:
            # Tiles have vertical grinding texture, so only flips that keep it
            # vertical are used.
            if np.random.rand() < 0.5:
                image, mask = image[:, ::-1], mask[:, ::-1]
            if np.random.rand() < 0.5:
                image, mask = image[::-1, :], mask[::-1, :]
        image = torch.from_numpy(image.copy()).unsqueeze(0)
        mask = torch.from_numpy(mask.copy())
        return image, mask, int(sample.is_defect)

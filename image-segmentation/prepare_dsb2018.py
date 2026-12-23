"""
Converts the DSB2018 nucleus subset released with StarDist into the
images/ + masks/ layout that train.py and evaluate.py read.

    python prepare_dsb2018.py path/to/dsb2018 --out data/nuclei

Every nucleus becomes foreground, so this is the plain "nucleus or
background" task. biomedical-cell-segmentation solves the harder version of
it, where touching nuclei also have to be told apart.
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def to_uint8(image: np.ndarray) -> np.ndarray:
    """Stretches the 1st to 99.8th percentile to 0-255, so dim images are visible too."""
    image = image.astype(np.float32)
    low, high = np.percentile(image, (1.0, 99.8))
    return (np.clip((image - low) / max(high - low, 1e-6), 0, 1) * 255).round().astype(np.uint8)


def convert(source: Path, out: Path) -> int:
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(parents=True, exist_ok=True)
    image_paths = sorted((source / "images").glob("*.tif"))
    if not image_paths:
        raise ValueError(f"No .tif images found in {source / 'images'}")
    for path in image_paths:
        image = np.array(Image.open(path))
        labels = np.array(Image.open(source / "masks" / path.name))
        Image.fromarray(to_uint8(image)).save(out / "images" / f"{path.stem}.png")
        Image.fromarray(((labels > 0) * 255).astype(np.uint8)).save(out / "masks" / f"{path.stem}.png")
    return len(image_paths)


def main():
    parser = argparse.ArgumentParser(description="Convert DSB2018 to binary segmentation folders")
    parser.add_argument("source", help="Unzipped dsb2018 folder, containing train/ and test/")
    parser.add_argument("--out", default="data/nuclei")
    args = parser.parse_args()
    for part in ("train", "test"):
        n = convert(Path(args.source) / part, Path(args.out) / part)
        print(f"{part}: {n} images")


if __name__ == "__main__":
    main()

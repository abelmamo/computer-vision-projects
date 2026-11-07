"""
PatchCore (Roth et al., "Towards Total Recall in Industrial Anomaly
Detection", CVPR 2022), written from scratch in PyTorch.

The idea: a network pretrained on ImageNet already describes local texture
well. Describe every patch of every defect-free training tile with those
features and keep them in a memory bank. A test patch is anomalous if it is
far from every patch in the bank. No defect is ever seen during fitting.

1. Features: WideResNet-50 layer2 and layer3 activations, averaged over
   each 3x3 neighborhood, layer3 upsampled to the layer2 grid, both reduced
   to `embed_dim` channels and averaged. At 256 x 256 input this gives a
   32 x 32 grid of patch features, each covering an 8 x 8 pixel cell.
2. Memory bank: a greedy k-center coreset keeps a small subset of the
   training patches that still covers all of them.
3. Scoring: each test patch's distance to its nearest bank patch.
4. Position normalization (added here, not part of the original method):
   on defect-free tiles, patches on the image border are much more variable
   than interior ones, because every tile is cropped differently. So each
   position's distance is turned into a z-score, using the mean and standard
   deviation of distances at that position on separate defect-free
   calibration tiles.
5. The image score is the largest patch score. The anomaly map is the patch
   grid upsampled to the image and smoothed with a Gaussian.
"""
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from scipy.ndimage import gaussian_filter
from torch.utils.data import DataLoader

from dataset import TileDataset

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class FeatureExtractor(nn.Module):
    """Frozen WideResNet-50 returning locally aggregated mid-level patch features."""

    def __init__(self, weights_path: str | None = None, embed_dim: int = 1024):
        super().__init__()
        wrn = torchvision.models.wide_resnet50_2(weights=None)
        if weights_path is not None:
            state = torch.load(weights_path, map_location="cpu", weights_only=True)
            wrn.load_state_dict(state)
        self.stem = nn.Sequential(wrn.conv1, wrn.bn1, wrn.relu, wrn.maxpool, wrn.layer1)
        self.layer2 = wrn.layer2
        self.layer3 = wrn.layer3
        self.embed_dim = embed_dim
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    def _reduce(self, f: torch.Tensor) -> torch.Tensor:
        """(B, C, h, w) -> (B, h, w, embed_dim) by averaging adjacent channels."""
        b, c, h, w = f.shape
        f = f.permute(0, 2, 3, 1).reshape(b * h * w, 1, c)
        return F.adaptive_avg_pool1d(f, self.embed_dim).reshape(b, h, w, self.embed_dim)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 1, H, W) grayscale in [0, 1]. Returns (B, H/8, W/8, embed_dim)."""
        x = (x.repeat(1, 3, 1, 1) - self.mean) / self.std
        f2 = self.layer2(self.stem(x))
        f3 = self.layer3(f2)
        # Each patch feature becomes the mean of its 3x3 neighborhood, which
        # widens the receptive field without going deeper into the network.
        f2 = F.avg_pool2d(f2, 3, stride=1, padding=1, count_include_pad=False)
        f3 = F.avg_pool2d(f3, 3, stride=1, padding=1, count_include_pad=False)
        f3 = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        return (self._reduce(f2) + self._reduce(f3)) / 2


@torch.no_grad()
def extract_features(extractor: FeatureExtractor, samples: list, img_size: int,
                     batch_size: int = 16, cache_path: str | None = None) -> torch.Tensor:
    """Patch features for every sample, as (n_images, h, w, embed_dim) float16.

    float16 halves the memory of the training set (about 500 tiles x 1024
    patches x 1024 dims is 1 GB) and changes nearest-neighbor distances by
    well under 0.1%.
    """
    if cache_path is not None and Path(cache_path).exists():
        cached = torch.load(cache_path, weights_only=True)
        if cached["paths"] == [str(s.image_path) for s in samples] and cached["img_size"] == img_size:
            return cached["features"]
    loader = DataLoader(TileDataset(samples, img_size), batch_size=batch_size, shuffle=False)
    features, start = None, 0
    for images, _, _ in loader:
        emb = extractor(images).to(torch.float16)
        if features is None:
            features = torch.empty((len(samples),) + emb.shape[1:], dtype=torch.float16)
        features[start:start + len(emb)] = emb
        start += len(emb)
    if cache_path is not None:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"paths": [str(s.image_path) for s in samples], "img_size": img_size,
                    "features": features}, cache_path)
    return features


def greedy_coreset(features: torch.Tensor, n_select: int, proj_dim: int = 128,
                   seed: int = 0, chunk: int = 65536) -> torch.Tensor:
    """Row indices chosen by greedy k-center selection.

    Each step adds the point that is farthest from everything chosen so far,
    so the subset covers the whole set, rare patches included. Distances are
    computed on a random projection to `proj_dim` dimensions (approximately
    distance-preserving, Johnson-Lindenstrauss), which makes each step one
    matrix-vector product.
    """
    n, d = features.shape
    g = torch.Generator().manual_seed(seed)
    proj = torch.randn(d, proj_dim, generator=g) / math.sqrt(proj_dim)
    z = torch.empty(n, proj_dim)
    for i in range(0, n, chunk):
        z[i:i + chunk] = features[i:i + chunk].float() @ proj
    sq_norm = (z * z).sum(1)

    selected = torch.empty(n_select, dtype=torch.long)
    selected[0] = torch.randint(n, (1,), generator=g)
    min_dist = sq_norm - 2 * (z @ z[selected[0]]) + sq_norm[selected[0]]
    for k in range(1, n_select):
        idx = torch.argmax(min_dist)
        selected[k] = idx
        torch.minimum(min_dist, sq_norm - 2 * (z @ z[idx]) + sq_norm[idx], out=min_dist)
    return selected


def random_subset(n: int, n_select: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randperm(n, generator=g)[:n_select]


def nearest_distances(queries: torch.Tensor, bank: torch.Tensor, chunk: int = 8192) -> torch.Tensor:
    """Euclidean distance from each query row to its nearest row of `bank`."""
    q = queries.float()
    q_sq = (q * q).sum(1, keepdim=True)
    best = torch.full((q.shape[0],), float("inf"))
    for i in range(0, bank.shape[0], chunk):
        b = bank[i:i + chunk].float()
        d = q_sq - 2 * (q @ b.T) + (b * b).sum(1)[None]
        best = torch.minimum(best, d.min(1).values)
    return best.clamp_min(0).sqrt()


def build_bank(train_features: torch.Tensor, coreset_fraction: float, method: str = "greedy",
               seed: int = 0) -> torch.Tensor:
    """train_features: (n_images, h, w, D). Returns the memory bank (M, D) in float32."""
    flat = train_features.reshape(-1, train_features.shape[-1])
    n_select = max(1, int(round(flat.shape[0] * coreset_fraction)))
    if coreset_fraction >= 1.0:
        return flat.float()
    if method == "greedy":
        idx = greedy_coreset(flat, n_select, seed=seed)
    elif method == "random":
        idx = random_subset(flat.shape[0], n_select, seed=seed)
    else:
        raise ValueError(f"Unknown coreset method: {method}")
    return flat[idx].float()


def patch_distances(features: torch.Tensor, bank: torch.Tensor) -> torch.Tensor:
    """features: (n_images, h, w, D). Returns (n_images, h, w) nearest-neighbor distances."""
    n, h, w, d = features.shape
    return torch.stack([nearest_distances(f.reshape(-1, d), bank).reshape(h, w) for f in features])


def calibrate(distances: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-position mean and standard deviation of distances on defect-free tiles."""
    return distances.mean(0), distances.std(0).clamp_min(1e-6)


def scores_and_maps(distances: torch.Tensor, img_size: int, blur_sigma: float = 4.0,
                    position_mean: torch.Tensor | None = None,
                    position_std: torch.Tensor | None = None) -> tuple[np.ndarray, np.ndarray]:
    """distances: (n, h, w). Returns image scores (n,) and anomaly maps (n, img_size, img_size).

    With position statistics, each patch score is a z-score: how many
    standard deviations it lies above what defect-free tiles show at that
    position. Without them, it is the raw distance (original PatchCore).
    """
    if position_mean is not None:
        distances = (distances - position_mean) / position_std
    scores = distances.flatten(1).max(1).values.numpy()
    up = F.interpolate(distances[:, None], size=(img_size, img_size), mode="bilinear", align_corners=False)
    maps = np.stack([gaussian_filter(m, sigma=blur_sigma) for m in up[:, 0].numpy()]).astype(np.float32)
    return scores, maps


class PatchCore:
    """Fitted model: feature extractor, memory bank and position statistics, saved to one file."""

    def __init__(self, extractor: FeatureExtractor, bank: torch.Tensor, position_mean: torch.Tensor,
                 position_std: torch.Tensor, img_size: int = 256, blur_sigma: float = 4.0):
        self.extractor = extractor
        self.bank = bank
        self.position_mean = position_mean
        self.position_std = position_std
        self.img_size = img_size
        self.blur_sigma = blur_sigma

    def save(self, path: str, **extra):
        torch.save({"bank": self.bank, "position_mean": self.position_mean,
                    "position_std": self.position_std, "img_size": self.img_size,
                    "blur_sigma": self.blur_sigma, "embed_dim": self.extractor.embed_dim, **extra}, path)

    @classmethod
    def load(cls, path: str, weights_path: str) -> "PatchCore":
        state = torch.load(path, weights_only=True)
        extractor = FeatureExtractor(weights_path, embed_dim=state["embed_dim"])
        return cls(extractor, state["bank"], state["position_mean"], state["position_std"],
                   state["img_size"], state["blur_sigma"])

    def predict(self, images: torch.Tensor, normalize: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """images: (B, 1, H, W) in [0, 1] at self.img_size. Returns scores and maps."""
        distances = patch_distances(self.extractor(images), self.bank)
        if not normalize:
            return scores_and_maps(distances, self.img_size, self.blur_sigma)
        return scores_and_maps(distances, self.img_size, self.blur_sigma,
                               self.position_mean, self.position_std)

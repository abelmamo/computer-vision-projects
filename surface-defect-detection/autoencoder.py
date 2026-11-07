"""
Baseline: a convolutional autoencoder trained from scratch on defect-free
tiles. It learns to reconstruct normal texture, so the reconstruction error
should be high where the input contains something it never learned, a
defect. The 8 x 8 x 32 bottleneck (32x smaller than the 256 x 256 input)
keeps it from simply copying its input.
"""
import numpy as np
import torch
import torch.nn as nn
from scipy.ndimage import gaussian_filter


def _down(c_in, c_out):
    return nn.Sequential(nn.Conv2d(c_in, c_out, 4, 2, 1), nn.BatchNorm2d(c_out), nn.LeakyReLU(0.2, inplace=True))


def _up(c_in, c_out):
    return nn.Sequential(nn.ConvTranspose2d(c_in, c_out, 4, 2, 1), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))


class ConvAutoencoder(nn.Module):
    def __init__(self, latent_channels: int = 32):
        super().__init__()
        self.encoder = nn.Sequential(
            _down(1, 16), _down(16, 32), _down(32, 64), _down(64, 128),
            nn.Conv2d(128, latent_channels, 4, 2, 1),          # 256 -> 8
        )
        self.decoder = nn.Sequential(
            _up(latent_channels, 128), _up(128, 64), _up(64, 32), _up(32, 16),
            nn.ConvTranspose2d(16, 1, 4, 2, 1), nn.Sigmoid(),  # 8 -> 256
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


@torch.no_grad()
def reconstruction_scores(model: ConvAutoencoder, images: torch.Tensor,
                          blur_sigma: float = 4.0) -> tuple[np.ndarray, np.ndarray]:
    """images: (B, 1, H, W). Returns image scores (B,) and anomaly maps (B, H, W).

    The map is the squared reconstruction error, smoothed like PatchCore's
    map. The image score is the maximum of the map.
    """
    model.eval()
    error = ((model(images) - images) ** 2)[:, 0].numpy()
    maps = np.stack([gaussian_filter(e, sigma=blur_sigma) for e in error]).astype(np.float32)
    return maps.reshape(len(maps), -1).max(1), maps

"""
A small 1D convolutional network that reads a dF/F trace and outputs an
expected spike count for every frame.

It sees the trace normalized by its own noise level, so the same model works
for bright and dim neurons. Dilated convolutions give each output frame a
view of about +-2 s of context: the rise before it and the decay after it.
It is trained with a Poisson loss against the true spike counts of traces
extracted (by pipeline.py) from simulated training movies that are never
used for tuning or testing.
"""
import numpy as np
import torch
import torch.nn as nn

from pipeline import noise_sigma


class SpikeCNN(nn.Module):
    def __init__(self, channels: int = 32, dilations=(1, 2, 4, 8, 16)):
        super().__init__()
        layers = [nn.Conv1d(1, channels, 5, padding=2), nn.GELU()]
        for d in dilations:
            layers += [nn.Conv1d(channels, channels, 3, padding=d, dilation=d), nn.GELU()]
        layers += [nn.Conv1d(channels, 1, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):  # x: (batch, 1, frames) -> log rate (batch, frames)
        return self.net(x).squeeze(1)


def normalize(trace: np.ndarray) -> np.ndarray:
    return ((trace - np.percentile(trace, 20)) / (noise_sigma(trace) + 1e-6)).astype(np.float32)


def train(traces: list, spikes: list, steps: int = 2000, crop: int = 256, batch: int = 64,
          lr: float = 2e-3, seed: int = 0, log_every: int = 250) -> SpikeCNN:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x_all = [normalize(t) for t in traces]
    model = SpikeCNN()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    loss_fn = nn.PoissonNLLLoss(log_input=True)
    for step in range(1, steps + 1):
        idx = rng.integers(0, len(x_all), batch)
        xs, ys = [], []
        for i in idx:
            t0 = rng.integers(0, len(x_all[i]) - crop)
            xs.append(x_all[i][t0: t0 + crop])
            ys.append(spikes[i][t0: t0 + crop])
        x = torch.from_numpy(np.stack(xs))[:, None]
        y = torch.from_numpy(np.stack(ys).astype(np.float32))
        loss = loss_fn(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % log_every == 0:
            print(f"  step {step}: Poisson loss {loss.item():.4f}")
    return model.eval()


@torch.no_grad()
def predict_rate(model: SpikeCNN, trace: np.ndarray) -> np.ndarray:
    x = torch.from_numpy(normalize(trace))[None, None]
    return torch.exp(model(x))[0].numpy()

import torch
import torch.nn as nn


class BCEDiceLoss(nn.Module):
    """
    Binary cross-entropy plus soft Dice loss, on logits.

    Cross-entropy averages over pixels, so when the foreground is small the
    background dominates it. Dice loss measures overlap with the foreground
    only. It is computed per image, using probabilities instead of a
    thresholded mask so that it has a gradient.
    """

    def __init__(self, dice_weight: float = 1.0, eps: float = 1.0):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice_weight = dice_weight
        self.eps = eps

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        prob = torch.sigmoid(logits)
        intersection = (prob * target).sum(dim=(1, 2, 3))
        total = prob.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
        dice = (2 * intersection + self.eps) / (total + self.eps)
        return self.bce(logits, target) + self.dice_weight * (1 - dice).mean()

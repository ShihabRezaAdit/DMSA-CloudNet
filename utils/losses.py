import torch
import torch.nn as nn


def dice_loss(pred: torch.Tensor, target: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    p = pred.view(-1)
    t = target.view(-1)
    inter = (p * t).sum()
    return 1.0 - (2.0 * inter + smooth) / (p.sum() + t.sum() + smooth)


class DiceLoss(nn.Module):
    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return dice_loss(pred, target, self.smooth)


class HybridDiceBCELoss(nn.Module):
    """
    Hybrid loss: alpha * Dice + (1 - alpha) * BCE.
    Default alpha=0.5 gives equal weight to both terms.
    """

    def __init__(self, alpha: float = 0.5):
        super().__init__()
        self.alpha = alpha
        self.bce   = nn.BCELoss()
        self.dice  = DiceLoss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.alpha * self.dice(pred, target) + \
               (1.0 - self.alpha) * self.bce(pred, target)

"""Functii de pierdere pentru regresia pe harti de densitate."""

from __future__ import annotations

from torch import Tensor, nn


class DensityMSELoss(nn.Module):
    """MSE pixel-cu-pixel intre densitatea prezisa si cea ground-truth (loss-ul din CSRNet).

    Args:
        reduction: 'sum' (ca in implementarea originala CSRNet), 'mean' sau 'batch_mean'
            (suma erorilor pe pixeli, mediata pe batch - scara independenta de batch size).
    """

    def __init__(self, reduction: str = "sum") -> None:
        super().__init__()
        if reduction not in {"sum", "mean", "batch_mean"}:
            raise ValueError("reduction trebuie sa fie 'sum', 'mean' sau 'batch_mean'.")
        self.reduction = reduction

    def forward(self, pred: Tensor, target: Tensor) -> Tensor:
        if pred.shape != target.shape:
            raise ValueError(f"Forme diferite: pred {tuple(pred.shape)} vs target {tuple(target.shape)}")
        sq = (pred - target) ** 2
        if self.reduction == "sum":
            return sq.sum()
        if self.reduction == "mean":
            return sq.mean()
        return sq.sum() / pred.shape[0]

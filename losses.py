"""Loss definitions used by HCCMF."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    def __init__(self, alpha: torch.Tensor | None = None, gamma: float = 2.0, reduction: str = "mean") -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(inputs, targets, reduction="none", weight=self.alpha)
        pt = torch.exp(-ce_loss)
        loss = ((1.0 - pt) ** self.gamma) * ce_loss
        if self.reduction == "sum":
            return loss.sum()
        if self.reduction == "none":
            return loss
        return loss.mean()


def build_criterion(task: str, device: torch.device, use_class_weight: bool = False) -> FocalLoss:
    alpha = None
    if use_class_weight:
        if task == "5cls":
            alpha = torch.tensor([2.5, 2.5, 1.0, 0.5, 3.0], dtype=torch.float32, device=device)
        elif task == "stage1":
            alpha = torch.tensor([1.0, 1.5, 4.0], dtype=torch.float32, device=device)
        elif task == "stage2":
            alpha = torch.tensor([2.0, 2.0, 1.0], dtype=torch.float32, device=device)
    return FocalLoss(alpha=alpha, gamma=2.0)

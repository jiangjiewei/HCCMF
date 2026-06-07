"""DenseNet121 backbone builder for HCCMF."""

from __future__ import annotations

import os

import torch
import torch.nn as nn
from torchvision import models


def build_backbone(
    num_classes: int = 5,
    teacher_ckpt: str | None = None,
    dropout: float = 0.5,
) -> nn.Module:
    try:
        model = models.densenet121(weights=None)
    except TypeError:
        model = models.densenet121(pretrained=False)

    if teacher_ckpt and os.path.isfile(teacher_ckpt):
        state = torch.load(teacher_ckpt, map_location="cpu")
        state_dict = state.get("state_dict", state)
        new_state = {}
        for key, value in state_dict.items():
            if key.startswith("module."):
                key = key[len("module.") :]
            if key.startswith("classifier."):
                continue
            new_state[key] = value
        model.load_state_dict(new_state, strict=False)
        print(f"[DenseNet121] Loaded transferred weights from: {teacher_ckpt}")
    elif teacher_ckpt:
        print(f"[DenseNet121] Warning: checkpoint not found, using random initialization: {teacher_ckpt}")

    in_features = model.classifier.in_features
    model.classifier = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_features, num_classes))
    return model

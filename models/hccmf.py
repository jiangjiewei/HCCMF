"""Main HCCMF model definition."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.backbone import build_backbone
from models.cma import CrossModalAttention


class HCCMF(nn.Module):
    """Hierarchical cascade cross-modal fusion backbone used in each task stage."""

    def __init__(
        self,
        num_classes: int = 5,
        feat_dim: int = 1024,
        embed_dim: int = 512,
        teacher_ckpt: str | None = None,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.branch_D = self._get_feature_extractor(num_classes, teacher_ckpt, dropout)
        self.branch_S = self._get_feature_extractor(num_classes, teacher_ckpt, dropout)
        self.branch_F = self._get_feature_extractor(num_classes, teacher_ckpt, dropout)

        self.proj_D = nn.Sequential(nn.Linear(feat_dim, embed_dim), nn.LayerNorm(embed_dim), nn.ReLU())
        self.proj_S = nn.Sequential(nn.Linear(feat_dim, embed_dim), nn.LayerNorm(embed_dim), nn.ReLU())
        self.proj_F = nn.Sequential(nn.Linear(feat_dim, embed_dim), nn.LayerNorm(embed_dim), nn.ReLU())

        self.attn_DF = CrossModalAttention(embed_dim, num_heads=8, attn_drop=0.2, proj_drop=dropout)
        self.attn_SF = CrossModalAttention(embed_dim, num_heads=8, attn_drop=0.2, proj_drop=dropout)
        self.self_attn = nn.MultiheadAttention(embed_dim, num_heads=8, dropout=dropout, batch_first=True)

        self.aux_head_D = nn.Linear(embed_dim, num_classes)
        self.aux_head_S = nn.Linear(embed_dim, num_classes)
        self.aux_head_F = nn.Linear(embed_dim, num_classes)
        self.classifier = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(embed_dim, num_classes))

    def _get_feature_extractor(self, num_classes: int, teacher_ckpt: str | None, dropout: float) -> nn.Module:
        full_model = build_backbone(num_classes=num_classes, teacher_ckpt=teacher_ckpt, dropout=dropout)
        return full_model.features

    def set_backbone_requires_grad(self, requires_grad: bool = True) -> None:
        for module in (self.branch_D, self.branch_S, self.branch_F):
            for param in module.parameters():
                param.requires_grad = requires_grad

    def forward_one_branch(self, x: torch.Tensor, backbone: nn.Module) -> torch.Tensor:
        feat_map = backbone(x)
        feat = F.adaptive_avg_pool2d(feat_map, (1, 1))
        return torch.flatten(feat, 1)

    def forward(self, x_d: torch.Tensor, x_s: torch.Tensor, x_f: torch.Tensor):
        feat_d_raw = self.forward_one_branch(x_d, self.branch_D)
        feat_s_raw = self.forward_one_branch(x_s, self.branch_S)
        feat_f_raw = self.forward_one_branch(x_f, self.branch_F)

        feat_d = self.proj_D(feat_d_raw).unsqueeze(1)
        feat_s = self.proj_S(feat_s_raw).unsqueeze(1)
        feat_f = self.proj_F(feat_f_raw).unsqueeze(1)

        feat_d_enhanced = feat_d + self.attn_DF(feat_d, feat_f)
        feat_s_enhanced = feat_s + self.attn_SF(feat_s, feat_f)

        concat_tokens = torch.cat([feat_d_enhanced, feat_s_enhanced, feat_f], dim=1)
        fused_tokens, _ = self.self_attn(concat_tokens, concat_tokens, concat_tokens)
        fused_feat = torch.mean(fused_tokens, dim=1)

        logits = self.classifier(fused_feat)
        aux_dict = {
            "aux_D": self.aux_head_D(feat_d.squeeze(1)),
            "aux_S": self.aux_head_S(feat_s.squeeze(1)),
            "aux_F": self.aux_head_F(feat_f.squeeze(1)),
        }
        feat_dict = {
            "D": feat_d.squeeze(1),
            "S": feat_s.squeeze(1),
            "F": feat_f.squeeze(1),
            "fused": fused_feat,
        }
        return logits, aux_dict, feat_dict

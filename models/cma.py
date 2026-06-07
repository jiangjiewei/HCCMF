"""Cross-modal attention block used by HCCMF."""

from __future__ import annotations

import torch
import torch.nn as nn


class CrossModalAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        qkv_bias: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x_q: torch.Tensor, x_kv: torch.Tensor) -> torch.Tensor:
        batch_size, num_tokens, channels = x_q.shape
        q = self.q(x_q).reshape(batch_size, num_tokens, self.num_heads, channels // self.num_heads).permute(0, 2, 1, 3)
        kv = self.kv(x_kv).reshape(batch_size, num_tokens, 2, self.num_heads, channels // self.num_heads).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = self.attn_drop(attn.softmax(dim=-1))
        output = (attn @ v).transpose(1, 2).reshape(batch_size, num_tokens, channels)
        output = self.proj(output)
        return self.proj_drop(output)

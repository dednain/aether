
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple

from .attention import MultiHeadSelfAttention


# ─────────────────────────────────────────────
# TERNARY LINEAR  (Innovation 4)
# Weights: {-1, 0, +1} = 1.58 bits
# 20x smaller, multiplications → additions
# ─────────────────────────────────────────────

class TernaryLinear(nn.Module):
    """
    Linear layer with ternary weights: {-1, 0, +1}.

    Training: full float32 weights with STE (straight-through estimator).
    Inference: pack to 2-bit integers → 16x compression.

    Based on: BitNet b1.58 (Ma et al., Microsoft 2024)
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.weight = nn.Parameter(
            torch.randn(out_features, in_features) * 0.02
        )
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None

        # Per-channel output scale (restores expressivity)
        self.scale = nn.Parameter(torch.ones(out_features))

    def _ternarize(self, w: torch.Tensor) -> torch.Tensor:
        """STE: forward = ternary, backward = full gradient."""
        threshold = w.abs().mean()
        w_t = torch.where(w.abs() < threshold, torch.zeros_like(w), w.sign())
        return w + (w_t - w).detach()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self._ternarize(self.weight)
        return F.linear(x, w, self.bias) * self.scale


# ─────────────────────────────────────────────
# TRANSFORMER BLOCK
# ─────────────────────────────────────────────

class TransformerBlock(nn.Module):
    """
    A standard Transformer block with Multi-Head Self-Attention and a Feed-Forward Network.
    """

    def __init__(self, dim: int, num_heads: int, ffn_mult: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MultiHeadSelfAttention(dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            TernaryLinear(dim, dim * ffn_mult),
            nn.GELU(),
            TernaryLinear(dim * ffn_mult, dim),
            nn.Dropout(dropout),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = x + self.dropout(self.attn(self.norm1(x), mask))
        x = x + self.dropout(self.ffn(self.norm2(x)))
        return x

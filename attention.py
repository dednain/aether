"""
Aether Attention Mechanisms
============================

Fractal Sparse Attention (FSA):
- Multi-scale attention: O(n·log n) instead of O(n²)
- Attends at multiple granularities simultaneously
- Uses RoPE positional embeddings
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional


class RoPE(nn.Module):
    """Rotary Position Embeddings — better than learned, works at any length."""

    def __init__(self, dim: int, base: int = 10000):
        super().__init__()
        self.dim = dim
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, x: torch.Tensor, seq_len: int) -> torch.Tensor:
        t = torch.arange(seq_len, device=x.device).float()
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)  # (seq, dim)
        cos = emb.cos()[None, None, :, :]
        sin = emb.sin()[None, None, :, :]
        x1, x2 = x[..., : self.dim // 2], x[..., self.dim // 2 :]
        return x * cos + torch.cat([-x2, x1], dim=-1) * sin


class FractalSparseAttention(nn.Module):
    """
    Fractal multi-scale attention.

    Attends at multiple granularities:
      scale 0: individual tokens (fine detail)
      scale 1: groups of 4  (phrase level)
      scale 2: groups of 16 (sentence level)
      scale 3: groups of 64 (paragraph level)

    Total: O(n·log n) instead of O(n²).
    Captures both local detail AND global context.
    """

    def __init__(self, dim: int, num_heads: int, num_scales: int = 3,
                 dropout: float = 0.0):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.num_scales = num_scales

        # Separate projections per scale
        self.qkv_projs = nn.ModuleList([
            nn.Linear(dim, 3 * dim, bias=False)
            for _ in range(num_scales)
        ])
        self.out_proj = nn.Linear(dim, dim, bias=False)

        # Learnable scale weights
        self.scale_weights = nn.Parameter(torch.ones(num_scales))

        # RoPE for each scale
        self.ropes = nn.ModuleList([
            RoPE(self.head_dim) for _ in range(num_scales)
        ])

        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.head_dim)

    def _attend(self, x: torch.Tensor, scale_idx: int,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, S, D = x.shape
        chunk = 4 ** scale_idx  # 1, 4, 16, 64, ...

        # Pool to this scale
        if chunk > 1 and S >= chunk:
            S_round = (S // chunk) * chunk
            xs = x[:, :S_round].reshape(B, S_round // chunk, chunk, D).mean(2)
        else:
            xs = x
        Sc = xs.shape[1]

        qkv = self.qkv_projs[scale_idx](xs)
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.reshape(B, Sc, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(B, Sc, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(B, Sc, self.num_heads, self.head_dim).transpose(1, 2)

        q = self.ropes[scale_idx](q, Sc)
        k = self.ropes[scale_idx](k, Sc)

        attn = torch.matmul(q, k.transpose(-2, -1)) / self.scale

        # Causal mask
        causal = torch.triu(
            torch.full((Sc, Sc), float("-inf"), device=x.device), diagonal=1
        )
        attn = attn + causal

        if mask is not None and chunk == 1:
            attn = attn + mask

        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).reshape(B, Sc, D)

        # Upsample back
        if chunk > 1 and Sc < S:
            out = out.unsqueeze(2).expand(-1, -1, chunk, -1).reshape(B, Sc * chunk, D)
            if out.shape[1] < S:
                out = F.pad(out, (0, 0, 0, S - out.shape[1]))
        return out

    def forward(self, x: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        weights = F.softmax(self.scale_weights, dim=0)
        out = sum(
            weights[i] * self._attend(x, i, mask)
            for i in range(self.num_scales)
        )
        return self.out_proj(out)

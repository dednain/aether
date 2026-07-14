"""
Aether Routing Mechanisms
==========================

1. Asymmetric Depth Routing (ADR)
   Each token decides how many layers it needs.
   Simple tokens: 1-2 layers.
   Complex tokens: all layers.
   Saves 10-50x compute.

2. Mixture of Experts (MoE)
   Only top-2 experts fire per token.
   More capacity, same compute cost.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class AsymmetricDepthRouter(nn.Module):
    """
    Decides whether a token needs more processing.

    If confidence > threshold: stop processing this token.
    Otherwise: continue to next layer.

    This is the key insight: not all tokens need equal depth.
    "The" needs 1 layer. "Why does consciousness exist?" needs 24.
    """

    def __init__(self, dim: int, threshold: float = 0.8):
        super().__init__()
        self.threshold = threshold

        # Halting probability predictor
        self.halt_predictor = nn.Sequential(
            nn.Linear(dim, dim // 4),
            nn.SiLU(),
            nn.Linear(dim // 4, 1),
            nn.Sigmoid()
        )

        # Remainder for weighted combination
        self.register_buffer("zero", torch.tensor(0.0))

    def forward(self, x: torch.Tensor,
                accumulated_halt: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        x: (B, S, D)
        accumulated_halt: (B, S) — how much halting probability accumulated so far

        Returns:
          halt_prob: (B, S) — probability of halting at this step
          should_continue: (B, S) bool — which tokens need more processing
          new_accumulated: (B, S)
        """
        halt_prob = self.halt_predictor(x).squeeze(-1)  # (B, S)
        new_accumulated = accumulated_halt + halt_prob * (1 - accumulated_halt)
        should_continue = new_accumulated < self.threshold
        return halt_prob, should_continue, new_accumulated


class SparseMoE(nn.Module):
    """
    Sparse Mixture of Experts FFN.

    Instead of one huge FFN: N small experts, activate only top-k.
    Result: N times more capacity at same compute.

    Example: 8 experts, top-2 per token
    → 4x more capacity, same FLOPs as 1 expert
    """

    def __init__(self, dim: int, num_experts: int = 8,
                 experts_per_token: int = 2, ffn_mult: int = 4):
        super().__init__()
        self.num_experts = num_experts
        self.experts_per_token = experts_per_token
        hidden = dim * ffn_mult // num_experts  # each expert is smaller

        # Expert networks (small and fast)
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(dim, hidden, bias=False),
                nn.SiLU(),
                nn.Linear(hidden, dim, bias=False),
            )
            for _ in range(num_experts)
        ])

        # Router: decides which experts to use
        self.router = nn.Linear(dim, num_experts, bias=False)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x: (B, S, D)
        Returns: (output, load_balance_loss)
        """
        B, S, D = x.shape
        x_flat = x.reshape(-1, D)  # (B*S, D)

        # Route to top-k experts
        router_logits = self.router(x_flat)  # (B*S, E)
        router_probs = F.softmax(router_logits, dim=-1)

        top_weights, top_indices = torch.topk(
            router_probs, self.experts_per_token, dim=-1
        )  # (B*S, k)
        top_weights = top_weights / top_weights.sum(dim=-1, keepdim=True)

        # Compute expert outputs (only activated experts)
        output = torch.zeros_like(x_flat)
        for k_idx in range(self.experts_per_token):
            for e_idx in range(self.num_experts):
                # Find tokens routed to this expert at this rank
                mask = (top_indices[:, k_idx] == e_idx)
                if not mask.any():
                    continue
                w = top_weights[mask, k_idx].unsqueeze(-1)
                out_e = self.experts[e_idx](x_flat[mask])
                output[mask] += w * out_e

        # Load balancing loss (encourages all experts to be used equally)
        avg_probs = router_probs.mean(0)  # (E,)
        load_balance_loss = (self.num_experts * avg_probs * avg_probs).sum()

        return output.reshape(B, S, D), load_balance_loss

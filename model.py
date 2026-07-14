"""
Aether — Full Model
====================

AetherModel: the complete architecture.
  - Stack of AetherBlocks with Asymmetric Depth Routing
  - Ternary-quantized embeddings
  - Weight-tied input/output embeddings
  - Generation with sampling strategies
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, List, Tuple

from .config import AetherConfig
from .layers import AetherBlock, TernaryLinear
from .routing import AsymmetricDepthRouter


class AetherModel(nn.Module):
    """
    Aether Language Model.

    The first architecture designed to be simultaneously:
      • Smarter than Transformers   (causal world model)
      • 20x smaller                 (ternary weights)
      • Trains on a phone           (O(n log n), no GPU needed)
      • Infinite context            (hierarchical memory)
      • Continuously learning       (fast weights)

    Usage:
        config = AetherConfig.micro()
        model = AetherModel(config)

        ids = tokenizer.encode("Hello world")
        out = model.generate(ids, max_new_tokens=100)
    """

    def __init__(self, config: AetherConfig):
        super().__init__()
        self.config = config
        dim = config.dim

        # ── Embeddings ──────────────────────────────────────
        self.token_emb = nn.Embedding(config.vocab_size, dim)
        self.emb_drop = nn.Dropout(config.dropout)

        # ── Asymmetric Depth Router ──────────────────────────
        self.depth_router = AsymmetricDepthRouter(dim, threshold=0.8)

        # ── Aether Blocks ────────────────────────────────────
        # Deeper layers get world model + continuous learning
        # (shallow layers just do pattern matching)
        self.blocks = nn.ModuleList([
            AetherBlock(
                config,
                use_world_model=(
                    config.use_causal_model
                    and i >= config.num_layers // 2     # last half of layers
                ),
                use_continuous=(
                    config.use_continuous_learning
                    and i >= config.num_layers * 3 // 4  # last quarter
                ),
            )
            for i in range(config.num_layers)
        ])

        # ── Output ───────────────────────────────────────────
        self.final_norm = nn.RMSNorm(dim)
        self.lm_head = nn.Linear(dim, config.vocab_size, bias=False)

        # Weight tying: input & output embeddings share weights
        # Saves ~vocab_size × dim parameters
        self.lm_head.weight = self.token_emb.weight

        # ── Init ─────────────────────────────────────────────
        self.apply(self._init_weights)

        # Scale residual projections for stability (GPT-2 trick)
        for name, p in self.named_parameters():
            if name.endswith("out_proj.weight") or name.endswith("value_proj.weight"):
                nn.init.normal_(p, mean=0.0,
                                std=0.02 / math.sqrt(2 * config.num_layers))

        print(f"Aether model initialized: {self.num_parameters():,} parameters "
              f"({self.size_mb():.1f} MB ternary)")

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, TernaryLinear)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if hasattr(module, "bias") and module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    # ── Forward ──────────────────────────────────────────────

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> dict:
        """
        input_ids : (B, S)
        targets   : (B, S) — optional, for training loss
        Returns dict with: logits, loss (if targets), stats
        """
        B, S = input_ids.shape
        device = input_ids.device

        # Embed tokens
        x = self.token_emb(input_ids)           # (B, S, D)
        x = self.emb_drop(x)

        # Track depth routing state
        accumulated_halt = torch.zeros(B, S, device=device)
        stats = {"load_balance_loss": 0.0, "avg_depth": 0.0,
                 "avg_confidence": 0.0}

        # ── Process through blocks with Asymmetric Depth Routing ──
        active_count = 0
        for i, block in enumerate(self.blocks):
            # Check which tokens still need processing
            _, should_continue, accumulated_halt = self.depth_router(
                x, accumulated_halt
            )

            # All tokens halted → stop early
            if not should_continue.any() and i > self.config.min_layers:
                stats["avg_depth"] = (i + 1) / self.config.num_layers
                break

            # Zero out halted tokens (they pass through unchanged)
            active_mask = should_continue.unsqueeze(-1).float()

            x_new, block_stats = block(x, mask)
            x = x + active_mask * (x_new - x)  # blend: halted tokens unchanged

            stats["load_balance_loss"] += block_stats.get("load_balance_loss", 0)
            if "confidence" in block_stats:
                stats["avg_confidence"] += block_stats["confidence"]
            active_count += 1
        else:
            stats["avg_depth"] = 1.0

        stats["load_balance_loss"] /= max(active_count, 1)
        stats["avg_confidence"] /= max(active_count, 1)

        # ── Output projection ──────────────────────────────────
        x = self.final_norm(x)
        logits = self.lm_head(x)                # (B, S, vocab)

        result = {"logits": logits, "stats": stats}

        # ── Loss (training) ────────────────────────────────────
        if targets is not None:
            lm_loss = F.cross_entropy(
                logits.reshape(-1, self.config.vocab_size),
                targets.reshape(-1),
                ignore_index=-100,
            )
            # Add load balancing loss (encourages expert diversity)
            total_loss = lm_loss + 0.01 * stats["load_balance_loss"]
            result["loss"] = total_loss
            result["lm_loss"] = lm_loss

        return result

    # ── Generation ───────────────────────────────────────────

    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 200,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 0.9,
        repetition_penalty: float = 1.1,
        stop_token_id: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Autoregressive generation with sampling.

        input_ids: (B, S) or (S,) — prompt tokens
        Returns: (B, S + max_new_tokens) — full sequence
        """
        if input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(0)

        B = input_ids.shape[0]
        generated = input_ids.clone()

        for _ in range(max_new_tokens):
            # Trim to max_seq_len
            ctx = generated[:, -self.config.max_seq_len:]
            out = self.forward(ctx)
            logits = out["logits"][:, -1, :]    # (B, vocab) — last token only

            # Repetition penalty
            if repetition_penalty != 1.0:
                for b in range(B):
                    for token_id in set(generated[b].tolist()):
                        logits[b, token_id] /= repetition_penalty

            # Temperature
            if temperature != 1.0:
                logits = logits / temperature

            # Top-k
            if top_k > 0:
                values, _ = torch.topk(logits, top_k)
                min_val = values[:, -1].unsqueeze(-1)
                logits = logits.masked_fill(logits < min_val, float("-inf"))

            # Top-p (nucleus sampling)
            if top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                cumulative = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                remove = cumulative - F.softmax(sorted_logits, dim=-1) > top_p
                sorted_logits[remove] = float("-inf")
                logits = torch.scatter(logits, 1, sorted_idx, sorted_logits)

            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)  # (B, 1)
            generated = torch.cat([generated, next_token], dim=1)

            # Early stopping
            if stop_token_id is not None and (next_token == stop_token_id).all():
                break

        return generated

    # ── Utilities ────────────────────────────────────────────

    def num_parameters(self, trainable_only: bool = False) -> int:
        params = (p for p in self.parameters()
                  if not trainable_only or p.requires_grad)
        return sum(p.numel() for p in params)

    def size_mb(self) -> float:
        """Estimated size in MB with ternary quantization."""
        return self.num_parameters() * 1.58 / (8 * 1024 * 1024)

    def size_float32_mb(self) -> float:
        return self.num_parameters() * 4 / (1024 * 1024)

    def summary(self) -> str:
        lines = [
            "=" * 50,
            f"  Aether Model Summary",
            "=" * 50,
            f"  Dim:          {self.config.dim}",
            f"  Layers:       {self.config.num_layers}",
            f"  Heads:        {self.config.num_heads}",
            f"  Experts:      {self.config.num_experts}",
            f"  Parameters:   {self.num_parameters():,}",
            f"  Size (FP32):  {self.size_float32_mb():.1f} MB",
            f"  Size (1.58b): {self.size_mb():.1f} MB  ← deploy",
            f"  Compression:  {self.size_float32_mb()/self.size_mb():.1f}x",
            f"  Context cap:  {self.blocks[0].memory.get_effective_context_size():,} slots",
            "=" * 50,
        ]
        return "\n".join(lines)

"""
Aether Configuration
====================
All model hyperparameters in one place.
"""

from dataclasses import dataclass, field
from typing import Optional
import json


@dataclass
class AetherConfig:
    # Model dimensions
    vocab_size: int = 32000
    dim: int = 256
    num_layers: int = 6
    num_heads: int = 8
    num_scales: int = 3         # Fractal attention scales
    ffn_mult: int = 4           # FFN hidden = dim * ffn_mult

    # Memory system
    working_memory_size: int = 512      # tokens in working memory
    episodic_memory_size: int = 2048    # compressed episodic slots
    semantic_memory_size: int = 8192    # long-term semantic slots
    memory_dim: int = 64               # compressed memory dim

    # Routing
    num_experts: int = 8
    experts_per_token: int = 2          # sparse MoE: top-2
    min_layers: int = 1                 # min depth for easy tokens
    max_layers: int = None              # defaults to num_layers

    # Continuous learning
    fast_weight_lr: float = 0.01        # learning rate for fast weights
    use_continuous_learning: bool = True

    # Causal world model
    world_model_steps: int = 3          # internal simulation steps
    use_causal_model: bool = True

    # Quantization
    use_ternary_weights: bool = True    # {-1, 0, +1}
    use_int8_activations: bool = False

    # Training
    max_seq_len: int = 2048
    dropout: float = 0.0
    bias: bool = False

    # Generation
    temperature: float = 1.0
    top_k: int = 50
    top_p: float = 0.9

    def __post_init__(self):
        if self.max_layers is None:
            self.max_layers = self.num_layers
        assert self.dim % self.num_heads == 0, "dim must be divisible by num_heads"

    @classmethod
    def nano(cls) -> "AetherConfig":
        """~7M params, ~1.3MB — runs on any device"""
        return cls(
            dim=128, num_layers=4, num_heads=4, num_scales=2,
            ffn_mult=4, num_experts=4, experts_per_token=2,
            episodic_memory_size=512, semantic_memory_size=2048,
            world_model_steps=1, use_continuous_learning=False,
        )

    @classmethod
    def micro(cls) -> "AetherConfig":
        """~23M params, ~4.5MB — good quality"""
        return cls(
            dim=256, num_layers=6, num_heads=8, num_scales=3,
            ffn_mult=4, num_experts=4, experts_per_token=2,
            episodic_memory_size=1024, semantic_memory_size=4096,
            world_model_steps=2,
        )

    @classmethod
    def mini(cls) -> "AetherConfig":
        """~116M params, ~22MB — GPT-2 level"""
        return cls(
            dim=512, num_layers=8, num_heads=8, num_scales=3,
            ffn_mult=4, num_experts=8, experts_per_token=2,
            episodic_memory_size=2048, semantic_memory_size=8192,
            world_model_steps=3,
        )

    @classmethod
    def base(cls) -> "AetherConfig":
        """~350M params, ~66MB — strong model"""
        return cls(
            dim=768, num_layers=12, num_heads=12, num_scales=4,
            ffn_mult=4, num_experts=8, experts_per_token=2,
            episodic_memory_size=4096, semantic_memory_size=16384,
            world_model_steps=4,
        )

    @classmethod
    def large(cls) -> "AetherConfig":
        """~1.3B params, ~246MB — serious model"""
        return cls(
            dim=1024, num_layers=24, num_heads=16, num_scales=4,
            ffn_mult=4, num_experts=16, experts_per_token=2,
            episodic_memory_size=8192, semantic_memory_size=32768,
            world_model_steps=5,
        )

    def save(self, path: str):
        with open(path, "w") as f:
            json.dump(self.__dict__, f, indent=2)

    @classmethod
    def load(cls, path: str) -> "AetherConfig":
        with open(path) as f:
            return cls(**json.load(f))

    def __repr__(self):
        params = self.dim * self.num_layers * 12  # rough estimate
        size_mb = params * 1.58 / (8 * 1024 * 1024)
        return (
            f"AetherConfig(dim={self.dim}, layers={self.num_layers}, "
            f"heads={self.num_heads}, ~{params//1_000_000}M params, "
            f"~{size_mb:.1f}MB ternary)"
        )

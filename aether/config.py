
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
    ffn_mult: int = 4           # FFN hidden = dim * ffn_mult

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
        assert self.dim % self.num_heads == 0, "dim must be divisible by num_heads"

    @classmethod
    def nano(cls) -> "AetherConfig":
        """~7M params, ~1.3MB — runs on any device"""
        return cls(
            dim=128, num_layers=4, num_heads=4,
            ffn_mult=4,
        )

    @classmethod
    def micro(cls) -> "AetherConfig":
        """~23M params, ~4.5MB — good quality"""
        return cls(
            dim=256, num_layers=6, num_heads=8,
            ffn_mult=4,
        )

    @classmethod
    def mini(cls) -> "AetherConfig":
        """~116M params, ~22MB — GPT-2 level"""
        return cls(
            dim=512, num_layers=8, num_heads=8,
            ffn_mult=4,
        )

    @classmethod
    def base(cls) -> "AetherConfig":
        """~350M params, ~66MB — strong model"""
        return cls(
            dim=768, num_layers=12, num_heads=12,
            ffn_mult=4,
        )

    @classmethod
    def large(cls) -> "AetherConfig":
        """~1.3B params, ~246MB — serious model"""
        return cls(
            dim=1024, num_layers=24, num_heads=16,
            ffn_mult=4,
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

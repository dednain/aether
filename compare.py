"""
Aether Benchmark vs Transformer
=================================
Compares Aether and a standard Transformer of the same size.
Measures: speed, memory, parameter count.

Usage:
    python benchmarks/compare.py
"""

import sys, time, math
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import torch.nn as nn

from aether import AetherModel, AetherConfig


# ── Baseline: standard GPT-style Transformer ────────────────

class TransformerBaseline(nn.Module):
    """Minimal GPT-style transformer for comparison."""

    def __init__(self, vocab_size=256, dim=256, layers=6, heads=8, seq_len=512):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, dim)
        self.pos = nn.Embedding(seq_len, dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=dim*4,
            batch_first=True, norm_first=True
        )
        self.blocks = nn.TransformerEncoder(encoder_layer, num_layers=layers)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab_size, bias=False)
        self.head.weight = self.emb.weight

    def forward(self, x):
        B, S = x.shape
        pos = torch.arange(S, device=x.device).unsqueeze(0)
        h = self.emb(x) + self.pos(pos)
        mask = nn.Transformer.generate_square_subsequent_mask(S, device=x.device)
        h = self.blocks(h, mask=mask, is_causal=True)
        return self.norm(h)

    def num_parameters(self):
        return sum(p.numel() for p in self.parameters())

    def size_mb(self):
        return self.num_parameters() * 4 / (1024 * 1024)


# ── Benchmark utilities ──────────────────────────────────────

def measure_speed(model, x, n_runs=20, label=""):
    """Tokens per second."""
    model.eval()
    B, S = x.shape

    # Warmup
    with torch.no_grad():
        for _ in range(3):
            if hasattr(model, "config"):
                model(x)
            else:
                model(x)

    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(n_runs):
            if hasattr(model, "config"):
                model(x)
            else:
                model(x)
    elapsed = time.perf_counter() - t0

    tok_per_sec = (n_runs * B * S) / elapsed
    ms_per_batch = elapsed / n_runs * 1000
    return tok_per_sec, ms_per_batch


def measure_memory(model, x):
    """Peak RAM usage in MB (CPU)."""
    import tracemalloc
    tracemalloc.start()
    model.eval()
    with torch.no_grad():
        if hasattr(model, "config"):
            model(x)
        else:
            model(x)
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak / (1024 * 1024)


# ── Main comparison ──────────────────────────────────────────

def main():
    print("\n" + "=" * 65)
    print("  ⚡ Aether vs Transformer — Benchmark")
    print("=" * 65)

    device = torch.device("cpu")
    vocab_size = 256
    seq_len = 256
    batch_size = 2

    x = torch.randint(0, vocab_size, (batch_size, seq_len))

    configs = [
        ("Nano  ", AetherConfig.nano(),  {"dim": 128, "layers": 4, "heads": 4}),
        ("Micro ", AetherConfig.micro(), {"dim": 256, "layers": 6, "heads": 8}),
    ]

    print(f"\n{'Model':<22} {'Params':>10} {'Size (MB)':>10} "
          f"{'Speed (tok/s)':>14} {'Latency (ms)':>13}")
    print("-" * 75)

    for name, aether_cfg, tf_cfg in configs:
        # Build models
        aether_cfg.vocab_size = vocab_size
        aether_cfg.max_seq_len = seq_len
        aether = AetherModel(aether_cfg)

        transformer = TransformerBaseline(
            vocab_size=vocab_size,
            dim=tf_cfg["dim"],
            layers=tf_cfg["layers"],
            heads=tf_cfg["heads"],
            seq_len=seq_len,
        )

        # Aether stats
        a_params = aether.num_parameters()
        a_size_t = aether.size_mb()       # ternary
        a_size_f = aether.size_float32_mb()
        a_tok, a_ms = measure_speed(aether, x)

        # Transformer stats
        t_params = transformer.num_parameters()
        t_size = transformer.size_mb()
        t_tok, t_ms = measure_speed(transformer, x)

        print(f"  Aether-{name}      | {a_params:>9,} | {a_size_t:>6.1f} MB (ternary) "
              f"| {a_tok:>11,.0f} | {a_ms:>9.1f} ms")
        print(f"  GPT-{name}         | {t_params:>9,} | {t_size:>6.1f} MB (float32) "
              f"| {t_tok:>11,.0f} | {t_ms:>9.1f} ms")

        speedup = a_tok / t_tok
        size_ratio = t_size / a_size_t
        print(f"  {'Aether advantage':<20}   {size_ratio:>5.1f}x smaller          "
              f"  {speedup:>5.1f}x {'faster' if speedup > 1 else 'slower'}")
        print()

    print("=" * 65)
    print("\n  Notes:")
    print("  • Aether size uses 1.58-bit ternary quantization")
    print("  • Transformer uses float32 (standard)")
    print("  • Both untrained — quality comparison needs training")
    print("  • Aether's advantage grows with sequence length (O(n log n) vs O(n²))")
    print()


if __name__ == "__main__":
    main()

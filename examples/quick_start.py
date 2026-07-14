"""
Aether Quick Start
==================
Run this to see Aether working in 30 seconds.
No GPU needed. Works on any computer or phone.

Usage:
    python examples/quick_start.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from aether import AetherModel, AetherConfig


def demo():
    print("\n" + "=" * 55)
    print("  ⚡ Aether — Quick Start Demo")
    print("=" * 55)

    # ── 1. Create models of different sizes ─────────────────
    print("\n📦 Model Sizes:")
    print("-" * 55)

    for name, cfg_fn in [
        ("Nano  ", AetherConfig.nano),
        ("Micro ", AetherConfig.micro),
    ]:
        cfg = cfg_fn()
        cfg.vocab_size = 256
        model = AetherModel(cfg)
        n = model.num_parameters()
        mb = model.size_mb()
        mb32 = model.size_float32_mb()
        print(f"  Aether-{name} | {n:>12,} params | "
              f"{mb32:>7.1f} MB → {mb:.1f} MB (ternary) | "
              f"{mb32/mb:.0f}x compression")

    # ── 2. Forward pass ──────────────────────────────────────
    print("\n⚙️  Forward Pass (Aether-Nano):")
    print("-" * 55)
    cfg = AetherConfig.nano()
    cfg.vocab_size = 256
    model = AetherModel(cfg)

    # Fake token ids (byte values of "Hello Aether!")
    text = "Hello Aether!"
    ids = torch.tensor([[ord(c) % 256 for c in text]])
    print(f"  Input: {repr(text)} → {ids.shape}")

    with torch.no_grad():
        out = model(ids)

    logits = out["logits"]
    stats = out["stats"]
    print(f"  Output logits: {logits.shape}")
    print(f"  Avg depth used: {stats['avg_depth']:.1%} of layers")
    print(f"  Load balance loss: {stats['load_balance_loss']:.4f}")

    # ── 3. Memory capacity ───────────────────────────────────
    print("\n🧠 Memory Capacity:")
    print("-" * 55)
    mem_slots = model.blocks[0].memory.get_effective_context_size()
    print(f"  Effective context slots: {mem_slots:,}")
    print(f"  (standard Transformer 512 seq → 512 slots)")
    print(f"  (Aether-Nano → {mem_slots:,} slots = {mem_slots//512:.0f}x more)")

    # ── 4. Training loss ─────────────────────────────────────
    print("\n📈 Training Step:")
    print("-" * 55)
    x = torch.randint(0, 256, (2, 64))   # batch=2, seq=64
    y = torch.randint(0, 256, (2, 64))

    model.train()
    out = model(x, targets=y)
    print(f"  Loss: {out['loss'].item():.4f}")
    print(f"  LM Loss: {out['lm_loss'].item():.4f}")
    out["loss"].backward()
    print(f"  Backward pass: ✅")

    # ── 5. Generation (untrained model) ─────────────────────
    print("\n✍️  Generation (untrained = random, just testing pipeline):")
    print("-" * 55)
    model.eval()
    prompt = torch.tensor([[72, 101, 108, 108, 111]])  # "Hello"
    generated = model.generate(prompt, max_new_tokens=20, temperature=1.0)
    gen_text = "".join(chr(t) if 32 <= t < 127 else "?" for t in generated[0].tolist())
    print(f"  Prompt: 'Hello'")
    print(f"  Generated ({generated.shape[1]} tokens): {repr(gen_text)}")
    print("  (Train the model first for meaningful output)")

    print("\n" + "=" * 55)
    print("  ✅ Everything works!")
    print("=" * 55)
    print("\nNext step — train on real data:")
    print("  python train/train.py --config nano --data your_text.txt")
    print()


if __name__ == "__main__":
    demo()

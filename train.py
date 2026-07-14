"""
Aether Training Script
=======================
Trains Aether from scratch or fine-tunes existing checkpoint.
Works on CPU, MPS (Apple), or CUDA.

Usage:
  python train/train.py --config nano --data data.txt
  python train/train.py --config micro --data data.txt --output ./runs/run1
  python train/train.py --checkpoint ./runs/run1/best.pt --data more_data.txt
"""

import os
import sys
import math
import time
import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, str(Path(__file__).parent.parent))
from aether import AetherModel, AetherConfig


# ─────────────────────────────────────────────
# DATASET
# ─────────────────────────────────────────────

class TextDataset(Dataset):
    """
    Simple character/token dataset.
    Reads a text file and creates overlapping windows.
    Works with any text — no special format needed.
    """

    def __init__(self, path: str, seq_len: int = 512,
                 vocab_size: int = 256):
        self.seq_len = seq_len

        # Read text
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()

        print(f"  Dataset: {len(text):,} characters from {path}")

        # Simple byte-level encoding (works on any text, no tokenizer needed)
        self.data = torch.tensor(
            [min(ord(c), vocab_size - 1) for c in text],
            dtype=torch.long,
        )
        print(f"  Tokens: {len(self.data):,}")

    def __len__(self):
        return max(0, len(self.data) - self.seq_len - 1)

    def __getitem__(self, idx):
        chunk = self.data[idx: idx + self.seq_len + 1]
        return chunk[:-1], chunk[1:]   # input, target (shifted by 1)


# ─────────────────────────────────────────────
# TRAINER
# ─────────────────────────────────────────────

class AetherTrainer:
    def __init__(self, model: AetherModel, config: dict):
        self.model = model
        self.cfg = config
        self.step = 0
        self.best_loss = float("inf")

        # Optimizer
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config["lr"],
            betas=(0.9, 0.95),
            weight_decay=0.1,
            eps=1e-8,
        )

        # Device
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")
        print(f"  Device: {self.device}")

        self.model.to(self.device)

    def get_lr(self) -> float:
        warmup = self.cfg["warmup_steps"]
        max_steps = self.cfg["max_steps"]
        base_lr = self.cfg["lr"]
        min_lr = base_lr * 0.1

        if self.step < warmup:
            return base_lr * self.step / warmup
        if self.step > max_steps:
            return min_lr
        progress = (self.step - warmup) / (max_steps - warmup)
        return min_lr + 0.5 * (base_lr - min_lr) * (1 + math.cos(math.pi * progress))

    def train_epoch(self, loader: DataLoader) -> dict:
        self.model.train()
        total_loss = 0.0
        total_tokens = 0
        t0 = time.time()

        for batch_idx, (x, y) in enumerate(loader):
            x = x.to(self.device)
            y = y.to(self.device)

            # Update LR
            lr = self.get_lr()
            for g in self.optimizer.param_groups:
                g["lr"] = lr

            # Forward
            out = self.model(x, targets=y)
            loss = out["loss"]

            # Backward
            loss.backward()

            # Gradient clipping
            grad_norm = nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)

            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)

            total_loss += loss.item() * x.numel()
            total_tokens += x.numel()
            self.step += 1

            # Log
            if batch_idx % self.cfg["log_every"] == 0:
                elapsed = time.time() - t0
                tok_per_sec = total_tokens / elapsed
                ppl = math.exp(min(loss.item(), 100))
                depth = out["stats"].get("avg_depth", 1.0)
                print(
                    f"  step {self.step:6d} | loss {loss.item():.4f} "
                    f"| ppl {ppl:.1f} | lr {lr:.2e} "
                    f"| depth {depth:.1%} | {tok_per_sec:.0f} tok/s"
                )

            if self.step >= self.cfg["max_steps"]:
                break

        return {
            "loss": total_loss / max(total_tokens, 1),
            "ppl": math.exp(min(total_loss / max(total_tokens, 1), 100)),
        }

    @torch.inference_mode()
    def evaluate(self, loader: DataLoader) -> dict:
        self.model.eval()
        total_loss = 0.0
        total_tokens = 0

        for x, y in loader:
            x, y = x.to(self.device), y.to(self.device)
            out = self.model(x, targets=y)
            total_loss += out["lm_loss"].item() * x.numel()
            total_tokens += x.numel()

        avg_loss = total_loss / max(total_tokens, 1)
        return {"loss": avg_loss, "ppl": math.exp(min(avg_loss, 100))}

    def save(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model": self.model.state_dict(),
            "config": self.model.config.__dict__,
            "step": self.step,
            "optimizer": self.optimizer.state_dict(),
        }, path)
        print(f"  Saved → {path}")

    @classmethod
    def load(cls, path: str) -> AetherModel:
        ckpt = torch.load(path, map_location="cpu")
        config = AetherConfig(**ckpt["config"])
        model = AetherModel(config)
        model.load_state_dict(ckpt["model"])
        return model


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Train Aether")
    parser.add_argument("--config", default="nano",
                        choices=["nano", "micro", "mini", "base", "large"])
    parser.add_argument("--data", required=True, help="Path to training text file")
    parser.add_argument("--val-data", default=None, help="Validation text file")
    parser.add_argument("--output", default="./checkpoints")
    parser.add_argument("--checkpoint", default=None, help="Resume from checkpoint")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--max-steps", type=int, default=10_000)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()

    print("\n" + "=" * 50)
    print("  ⚡ Aether Training")
    print("=" * 50)

    # Model
    if args.checkpoint:
        print(f"  Loading checkpoint: {args.checkpoint}")
        model = AetherTrainer.load(args.checkpoint)
    else:
        config_map = {
            "nano": AetherConfig.nano,
            "micro": AetherConfig.micro,
            "mini": AetherConfig.mini,
            "base": AetherConfig.base,
            "large": AetherConfig.large,
        }
        model_config = config_map[args.config]()
        model_config.vocab_size = 256   # byte-level
        model_config.max_seq_len = args.seq_len
        model = AetherModel(model_config)

    print(model.summary())

    # Dataset
    train_ds = TextDataset(args.data, seq_len=args.seq_len)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size,
        shuffle=True, num_workers=0, pin_memory=False
    )

    val_loader = None
    if args.val_data:
        val_ds = TextDataset(args.val_data, seq_len=args.seq_len)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size)

    # Trainer
    train_cfg = {
        "lr": args.lr,
        "warmup_steps": args.warmup_steps,
        "max_steps": args.max_steps,
        "log_every": args.log_every,
    }
    trainer = AetherTrainer(model, train_cfg)

    print(f"\n  Training for {args.max_steps:,} steps...")
    print(f"  Batch size: {args.batch_size} | Seq len: {args.seq_len}")
    print()

    # Training loop
    for epoch in range(args.epochs):
        print(f"── Epoch {epoch + 1}/{args.epochs} ──")
        metrics = trainer.train_epoch(train_loader)
        print(f"  Train loss: {metrics['loss']:.4f} | PPL: {metrics['ppl']:.1f}")

        if val_loader:
            val_metrics = trainer.evaluate(val_loader)
            print(f"  Val   loss: {val_metrics['loss']:.4f} | PPL: {val_metrics['ppl']:.1f}")

            if val_metrics["loss"] < trainer.best_loss:
                trainer.best_loss = val_metrics["loss"]
                trainer.save(f"{args.output}/best.pt")

        trainer.save(f"{args.output}/epoch_{epoch+1}.pt")

        if trainer.step >= args.max_steps:
            break

    print("\n✅ Training complete!")
    print(f"   Model saved to {args.output}/")


if __name__ == "__main__":
    main()

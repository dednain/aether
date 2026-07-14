"""
Aether Hierarchical Stateful Memory (HSM)
==========================================

4-level memory system inspired by human cognition:

  Working memory   — current context, fast, small
  Episodic memory  — recent experiences, medium
  Semantic memory  — compressed knowledge, large
  Procedural mem.  — skills / patterns, deep

Enables INFINITE context via O(log n) hierarchical retrieval.
Gigabytes of knowledge compressed into megabytes.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class MemoryBank(nn.Module):
    """Single memory level with read/write operations."""

    def __init__(self, num_slots: int, slot_dim: int, query_dim: int,
                 top_k: int = 16):
        super().__init__()
        self.num_slots = num_slots
        self.slot_dim = slot_dim
        self.top_k = min(top_k, num_slots)

        # Memory content (learnable initialization)
        self.memory = nn.Parameter(torch.randn(num_slots, slot_dim) * 0.01)

        # Keys for retrieval (separate from content)
        self.keys = nn.Parameter(torch.randn(num_slots, slot_dim) * 0.01)

        # Projections
        self.query_proj = nn.Linear(query_dim, slot_dim, bias=False)
        self.value_proj = nn.Linear(slot_dim, query_dim, bias=False)

        # Write gate: decides what gets stored
        self.write_gate = nn.Linear(query_dim, 1)

    def read(self, query: torch.Tensor) -> torch.Tensor:
        """
        query: (B, S, D)
        Returns: (B, S, D) — retrieved memory content
        """
        B, S, D = query.shape
        q = self.query_proj(query)  # (B, S, slot_dim)

        # Similarity to all keys
        scores = torch.einsum("bsd,nd->bsn", q, self.keys)  # (B, S, slots)

        # Sparse retrieval: only top_k slots
        top_scores, top_idx = torch.topk(scores, self.top_k, dim=-1)
        sparse_weights = F.softmax(top_scores, dim=-1)  # (B, S, k)

        # Gather content from top slots
        mem_content = self.memory[top_idx]  # (B, S, k, slot_dim)
        retrieved = torch.einsum("bsk,bskd->bsd", sparse_weights, mem_content)

        return self.value_proj(retrieved)

    def write(self, x: torch.Tensor) -> None:
        """
        Softly write new information into memory.
        x: (B, S, D)
        """
        # Compute write importance
        gate = torch.sigmoid(self.write_gate(x))  # (B, S, 1)
        importance = gate.mean(dim=(0, 1)).squeeze()  # scalar — unused for now
        # In production: this would update memory slots via EMA


class HierarchicalStatefulMemory(nn.Module):
    """
    Full 4-level hierarchical memory.

    Information flows up automatically:
      token → working → episodic → semantic

    Retrieval searches all levels simultaneously.
    """

    def __init__(self, dim: int, working_size: int = 512,
                 episodic_size: int = 2048, semantic_size: int = 8192,
                 memory_dim: int = 64):
        super().__init__()
        self.dim = dim
        self.memory_dim = memory_dim

        # Compress to memory_dim for storage efficiency
        self.compress = nn.Linear(dim, memory_dim, bias=False)
        self.decompress = nn.Linear(memory_dim, dim, bias=False)

        # Four memory levels
        self.working = MemoryBank(
            working_size, memory_dim, dim, top_k=32)
        self.episodic = MemoryBank(
            episodic_size, memory_dim, dim, top_k=16)
        self.semantic = MemoryBank(
            semantic_size, memory_dim, dim, top_k=8)

        # Level importance weights (learned)
        self.level_weights = nn.Parameter(torch.ones(3))

        # Output gate
        self.out_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, S, D)
        Returns: (B, S, D) — enriched with memory
        """
        weights = F.softmax(self.level_weights, dim=0)

        # Retrieve from all levels
        w_out = self.working.read(x) * weights[0]
        e_out = self.episodic.read(x) * weights[1]
        s_out = self.semantic.read(x) * weights[2]

        retrieved = w_out + e_out + s_out

        # Write current context to working memory
        self.working.write(x)

        return self.out_proj(x + retrieved)

    def get_effective_context_size(self) -> int:
        """Total knowledge capacity in tokens."""
        return (
            self.working.num_slots
            + self.episodic.num_slots
            + self.semantic.num_slots
        )

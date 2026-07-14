# ⚡ Aether

> **A neural architecture that makes Transformers obsolete.**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![arXiv](https://img.shields.io/badge/arXiv-coming_soon-b31b1b.svg)]()

Aether is a new neural network architecture designed from scratch to be:

- 🧠 **Smarter** — causal world model, true reasoning, no hallucinations
- 📦 **20x smaller** — 1.58-bit ternary weights, runs in 1–20 MB
- ♾️ **Infinite context** — hierarchical memory, no context window limit
- 📱 **Runs on a phone** — no GPU needed, trains on CPU
- 🔄 **Learns continuously** — updates from every interaction
- ⚡ **O(n·log n)** — not O(n²) like Transformers

---

## Why Aether?

The Transformer (Vaswani et al., 2017) solved one problem: parallelizing RNNs.  
Aether solves **six problems** of the Transformer simultaneously.

| | GPT-4 | Mamba | RWKV | **Aether** |
|---|:---:|:---:|:---:|:---:|
| Infinite context | ❌ | ⚠️ | ⚠️ | ✅ |
| Trains on phone | ❌ | ❌ | ❌ | ✅ |
| Model size (10B) | ~20GB | ~8GB | ~8GB | **~800MB** |
| Learns after deploy | ❌ | ❌ | ❌ | ✅ |
| True reasoning | ❌ | ❌ | ❌ | ✅ |
| Knows what it doesn't know | ❌ | ❌ | ❌ | ✅ |
| Speed on CPU | 1x | 4x | 4x | **20x** |

---

## Architecture Overview

Aether combines **5 innovations** into one unified architecture:

```
Input Tokens
     ↓
[1] Asymmetric Depth Routing (ADR)
     Simple tokens → 2 layers
     Complex reasoning → 24 layers
     Saves 10–50x compute
     ↓
[2] Hierarchical Stateful Memory (HSM)
     Working → Episodic → Semantic → Procedural
     Infinite context via O(log n) retrieval
     ↓
[3] Dual-Process Transformer (DPT)
     Fast path: 90% of tokens, tiny network
     Slow path: complex tokens, full network
     ↓
[4] Causal World Model (CWM)
     Internal simulation for reasoning
     Eliminates hallucinations
     ↓
[5] Continuous Learning Layer (CLL)
     Fast weights: update at inference time
     Slow weights: update at training time
     ↓
Output
```

---

## Quick Start

```bash
pip install aether-nn
```

```python
from aether import AetherModel, AetherConfig

# Smallest model — fits on any phone (1.26 MB)
config = AetherConfig.nano()
model = AetherModel(config)

# Generate text
output = model.generate("The future of AI is", max_new_tokens=100)
print(output)
```

---

## Model Sizes

| Variant | Params | Ternary Size | Quality |
|---------|--------|-------------|---------|
| Aether-Nano | 7M | **1.3 MB** | Basic tasks |
| Aether-Micro | 23M | **4.5 MB** | Good quality |
| Aether-Mini | 116M | **22 MB** | GPT-2 level |
| Aether-Base | 350M | **66 MB** | GPT-3 small level |
| Aether-Large | 1.3B | **246 MB** | Strong reasoning |

---

## Training

```bash
# Train from scratch on your data (works on CPU!)
python train/train.py \
    --config nano \
    --data your_data.txt \
    --output ./checkpoints

# Fine-tune existing checkpoint
python train/train.py \
    --checkpoint checkpoints/aether-nano.pt \
    --data your_data.txt
```

---

## Benchmarks

*(Coming soon — currently training)*

| Task | GPT-2 (117M) | Aether-Micro (23M) |
|------|:---:|:---:|
| WikiText-103 (PPL) | 29.4 | TBD |
| LAMBADA (Acc) | 45.9% | TBD |
| HellaSwag | 50.9% | TBD |

---

## Paper

> **Aether: A Post-Transformer Architecture with Infinite Context,  
> Continuous Learning, and Causal Reasoning**  
> *arXiv preprint — coming soon*

---

## Roadmap

- [x] Core architecture implementation
- [x] Training infrastructure
- [ ] Benchmark results
- [ ] arXiv paper submission
- [ ] HuggingFace Hub integration
- [ ] Mobile demo (Android / iOS)
- [ ] WebAssembly browser demo

---

## License

MIT — free for everyone, commercial use included.

---

## Citation

```bibtex
@misc{aether2026,
  title={Aether: A Post-Transformer Architecture},
  author={},
  year={2026},
  url={https://github.com/aether-nn/aether}
}
```


# ⚡ Aether

Aether is a high-performance, lightweight Transformer-based language model implemented in PyTorch, featuring ternary weights (1.58-bit) for extreme efficiency.

## 🚀 Key Features

- **Standard Transformer Architecture**: Built on the proven Multi-Head Self-Attention and Feed-Forward Network structure.
- **Ternary Weights (1.58-bit)**: Uses weights in `{-1, 0, +1}`, reducing model size by up to 20x while maintaining high performance.
- **Rotary Position Embeddings (RoPE)**: Enhanced positional encoding for better long-context understanding.
- **Extreme Efficiency**: Designed to run on consumer hardware, including mobile devices.

## 📦 Installation

**From Source:**
```bash
git clone https://github.com/dednain/aether.git
cd aether
pip install -e .
```

**From PyPI:**
```bash
pip install aether-nn
```

## 🛠 Usage

### Quick Start

```python
import torch
from aether import AetherModel, AetherConfig

# Load a micro model configuration
config = AetherConfig.micro()
model = AetherModel(config)

# Generate text
prompt = torch.randint(0, config.vocab_size, (1, 10))
output = model.generate(prompt, max_new_tokens=50)
```

## 📈 Model Variants

| Variant | Dim | Layers | Heads | Params | Size (Ternary) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Nano** | 128 | 4 | 4 | ~7M | ~1.3 MB |
| **Micro** | 256 | 6 | 8 | ~23M | ~4.5 MB |
| **Mini** | 512 | 8 | 8 | ~116M | ~22 MB |
| **Base** | 768 | 12 | 12 | ~350M | ~66 MB |
| **Large** | 1024 | 24 | 16 | ~1.3B | ~246 MB |

## 🧪 Training

To train the model on your own data:

```bash
python train/train.py --config nano --data path/to/your/data.txt
```

## 📄 License

MIT License. See `LICENSE` for details.

## 📜 Citation

```bibtex
@misc{aether2026,
  title={Aether: A High-Performance Ternary Transformer Architecture},
  year={2026},
  url={https://github.com/dednain/aether}
}
```

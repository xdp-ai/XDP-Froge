# XDP-Forge

> *Forge open-source LLMs at Rust speed.*

[![CI](https://github.com/xdp-ai/XDP-Froge/actions/workflows/ci.yml/badge.svg)](https://github.com/xdp-ai/XDP-Froge/actions/workflows/ci.yml) · [Releases](https://github.com/xdp-ai/XDP-Froge/releases)

**XDP-Forge** (known as `MyModel` in code) is a library for training and fine-tuning open-source LLMs, built in Rust for speed and memory efficiency, with a simple Python interface.

> ⚠️ **Warning:** Training requires an **NVIDIA GPU** with **CUDA Toolkit** (`nvcc`). CPU mode is for smoke tests only.

🌐 Website: https://xdp-froge.netlify.app/

---

## Contents

- [What makes it special?](#what-makes-it-special)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [CLI Commands](#cli-commands)
- [Hardware-Aware Auto-Config](#hardware-aware-auto-config)
- [Checkpoints & Resume](#checkpoints--resume)
- [Merge & Grow](#merge--grow)
- [Python API](#python-api)
- [Project Layout](#project-layout)
- [Tests](#tests)
- [License](#license)

---

## What makes it special?

- **Pure-Rust training** with no Python loop overhead — faster.
- **Low memory** via Chunked Cross-Entropy and mixed precision (F16/BF16 for QKV, F32 for softmax/LoRA/RoPE).
- **Auto-resume** after any stop, saving full trainer and optimizer state.
- **Auto-reports** in `jsonl` and `summary.md` formats.
- **Auto-config** of `seq_len`, `lora_r`, `grad_accum` from your GPU's free VRAM.
- **LoRA/rsLoRA** support for lightweight fine-tuning.
- **Merge & grow** the model by adding identity-safe layers without forgetting.
- **Fast text generation** with KV-cache (greedy and top-p).
- **Optional GRPO** reinforcement learning for better answers.
- **Auto data cleaning:** deduplication and short-text filtering.
- **Compatible with any Llama-style model** via `config.json` auto-detection.

### Current limitations

- Single-device training only (multi-GPU detection exists, DDP sync planned).
- GRPO is a simplified baseline with a built-in text reward (10 updates, up to 8 prompts per update).
- Building requires Rust; on Windows also needs Visual Studio C++ Build Tools.

### Planned features (not yet enabled)

Flash Attention (Ampere+) · fp8 · SWA · QLoRA · KV-cache quantization · Curriculum Learning

> These options are accepted by the API but **ignored** in the Rust core until implemented.

---

## Installation

### Requirements

- Python 3.9+
- Rust: https://rustup.rs
- NVIDIA GPU with CUDA Toolkit (for training)
- Windows only: Visual Studio C++ Build Tools

### Steps

```bash
pip install -r requirements.txt
```

**Auto-build (recommended):** On first `import mymodel` or `python main.py`, the Rust backend builds automatically (< 50 MB wheel), linked to your system CUDA libraries.

**Manual build (CUDA):**

```bash
export CUDA_COMPUTE_CAP=75   # 75=T4 | 80=A100 | 86=RTX 30xx | 89=L4/RTX 40xx
export PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1
cd rust/crates/py_backend
python -m maturin build --release --features cuda --auditwheel skip --out ../../../target/wheels
cp ../../../target/release/libmymodel_rs.so ../../../python/mymodel/_backend.so
```

---

## Quick Start

### Step 1: Interactive setup (recommended)

Detects hardware, picks optimal values, saves `configs/run_config.json`:

```bash
python main.py setup
```

### Step 2: Train

```bash
python main.py train
```

### Manual overrides

```bash
python main.py train \
  --model dphn/Dolphin3.0-Llama3.2-1B \
  --datasets aimar00/OpenFrontier-10K \
  --steps 3000 --merge --grow-layers 2 \
  --gradient-checkpointing --flash-attention
```

### Supported data formats (auto-detected)

| Format | Example |
|--------|---------|
| `messages` | `{"messages": [{"role":"user","content":"Hi"},{"role":"assistant","content":"Hello"}]}` |
| `conversations` | `{"conversations": [{"from":"human","value":"Hi"},{"from":"gpt","value":"Hello"}]}` |
| `instruction`+`output` | `{"instruction":"Hi","input":"","output":"Hello"}` |
| `prompt`+`solution` | `{"prompt":"Write a function","solution":"def f(): pass"}` |
| `question`+`answer` | `{"question":"Hi","answer":"Hello"}` |
| Single `text` | `{"text": "Hello world"}` |

Auto-detection priority: `messages` > `conversations` > `instruction`+`output` > `prompt`+`solution` > `question`+`answer` > `text`.

Empty or unusable rows are filtered automatically.

### Validation data

`--val-data` accepts an optional `u32_le` token shard. Without it:

| Unique sequences | Behavior |
|------------------|----------|
| ≥ 40 | 5% used for validation |
| 10–39 | `max(2, n/10)` sequences reserved |
| < 10 | Validation disabled with warning; early stopping disabled |

### GRPO data

- If `data/grpo.jsonl` exists, GRPO runs automatically after supervised training, or use `--grpo-data`.
- Each line needs `prompt` and `expected` string fields.
- Alternative: aligned `data/prompts.jsonl` and `data/rewards.jsonl` files.
- If no reward data found, GRPO is skipped with a log message.

---

## CLI Commands

| Command | Purpose |
|---------|---------|
| `python main.py setup` | Interactive hardware-aware setup |
| `python main.py train` | Auto training with resume and NaN guard |
| `python main.py merge` | Merge LoRA adapter, optionally grow layers |
| `python main.py doctor` | Check GPUs, CUDA, backend status |
| `python main.py report` | Print XDP-REPORT summary |

---

## Hardware-Aware Auto-Config

When `--seq-len` or `--lora-r` is not set, the trainer reads free VRAM from `nvidia-smi` and picks values based on the **lowest** available card:

| Free VRAM | seq_len | lora_r | micro_bs | dtype |
|-----------|---------|--------|----------|-------|
| ≥ 24 GB | 1024 | 16 | 4 | BF16 |
| 16–24 GB | 512 | 8 | 2 | BF16 |
| 8–16 GB | 256 | 4 | 2 | FP16 |
| 4–8 GB | 128 | 2 | 1 | FP16 |
| < 4 GB | 64 | 2 | 1 | FP16 |

- **`--gradient-checkpointing`**: reduces memory at the cost of compute. Recommended for < 8 GB VRAM. Does not work with `lora_dropout`.
- **`--flash-attention`**: Ampere+ GPUs (SM ≥ 8.0), **planned but not yet enabled**.

---

## Checkpoints & Resume

- Each `checkpoint-<step>/` holds: LoRA weights, optimizer state, trainer state (scheduler, scaler, validation history).
- Running the same command again resumes from the latest valid checkpoint automatically.
- `best/` holds weights with the lowest validation loss.
- Older checkpoints without optimizer state resume weights only, with a warning.

### GRPO results

- Saved in `grpo/`; `grpo/best/` holds weights with the best measured reward.
- If the supervised adapter changes, old GRPO results move to `grpo.stale-<time>/` (not deleted).
- Merge prefers `grpo/best`, then `best`, then latest checkpoint.

---

## Merge & Grow

After training, merge LoRA into the base model and optionally add layers to grow it:

```bash
python main.py merge \
  --adapter runs/auto/best/adapter.safetensors \
  --grow-layers 2
```

New layers start with zero-initialized `o_proj` and `down_proj`, so `x + 0 + 0 = x` at insertion — **no degradation** of existing knowledge.

Output saved to `models/merged/model.safetensors` with `config.json` and tokenizer files.

---

## Python API

```python
import sys; sys.path.insert(0, "python")
import mymodel as mm

# Device info
print(mm.detect_gpus())              # list of GPUs
print(mm.auto_plan(seq_len=256))     # dtype / grad_accum / micro_bs
print(mm.auto_hardware_plan())       # full HW-aware plan

# Training
mm.train(
    "models/base_model", "data/train.bin",
    out_dir="runs/exp1", steps=None, save_every=100,
    val_data_path="data/val.bin",
)

# Load model, merge LoRA, export safetensors
m = mm.AutoModel.from_pretrained("models/base_model", dtype="f16", device="cuda")
m.inject_lora(["q_proj", "k_proj", "v_proj", "o_proj"], r=8, alpha=16.0, dropout=0.1)
m.load_lora_safetensors("runs/exp1/best/adapter.safetensors")
m.merge_lora()
m.save_safetensors("models/merged/model.safetensors")

# Merge then grow
m.merge_and_grow(add_layers=2)
m.save_safetensors("models/merged_grown/model.safetensors")

# Response scoring (Word-boundary + F1) and GRPO advantages
s = mm.rl.score_response("Use parameterized queries.", expected="parameterized queries")
adv = mm.rl.compute_advantages([s["total_reward"], 0.0])

# Image processing (Pillow/OpenCV -> Tensor)
img = mm.vision.load_image_tensor("frame.jpg", size=(640, 640), device="cuda")

# Generate reports (errors, warnings, hints)
mm.reports.generate_summary()
```

---

## Alternative commands via `python -m mymodel`

```bash
PYTHONPATH=python python -m mymodel doctor
PYTHONPATH=python python -m mymodel train --model models/base_model --data data/train.bin --out runs/exp1 --lora-dropout 0.1
PYTHONPATH=python python -m mymodel train-grpo --model models/base_model --out runs/exp1
PYTHONPATH=python python -m mymodel merge --base models/base_model --adapter runs/exp1/best/adapter.safetensors --out models/merged --grow-layers 2
PYTHONPATH=python python -m mymodel report
```

---

## Project Layout

| Path | Role |
|------|------|
| `rust/crates/rt_core/` | Core: Tensors, nn layers, LoRA, optimizers, data, RL, vision |
| `rust/crates/models/` | Dynamic `ModelConfig` and registry |
| `rust/crates/py_backend/` | PyO3 native module (`mymodel._backend`) |
| `rust/crates/xdp_logging/` | Unified `[XDP-SYSTEM]` logging |
| `python/mymodel/` | Python frontend |
| `main.py` | Main CLI tool |
| `configs/run_config.json` | Saved setup config (auto-created) |
| `configs/model.env` | Shell-compatible path defaults |
| `guard/forgetting_guard.py` | Anti-forgetting tools |
| `scripts/prepare_cpu.py` | CPU data prep and build helper |
| `tests/` | Python tests |

---

## Tests

```bash
cargo test --workspace
python -m unittest discover -s tests -v
```

---

## Releases

Published builds available on the [Releases](https://github.com/xdp-ai/XDP-Froge/releases) page.

[![Architecture diagram](https://gitdiagram.com/diagram-badge.svg)](https://gitdiagram.com/xdp-ai/xdp-froge?utm_source=readme&utm_medium=badge)
[![Architecture diagram of xdp-ai/xdp-froge](https://gitdiagram.com/xdp-ai/xdp-froge/diagram.png)](https://gitdiagram.com/xdp-ai/xdp-froge?utm_source=readme&utm_medium=picture)

---

## License

MIT
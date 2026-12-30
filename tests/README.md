# XDP-Forge Tests / Examples

This folder contains complete, runnable examples for every feature of XDP-Forge.
Each file is standalone and shows the correct way to use one capability.

## Files

| File | Purpose |
|------|---------|
| `setup_example.py` | Hardware-aware auto-config (detect GPUs, pick seq_len/lora_r/grad_accum) |
| `clean_data_example.py` | Data cleaning pipeline (MinHash LSH dedup, perplexity, toxicity, packing) |
| `train_single_gpu.py` | Single-GPU training with all safety features |
| `train_multi_gpu.py` | Multi-GPU DDP training (world_size, --gpus, --ddp) |
| `train_advanced_features.py` | All advanced flags: SwiGLU, NTK RoPE, gradient clip, label smoothing, SWA, fp8, QLoRA, KV-cache quant, curriculum |
| `merge_and_grow_example.py` | Merge LoRA into base model + grow identity-safe layers |
| `doctor_example.py` | Inspect GPUs, AutoPlan, backend status |
| `report_example.py` | Generate XDP-REPORT summary |
| `python_api_example.py` | Direct Python API usage (no CLI) |
| `curriculum_learning_example.py` | Short-to-long sequence curriculum (phase 1 → phase 2) |
| `run_all_examples.py` | Run all examples in order |

## Quick start

```bash
# 1. Detect your hardware and get an automatic plan
python tests/setup_example.py

# 2. Clean your raw data before training
python tests/clean_data_example.py

# 3. Train (single GPU, auto hardware)
python tests/train_single_gpu.py

# 4. Merge the trained adapter into a full model
python tests/merge_and_grow_example.py

# 5. Inspect status and get a report
python tests/doctor_example.py
python tests/report_example.py
```

## CLI cheat sheet

```bash
# Setup (interactive, recommended first step)
python main.py setup

# Clean raw JSONL data
python main.py clean-data --input data/raw.jsonl --output data/clean.jsonl

# Train with full auto-hardware
python main.py train --datasets data/clean.jsonl --out runs/my_run

# Train with advanced features
python main.py train --datasets data/clean.jsonl --out runs/advanced \
    --gradient-clip 1.0 --label-smoothing 0.1 --swa --fp8 \
    --qlora --kv-cache-quant --curriculum --world-size 1

# Multi-GPU (2 cards)
python main.py train --datasets data/clean.jsonl --out runs/ddp \
    --world-size 2 --gpus "0,1" --ddp

# Merge + grow 4 new layers
python main.py merge --base models/base_model \
    --adapter runs/my_run/best/adapter.safetensors --out models/merged \
    --grow-layers 4

# Doctor (check GPUs + backend)
python main.py doctor

# Report
python main.py report
```

## Architecture

- **Backend**: 100% Rust (`rust/crates/`) — training loop, LoRA, attention, checkpoints
- **Frontend**: Python CLI (`main.py`) + Python API (`python/mymodel/`)
- **Bridge**: PyO3 (`rust/crates/py_backend/`) exposes Rust as `mymodel._C`

All training hyperparameters (seq_len, lora_r, grad_accum, dtype) are computed
automatically from your GPU VRAM via `auto_hardware_plan()` — no manual tuning needed.

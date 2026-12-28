# XDP-Forge

> *Forge open-source LLMs at Rust speed.*

**Fast, low-VRAM LLM training & RL library — Rust backend (PyO3 + Candle), thin Python frontend.**
Supports any Hugging Face causal LM (`config.json` auto-detected) and scales across `1..N` NVIDIA GPUs with zero hardcoded device counts.

> **[!CRITICAL] GPU REQUIRED:** An **NVIDIA GPU with CUDA toolkit (`nvcc`)** is **strictly required** for training (e.g. Tesla T4, L4, A100, RTX 30xx/40xx). CPU-only mode is for unit tests/syntax checks and is not suitable for real training.

---

## Why XDP-Forge?

| Aspect | Summary |
|---|---|
| **Purpose** | Train, fine-tune (LoRA/rsLoRA), evaluate, merge, and score open-source LLMs with low VRAM and minimal Python overhead. |
| **Pros** | Pure-Rust training loop (no Python loop overhead) · Auto-builds Rust+CUDA on first import (`< 50 MB` wheel) · Low VRAM (`Chunked Cross-Entropy`, F16/BF16 QKV + F32 softmax/LoRA/RoPE) · Complete-state `Auto-Resume`, `grad_accum`, `AdaptiveScheduler (EMA)`, validation splits + `Early Stopping`, `NaN` stop guard, and `Reports` (`jsonl` + `summary.md`) · KV-cached greedy and top-p generation · Optional sampled GRPO fine-tuning · Architecture-agnostic (`config.json` auto-detect). |
| **Cons / Limitations** | Requires **NVIDIA GPU + CUDA (`nvcc`) + Rust toolchain** to build · Single-GPU execution in `train_rust` today (multi-GPU `AutoPlan` detection exists, full DDP sync is planned) · GRPO uses the built-in expected-text reward and defaults to 10 updates over at most 8 prompts per update; it is a small baseline, not a general-purpose reward-model pipeline · Windows builds need Visual Studio C++ Build Tools (Linux/Colab/Lightning recommended). |

---

## Install & Build

```bash
pip install maturin numpy safetensors huggingface_hub datasets transformers
# Rust is required: https://rustup.rs
```

**Auto-build (recommended):** On the first `import mymodel` or `python main.py`, the Rust+CUDA backend compiles automatically with `--auditwheel skip` (small wheel, **< 50 MB** — links to your system CUDA libs).

**Manual build (CUDA):**
```bash
export CUDA_COMPUTE_CAP=75   # 75=T4, 80=A100, 86=RTX 30xx, 89=L4/40xx
export PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1
cd rust/crates/py_backend
python -m maturin build --release --features cuda --auditwheel skip --out ../../../target/wheels
cp ../../../target/release/libmymodel_rs.so ../../../python/mymodel/_backend.so
```

---

## Quick Start (`main.py`)

Edit `DATASETS = [...]` in `main.py` (accepts **Hugging Face IDs** or **local `.jsonl` files/folders**), or pass flags:

```bash
python main.py \
  --model dphn/Dolphin3.0-Llama3.2-1B \
  --datasets oi-uae/cyber-security path/to/local.jsonl \
  --val-data path/to/validation.bin \
  --grpo-data data/grpo.jsonl \
  --steps 3000 --seq-len 256 --lr 1e-4 --merge
```

`--val-data` accepts an optional `u32_le` token shard. Without it, training uses the existing 5% split for 40+ unique sequences, reserves `max(2, n/10)` sequences for 10–39, and warns/disables validation below 10. Early stopping is disabled when fewer than 10 validation sequences are available.

When `data/grpo.jsonl` exists, `main.py` automatically runs sampled GRPO after supervised training; alternatively, provide `--grpo-data`. Each non-empty JSONL line must contain string fields `prompt` and `expected`. If no single file is present, the trainer also accepts aligned `data/prompts.jsonl` and `data/rewards.jsonl` files. GRPO is skipped with a log message when no reward data is found.

---

## Python API

```python
import sys; sys.path.insert(0, "python")
import mymodel as mm

print(mm.detect_gpus())                        # 0..N GPUs
print(mm.auto_plan(seq_len=256))               # auto dtype / grad_accum / micro_bs

# Pure-Rust training (PackedShard + Dedup + grad_accum + Val/EarlyStop + NaN guard + Auto-Resume)
mm.train("models/base_model", "data/train.bin", out_dir="runs/exp1", steps=None, save_every=100, val_data_path="data/val.bin")

# Load, merge LoRA, and export safetensors
m = mm.AutoModel.from_pretrained("models/base_model", dtype="f16", device="cuda")
m.inject_lora(["q_proj", "k_proj", "v_proj", "o_proj"], r=8, alpha=16.0)
m.load_lora_safetensors("runs/exp1/best/adapter.safetensors")
m.merge_lora()
m.save_safetensors("models/merged/model.safetensors")

# Automated RL scoring (word-boundary + F1) & GRPO advantages
s = mm.rl.score_response("Use parameterized queries.", expected="parameterized queries")
adv = mm.rl.compute_advantages([s["total_reward"], 0.0])

# Vision tensors (Pillow / OpenCV -> Tensor; Rust IoU/NMS)
img = mm.vision.load_image_tensor("frame.jpg", size=(640, 640), device="cuda")

# Reports (errors, warnings, hints -> reports/xdp_report.jsonl + summary.md)
mm.reports.generate_summary()
```

---

## Unified CLI

```bash
PYTHONPATH=python python -m mymodel doctor
PYTHONPATH=python python -m mymodel train --model models/base_model --data data/train.bin --out runs/exp1
PYTHONPATH=python python -m mymodel train-grpo --model models/base_model --out runs/exp1
PYTHONPATH=python python -m mymodel merge --base models/base_model --adapter runs/exp1/best/adapter.safetensors --out models/merged
PYTHONPATH=python python -m mymodel report
```

---

## Key Features

- **Pure-Rust Supervised Training Loop:** `PackedShard`, `FNV-1a` dedup, `Chunked Cross-Entropy`, `grad_accum`, `AdaptiveScheduler (EMA)`, `AdamW` (`f64` norm check + grad clipping), `NaN` stop guard, atomic full-state checkpoints, validation split + `Early Stopping`, and `Auto-Resume`.
- **Optional GRPO:** Sampled top-p response groups, reward-derived advantages, differentiable completion-token log probabilities, frozen-base KL reference, gradient clipping, and atomic optimizer/scaler checkpoints.
- **System logs:** Console output starts with `[XDP-SYSTEM] - `; build and Python logging output is captured in `build.log`.
- **Precision & Low VRAM:** `LoRA` & `RoPE` in `F32`; `Attention` scores/softmax in `F32` with `Q/K/V` in native `F16/BF16`.
- **Extra Modules:** `rt_core::complex` (Euler, Gauss, `f64`-twiddle FFT linear convolution), `rt_core::rl` (differentiable Tensor GRPO loss + `RewardEngine`), `rt_core::vision` (`BBox`, `IoU`, `NMS`).
- **Auto-Test CI:** `.github/workflows/ci.yml` runs `py_compile`, `cargo test`, `cargo clippy`, and wheel size check.

## Layout

| Path | Role |
|---|---|
| `rust/crates/rt_core/` | Core runtime (tensors, nn, LoRA, optim, cluster, data, complex, rl, vision, io) |
| `rust/crates/models/` | Dynamic `ModelConfig` + `GenericCausalLM` + `ModelRegistry` |
| `rust/crates/py_backend/` | PyO3 native module (`mymodel._backend`) |
| `python/mymodel/` | Thin Python frontend (`_autobuild`, `reports`, `cli`, `trainer`, `models`, `rl`, `vision`) |
| `main.py` / `main.ipynb` | Local CLI trainer / Colab-Kaggle notebook |
| `scripts/prepare_cpu.py` | Standalone CPU dataset prep & build helper |

## License

MIT

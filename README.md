> [!WARNING]
> # ⚠️ GPU REQUIRED ⚠️
> ### An **NVIDIA GPU with the CUDA toolkit (`nvcc`)** is **mandatory** for training.
> CPU mode is only for tests and tiny smoke runs.
> Website : https://xdp-froge.netlify.app/



# XDP-Forge

> *Forge open-source LLMs at Rust speed.*

[![CI](https://github.com/xdp-ai/XDP-Froge/actions/workflows/ci.yml/badge.svg)](https://github.com/xdp-ai/XDP-Froge/actions/workflows/ci.yml) · [Releases](https://github.com/xdp-ai/XDP-Froge/releases)

**Fast, low-VRAM LLM training & RL library — Rust backend (PyO3 + Candle), thin Python frontend.**
Loads Hugging Face causal LMs that follow the supported Llama-style layout (`config.json` auto-detected). `train_rust` currently runs on a single device.


---

## Why XDP-Forge?

| Aspect | Summary |
|---|---|
| **Purpose** | Train, fine-tune (LoRA/rsLoRA), evaluate, merge, and score open-source LLMs with low VRAM and minimal Python overhead. |
| **Pros** | Pure-Rust training loop (no Python loop overhead) · Auto-builds Rust+CUDA on first import (`< 50 MB` wheel) · Low VRAM (`Chunked Cross-Entropy`, F16/BF16 QKV + F32 softmax/LoRA/RoPE) · Complete-state `Auto-Resume`, `grad_accum`, `AdaptiveScheduler (EMA)`, validation splits + `Early Stopping`, `NaN` stop guard, and `Reports` (`jsonl` + `summary.md`) · KV-cached greedy and top-p generation · Optional sampled GRPO fine-tuning · Architecture-agnostic (`config.json` auto-detect). |
| **Limitations** | Single-device training (multi-GPU detection exists, DDP sync is planned) · GRPO is a small baseline with a built-in expected-text reward (10 updates, up to 8 prompts per update) · Building needs the Rust toolchain; Windows also needs Visual Studio C++ Build Tools. |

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

## Checkpoints & Resume

- Each `checkpoint-<step>/` holds the LoRA adapter, optimizer state and trainer state (scheduler, scaler, validation history). Running the same command again resumes from the latest valid one.
- `best/` holds the adapter with the lowest validation loss.
- Older checkpoints without optimizer state resume the weights only, with a warning.
- GRPO results live in `grpo/`. `grpo/best/` holds the weights that earned the best measured reward; the weights after the final update are not scored.
- If the supervised adapter changes, old GRPO results are moved to `grpo.stale-<time>/` (not deleted).
- `--merge` prefers `grpo/best`, then `best`, then the latest checkpoint.

---

## Generation

`generate_ids` (greedy) and `generate_ids_sampled` (temperature, top-p) use a KV-cache. When the context window is full, the window slides and the cache is rebuilt, so later tokens are slower.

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
- **System logs:** project log lines start with `[XDP-SYSTEM] - `; build output goes to `build.log`.
- **Precision & Low VRAM:** `LoRA` & `RoPE` in `F32`; `Attention` scores/softmax in `F32` with `Q/K/V` in native `F16/BF16`.
- **Extra Modules:** `rt_core::complex` (Euler, Gauss, `f64`-twiddle FFT linear convolution), `rt_core::rl` (differentiable Tensor GRPO loss + `RewardEngine`), `rt_core::vision` (`BBox`, `IoU`, `NMS`).
- **CI:** installs Python libraries, runs all Rust and Python tests and Clippy, builds the CPU wheel, trains and resumes a tiny model, and uploads the wheel as a workflow artifact.

## Layout

| Path | Role |
|---|---|
| `rust/crates/rt_core/` | Core runtime (tensors, nn, LoRA, optim, cluster, data, complex, rl, vision, io) |
| `rust/crates/models/` | Dynamic `ModelConfig` + `GenericCausalLM` + `ModelRegistry` |
| `rust/crates/py_backend/` | PyO3 native module (`mymodel._backend`) |
| `python/mymodel/` | Thin Python frontend (`_autobuild`, `reports`, `cli`, `trainer`, `models`, `rl`, `vision`) |
| `main.py` | Local CLI trainer |
| `rust/crates/xdp_logging/` | Shared `[XDP-SYSTEM]` logging |
| `tests/` | Python tests for GRPO orchestration |
| `pipeline/`, `tools/`, `dashboard/` | Older data, evaluation and reporting utilities |
| `scripts/prepare_cpu.py` | Standalone CPU dataset prep & build helper |

## Tests

```bash
cargo test --workspace
python -m unittest discover -s tests -v
```

## Releases

Versioned builds are published on the [Releases](https://github.com/xdp-ai/XDP-Froge/releases) page.

[![Architecture diagram](https://gitdiagram.com/diagram-badge.svg)](https://gitdiagram.com/xdp-ai/xdp-froge?utm_source=readme&utm_medium=badge)
[![Architecture diagram of xdp-ai/xdp-froge](https://gitdiagram.com/xdp-ai/xdp-froge/diagram.png)](https://gitdiagram.com/xdp-ai/xdp-froge?utm_source=readme&utm_medium=picture)
## License

MIT

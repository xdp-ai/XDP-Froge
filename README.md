# XDP-Forge 
> [!NOTE]
> ### **Cross-Platform Hardware Support**
> **XDP-Forge** runs on **NVIDIA GPUs (`--features cuda`)**, **Apple Silicon macOS (`--features metal`)**, and **CPU (Windows / Linux / macOS)**. **AMD ROCm** detection (`rocm-smi`) is included for future/PyTorch-ROCm fallback.

<img width="6428" height="5808" alt="xdp-ai-XDP-Froge-diagram" src="https://github.com/user-attachments/assets/506b047a-cfd7-4dcd-8c69-03de18ea2a17" />


**XDP-Forge** is a lightweight LLM fine-tuning library with a **pure-Rust training engine** (`PyO3` + `candle-core`) and a **clean Python API**. It is designed to train and merge Llama-style causal language models efficiently on consumer and cloud GPUs (such as NVIDIA Tesla T4, 15 GB VRAM).

---

## Highlights

- **Pure-Rust training loop** — LoRA fine-tuning, gradient checkpointing, chunked cross-entropy, AdamW, and `GradScaler` without Python loop overhead.
- **Hardware-aware auto-config** — Automatically selects `dtype` (`f16` / `bf16`), `seq_len`, `lora_r`, `grad_accum`, and `gradient_checkpointing` from detected GPU VRAM.
- **Multi-dataset support** — Pass a single Hugging Face dataset ID, a local `.jsonl` file, or a mixed list `data=["ds1", "ds2", "local.jsonl"]`.
- **Automatic chat template** — Uses `tokenizer.apply_chat_template()` when available, with a safe instruction/response fallback.
- **Live progress & telemetry** — Streams per-step metrics to stdout (`[XDP] step ...`) and writes structured `telemetry.jsonl`.
- **Auto-resume & anti-forgetting** — Saves `adapter.safetensors`, `optimizer.safetensors`, and `trainer_state.json`; resumes seamlessly from the latest checkpoint.
- **Post-training utilities** — Built-in LoRA merging, GGUF export (`mm.export_gguf`), Hugging Face Hub upload (`mm.push_to_hub`), and telemetry plotting (`mm.plot_telemetry`).
- **Alignment helpers** — Baseline GRPO orchestration (`run_grpo`) plus numerically stable DPO loss (`mm.dpo_loss_scalar`) and SFT loss masking (`mm.build_sft_loss_mask`).
- **Colab-ready** — Auto-detects `/content/drive` (`noexec`) and builds Rust artifacts in `/tmp/xdp_target`.

---

## Supported Architectures

Configured through a single registry table (`MODEL_SPECS` in `rust/crates/models/src/lib.rs`):

| `model_type` | Status | Notes |
|--------------|--------|-------|
| `llama` | Verified | GQA + RoPE + RMSNorm |
| `mistral` | Verified | GQA + RoPE + RMSNorm + `sliding_window` |
| `qwen2` | Verified | GQA + RoPE + RMSNorm + `attention_bias=true` |
| `qwen3`, `smollm2`, `yi` | Declared (unverified) | Llama-compatible; not yet validated on real weights |
| `gemma`, `gemma2` | Unsupported (in progress) | `attn_logit_softcapping`, `final_logit_softcapping`, and `RMSNorm+1` implemented; not yet enabled in `MODEL_SPECS` |
| `phi3`, `internlm2` | Unsupported | Fused `qkv_proj` / `wqkv` unpacking required |
| `deepseek_v2`, `mixtral`, `mamba` | Unsupported | Explicitly rejected with `RtError::InvalidArg` |

---

## Installation

### Requirements

- **Python** 3.9+ (tested on 3.12 / 3.13)
- **Rust** toolchain ([rustup.rs](https://rustup.rs))
- **NVIDIA GPU + CUDA Toolkit** (`nvcc`) for training
- **Windows builds only:** [Visual Studio C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) (`cl.exe` / `link.exe`)

### Local setup (`.venv`)

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Build the CUDA backend manually

```bash
export CUDA_COMPUTE_CAP=75       # 75=T4 | 80=A100 | 86=RTX 30xx | 89=L4/RTX 40xx
export PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1
export CARGO_TARGET_DIR=/tmp/xdp_target   # Recommended on Google Colab / Drive

cd rust/crates/py_backend
python -m maturin build --release --features cuda --auditwheel skip --out /tmp/xdp_wheels
cd ../../..
cp /tmp/xdp_target/release/libmymodel_rs.so python/mymodel/_backend.so
```

### Verify environment

```bash
python -m mymodel doctor --smoke
```

---

## Quick Start

### 1. High-level Python API (`mm.train`)

```python
import mymodel as mm

mm.train(
    model="dphn/Dolphin3.0-Llama3.2-1B",
    data=[
        "tatsu-lab/alpaca",
        "data/custom.jsonl",
    ],
    out="runs/my_run",
    steps=200,
    max_seq_len=512,
    lora_r=16,
    lora_alpha=32.0,
    gradient_checkpointing=True,
    merge=True,
)
```

For gated Hugging Face models (such as `meta-llama/Llama-3.2-1B`), accept the license on Hugging Face and export your token:

```bash
export HF_TOKEN="hf_..."
```

### 2. CLI (`python -m mymodel`)

```bash
# Train from a pre-tokenized u32_le .bin shard
python -m mymodel train \
    --model models/base_model \
    --data data/train.bin \
    --out runs/cli_run \
    --steps 200 \
    --seq-len 512 \
    --lora-r 16 \
    --lora-alpha 32.0 \
    --gradient-checkpointing \
    --merge

# Inspect hardware and build tools
python -m mymodel doctor --smoke

# Merge a LoRA adapter manually
python -m mymodel merge \
    --base models/base_model \
    --adapter runs/cli_run/best/adapter.safetensors \
    --out runs/cli_run/merged
```

### 3. Post-training utilities

```python
import mymodel as mm

# Plot loss, ema_loss, ppl, and throughput from telemetry.jsonl
mm.plot_telemetry("runs/my_run/telemetry.jsonl", "runs/my_run/telemetry.png")

# Convert a merged model to GGUF (requires llama.cpp)
mm.export_gguf("runs/my_run/merged", "runs/my_run/model.gguf", quantization="f16")

# Generate an Ollama Modelfile from the GGUF export
mm.export_ollama_modelfile("runs/my_run/model.gguf", system_prompt="You are a helpful assistant.")

# Upload a merged model or adapter to Hugging Face Hub
url = mm.push_to_hub("runs/my_run/merged", repo_id="username/my-model", private=False)
print(url)
```

### 4. Compare base vs. merged model

```bash
python scripts/eval_compare.py \
    --base models/base_model \
    --merged runs/my_run/merged \
    --out runs/eval_compare.jsonl
```

---

## Verified Benchmark (Google Colab — Tesla T4, 15 GB VRAM)

Measured directly with `mm.train()` on `dphn/Dolphin3.0-Llama3.2-1B` (~1B params, `LlamaForCausalLM`) + `tatsu-lab/alpaca` (`f16`, `seq_len=512`, `lora_r=8`, `grad_accum=4`, `gradient_checkpointing=True`):

![Tesla T4 Training Telemetry](image/t4_benchmark.jpg)
![Tesla T4 100-Step Benchmark](image/t4_100_benchmark.png)
| Metric | 50-Step Run | 100-Step Run (Latest) |
|--------|-------------|-----------------------|
| `ema_loss` | `2.0578` → `1.8965` | `2.0866` → `1.7437` |
| `val_loss` | `1.7231` | `1.7067` (step 50) → `1.6582` (step 100) |
| `ema_ppl` | `7.83` → `6.66` (`step ppl: 4.91`) | `8.06` → `5.72` (`step ppl: 4.98`) |
| Throughput (`tok/s`) | avg `404.0` (peak `439.7`) | avg `349.1` (final `398.0`, peak `426.8`) |
| Total tokens | `102,400` | `409,600` |
| Total runtime | `253.5s` (~4.2 min) | `1,173.4s` (~19.6 min) |
| NaN / Inf rows | `0` | `0` |

### Head-to-Head: XDP-Forge vs. PyTorch + PEFT (Same Tesla T4)

Measured on the exact same GPU (`Tesla T4`, 15 GB VRAM), model (`dphn/Dolphin3.0-Llama3.2-1B`), `f16`, `seq_len=512`, `lora_r=8`, `grad_accum=4`, `gradient_checkpointing=True` (2,048 tokens/step):

![XDP-Forge vs PyTorch + PEFT on Tesla T4](image/xdp_vs_pytorch_t4.png)

| Engine | Avg Throughput (`tok/s`) | Peak (`tok/s`) | Avg Step Time | Notes |
|--------|--------------------------|----------------|---------------|-------|
| **XDP-Forge** (Rust `candle-core`, v0.1) | `404.0` | `439.7` | `~5.03s` | No FlashAttention / SDPA yet; `micro_batch=1` |
| **PyTorch + PEFT** (SDPA / cuBLAS) | `2,108.9` | `2,170.2` | `0.97s` | Peak VRAM: `3,188 MB` |

> [!NOTE]
> PyTorch + PEFT is currently **~5.2× faster** on Tesla T4 because it uses fused SDPA/cuBLAS kernels. Adding **FlashAttention-2 / fused SDPA** and **batched forward (`micro_batch > 1`)** to `XDP-Forge`'s Rust engine is the top priority to close and surpass this gap.

---

## Google Colab

Open [`notebooks/xdp_forge_colab.ipynb`](notebooks/xdp_forge_colab.ipynb), select **Runtime → Change runtime type → T4 GPU**, and run the cells in order. The notebook builds Rust inside `/tmp/xdp_target` to avoid Google Drive's `noexec` restriction.

---

## Running Tests

```bash
# Python unit tests
python -m unittest discover -s tests -v

# Rust model registry & config tests
cargo test -p models --no-default-features

# Rust runtime tests (including NF4 quantization)
cargo test -p rt_core
```

---

## Project Layout

```text
MyModel/
├── python/mymodel/          # Python API, CLI, auto-config, extras, GRPO/DPO/SFT helpers
├── rust/crates/
│   ├── models/              # ModelRegistry, ModelConfig, GenericCausalLM
│   ├── rt_core/             # Tensors, LoRA, AdamW, GradScaler, norms, NF4 quant, shards
│   ├── py_backend/          # PyO3 native extension (_backend.so)
│   ├── llm_core/            # Legacy standalone crate
│   └── trainer/             # Legacy CLI crate (depends on llm_core)
├── notebooks/               # Google Colab notebook
├── scripts/                 # Data prep & base-vs-merged evaluation scripts
└── tests/                   # Python unit tests
```

---

## Notes & Known Constraints

- **Multi-GPU LoRA DDP (host-staged):** `rust/crates/py_backend/src/ddp.rs` adds disjoint sequence sharding, host-staged `f32` gradient averaging across ranks, and rank-0 LoRA weight broadcast when `world_size > 1` (zero NCCL dependency). Needs to be compiled and validated on a multi-GPU CUDA host.
- **`lora_dropout` + `gradient_checkpointing`:** Cannot be combined (`ValueError` raised in Python before calling Rust).
- **Planned / stubbed flags:** `flash_attention`, `swa`, `fp8`, `kv_cache_quant`, `qlora`, and `curriculum` emit a warning when `strict=False` (default) or raise `NotImplementedError` when `strict=True`.
- **Legacy crates:** `rust/crates/llm_core` and `rust/crates/trainer` are retained for reference and are not part of the active Python backend path.

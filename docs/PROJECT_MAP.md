# PROJECT MAP — XDP-Forge / MyModel

**Generated:** Architecture documentation for the XDP-Forge / MyModel library.  
**Scope:** All project files under `C:\Users\kaled\Desktop\Train\MyModel` (excluding `target/`, `.venv/`, build artifacts).  
**Status:** READ-ONLY audit — no files modified during this analysis.

---

## 1. Overview

**What it is:** XDP-Forge (code name `MyModel`) is a library for training and fine-tuning open-source LLMs (Llama-style causal LMs), built in **Rust for speed and memory efficiency** with a **thin Python frontend** using **PyO3 + candle-core**. Training happens 100% in Rust; Python only orchestrates data prep, model download, and telemetry.

**What problem it solves:** Training LLMs on consumer GPUs (e.g., Tesla T4 with ~15 GB VRAM) by minimizing VRAM usage via LoRA, gradient checkpointing, mixed precision (FP16/BF16), chunked cross-entropy, and hardware-aware auto-config of `seq_len`, `lora_r`, `grad_accum`.

**Current limitations (per README + verified in code):**
| Limitation | Source |
|------------|--------|
| Single-device training only | README line 47; `py_backend/src/lib.rs:1028-1029` warns if `world_size > 1` |
| GRPO is a simplified baseline | README line 48; `trainer.py:392` `run_grpo()` |
| Multi-GPU DDP not implemented | README line 47; `py_backend:1028-1029` |
| Flash Attention, fp8, QLoRA, KV-cache quant, SWA, Curriculum accepted but ignored | README lines 51-55; `py_backend/src/lib.rs:1016-1027` |

**Verified discrepancies between README and code:**
| Item | README says | Code says |
|------|-------------|-----------|
| `main.py train` command | Updated README to use `python -m mymodel train` (matches `cli.py`). | `main.py` runs Phases 0-6 orchestration only; `train` subcommand lives in `cli.py` (`python -m mymodel train`). |
| `mm.train()` signature | `mm.train(model, data, out, steps=None, save_every=100, ...)` (README line 220-224) | `__init__.py:62` has `model, data, out="runs/auto", steps=None, epochs=1, seed=42, lora_r=None, lora_alpha=16.0, max_seq_len=None, gradient_checkpointing=None, merge=False, grow_layers=0, val_split=0.05, grpo=False`. **No `save_every`, `val_data_path`, `lr`, `lora_dropout`, etc.** |
| `trainer.py` `train()` signature | — | `trainer.py:93-123` accepts `model_dir, data_path, out_dir, steps, seq_len, lr, ...` — different parameter names than `__init__.py` |

---

## 2. Architecture Graph

```mermaid
graph TD
    %% Entry points
    main_py[main.py<br/>Phase orchestration 0-6]
    cli_mymodel[python -m mymodel<br/>cli.py:main()]
    init_py[python/mymodel/__init__.py<br/>mm.train() high-level API]

    %% Python modules
    cli[cli.py<br/>CLI subcommands: doctor/train/merge/report/train-grpo]
    trainer[trainer.py<br/>train() → _C.train_rust]
    cluster[cluster.py<br/>GPU detection + AutoPlan]
    models_py[models.py<br/>AutoModel wrapper]
    reports[reports.py<br/>XDP-REPORT logging]
    rl[rl.py<br/>GRPO scoring + advantages]
    vision[vision.py<br/>Image/video tensor loading]
    tensor[tensor.py<br/>Tensor ops wrapper]
    optim[optim.py<br/>CosineScheduler]
    system_log[system_log.py<br/>[XDP-SYSTEM] logging]

    %% Rust backend
    py_backend[py_backend/src/lib.rs<br/>PyO3 module: _C / _backend]
    rt_core[rt_core/src/lib.rs<br/>Runtime: tensor, nn, optim, data, io, rl, vision]
    models_rs[models/src/lib.rs<br/>ModelRegistry + GenericCausalLM]
    config_rs[models/src/config.rs<br/>ModelConfig from config.json]
    transformer_rs[models/src/transformer.rs<br/>forward/backward/LoRA]
    io_rs[rt_core/src/io.rs<br/>safetensors load/save]
    cluster_rs[rt_core/src/cluster.rs<br/>detect_gpus + AutoPlan]
    adamw_rs[rt_core/src/optim/adamw.rs<br/>AdamW optimizer]
    scaler_rs[rt_core/src/optim/scaler.rs<br/>GradScaler]

    %% External
    hf[Hugging Face Hub<br/>model + dataset download]
    candle[candle-core<br/>CPU/CUDA tensor engine]
    safetensors[safetensors format]

    %% Connections
    main_py --> cli
    cli_mymodel --> cli
    init_py --> cli
    init_py --> trainer
    init_py --> cluster
    init_py --> models_py
    init_py --> reports
    init_py --> rl
    init_py --> vision

    cli --> trainer
    cli --> reports
    cli --> models_py

    trainer --> py_backend
    trainer --> cluster
    trainer --> rl

    cluster --> py_backend
    cluster --> cluster_rs

    py_backend --> rt_core
    py_backend --> models_rs
    py_backend --> io_rs
    py_backend --> adamw_rs
    py_backend --> scaler_rs

    models_rs --> config_rs
    models_rs --> transformer_rs
    models_rs --> rt_core

    rt_core --> candle
    py_backend --> candle
    io_rs --> safetensors

    init_py -.-> hf
    trainer -.-> hf
```

**Key relationship layers (top → bottom):**
1. `main.py` — Phase orchestration (0-6), calls `cli.py` subcommands
2. `cli.py` — CLI argument parsing, dispatches to `trainer.py` / `models.py` / `reports.py`
3. `__init__.py` — `mm.train()` high-level auto-training API; downloads model from HF, tokenizes data, calls `_rust_train`
4. `trainer.py` — `train()` wrapper; auto-computes `seq_len`/`grad_accum` from VRAM; calls `_C.train_rust`
5. `py_backend/src/lib.rs` — PyO3 `_C.train_rust()`: Rust training loop, checkpointing, validation, telemetry
6. `rt_core/` — Candle-backed runtime: tensors, nn layers, LoRA, AdamW, GradScaler, data shards, GPU detection
7. `models/` — `ModelRegistry::load()`, `GenericCausalLM`, `ModelConfig` from `config.json`
8. `candle-core` — underlying tensor engine (CPU/CUDA/Metal)

---

## 3. File Map

### Python frontend

| File | Purpose | Key functions/classes (line) |
|------|---------|------------------------------|
| `python/mymodel/__init__.py` | Package init + high-level `mm.train()` API | `train()` L62, `_install_system_logging` L5, `ensure_backend` L7 |
| `python/mymodel/__main__.py` | Enables `python -m mymodel` | `main()` L3 |
| `python/mymodel/cli.py` | CLI subcommands (doctor/train/merge/report/train-grpo) | `cmd_train()` L70, `cmd_merge()` L128, `cmd_doctor()` L51, `build_parser()` L166 |
| `python/mymodel/trainer.py` | `train()` wrapper → `_C.train_rust`; GRPO; SWA | `train()` L93, `train_loop()` L16, `run_grpo()` L392, `_swa_average()` L188 |
| `python/mymodel/cluster.py` | GPU detection + hardware-aware auto-config | `detect_gpus()` L22, `auto_seq_len_for_vram()` L53, `auto_lora_r_for_vram()` L66, `auto_grad_accum_for_vram()` L77, `auto_hardware_plan()` L86 |
| `python/mymodel/models.py` | `AutoModel` / `CausalLM` Python wrapper | `CausalLM` class L13, `supported_model_types()` L7 |
| `python/mymodel/reports.py` | XDP-REPORT structured logging | `ReportLogger` class L11, `generate_summary()` L82 |
| `python/mymodel/optim.py` | Cosine scheduler wrapper | `CosineScheduler` class L6 |
| `python/mymodel/rl.py` | GRPO scoring + advantages | `score_response()` L7, `compute_advantages()` L12 |
| `python/mymodel/vision.py` | Image/video tensor loading | `load_image_tensor()` L12, `load_video_tensor()` L23 |
| `python/mymodel/tensor.py` | Tensor ops wrapper | `Tensor`, `zeros`, `ones`, `randn`, `tensor`, `cross_entropy` |
| `python/mymodel/nn.py` | PyTorch-like nn.Module base | `Module` class L6, `Sequential` class L15 |
| `python/mymodel/system_log.py` | `[XDP-SYSTEM]` logging | `install()` L43, `system_log()` L16 |

### Rust backend

| File | Purpose | Key items (line) |
|------|---------|------------------|
| `rust/crates/py_backend/src/lib.rs` | PyO3 native module `_C` | `train_rust()` L978, `score_response_json()` L1570, `grpo_advantages()` L1578 |
| `rust/crates/rt_core/src/lib.rs` | Runtime crate root | `RtError` L21, re-exports L14-18 |
| `rust/crates/rt_core/src/cluster.rs` | GPU detection + AutoPlan | `detect_gpus()` L18, `AutoPlan::compute()` L71 |
| `rust/crates/rt_core/src/data.rs` | Data shard reading + dedup | `PackedShard` |
| `rust/crates/rt_core/src/device.rs` | DType + Device enums | `DType`, `Device` |
| `rust/crates/rt_core/src/io.rs` | safetensors load/save | `load_var_builder()` L8, `save_safetensors()` L62 |
| `rust/crates/rt_core/src/tensor.rs` | Tensor wrapper around candle | `Tensor` struct L9, `from_u32()` L50, `chunked_cross_entropy()` |
| `rust/crates/rt_core/src/nn/lora.rs` | LoRA linear layer | `LoRALinear`, `TrainingMode` |
| `rust/crates/rt_core/src/nn/mod.rs` | NN module root | `Embedding`, `Linear`, `RmsNorm`, `RotaryEmbedding` |
| `rust/crates/rt_core/src/optim/adamw.rs` | AdamW optimizer | `AdamW::new()` L22, `step_accum()` |
| `rust/crates/rt_core/src/optim/scaler.rs` | GradScaler for FP16 | `GradScaler` |
| `rust/crates/rt_core/src/optim/sched.rs` | Adaptive LR scheduler | `AdaptiveScheduler` |
| `rust/crates/rt_core/src/rl.rs` | Reward engine + GRPO | `RewardEngine`, `compute_advantages()` |
| `rust/crates/rt_core/src/vision.rs` | Vision compute (hot path) | — |
| `rust/crates/models/src/lib.rs` | Model trait + registry | `CausalLM` trait L15, `ModelRegistry::load()` L83 |
| `rust/crates/models/src/config.rs` | ModelConfig from config.json | `ModelConfig` struct L8, `from_dir()` L74 |
| `rust/crates/models/src/transformer.rs` | GenericCausalLM implementation | `forward()` L387, `forward_checkpointed()` L500, `backward_checkpointed()` L520, `trainable_vars()` L482, `inject_lora()` L453, `merge_lora()` L470 |

### Project infrastructure

| File | Purpose |
|------|---------|
| `main.py` | Phase 0-6 orchestration entry point |
| `scripts/prepare_cpu.py` | CPU data prep + tokenization to u32_le .bin shards |
| `tests/traintest.py` | End-to-end training tests (GPU required) |
| `tests/__init__.py` | Test package marker |
| `guard/forgetting_guard.py` | Anti-forgetting replay planner + reservoir |
| `configs/run_config.json` | Saved setup config (auto-created by `setup`) |
| `configs/model.env` | Shell-compatible path defaults |
| `docs/` | Documentation (ENVIRONMENT.md, MODEL_CARD_LOCAL.md, FINAL_REPORT.md) |
| `build.log` | Rust build log |
| `logs/run.log` | Execution log |
| `requirements.txt` | Python dependencies |

---

## 4. Training Flow (End-to-End)

**Entry: `python -m mymodel train --model <dir> --data <shard.bin> --out <dir>`**

| Step | File:Line | What happens |
|------|-----------|--------------|
| 1 | `cli.py:220` `main()` → `cli.py:166` `build_parser()` | argparse parses `--model`, `--data`, `--out`, `--steps`, `--seq-len`, `--lora-r`, etc. |
| 2 | `cli.py:70` `cmd_train()` | Calls `trainer.train()` with keyword args |
| 3 | `trainer.py:93` `train()` | Auto-computes `seq_len` (L129-135) and `grad_accum` (L138-144) from VRAM if not specified |
| 4 | `trainer.py:146` | Calls `_C.train_rust()` (PyO3) with all parameters |
| 5 | `py_backend/src/lib.rs:978` `train_rust()` | Computes `AutoPlan` (L1011), validates `flash_attention`/`qlora`/etc are ignored (L1016-1027), loads model via `ModelRegistry::load()` (L1074), injects LoRA (L1084) |
| 6 | `py_backend:1041` | Loads data shard via `PackedShard::from_bin()`, dedups sequences (L1043) |
| 7 | `py_backend:1047-1050` | Determines `total_steps`: uses `steps` arg if > 0, otherwise `shard.num_sequences` |
| 8 | `py_backend:1101-1237` | Auto-resume: scans `out_dir` for `checkpoint-*/`, validates checkpoint state, loads optimizer/scheduler/scaler if found |
| 9 | `py_backend:1264` `for step in start_step..total_steps` | Main training loop |
| 10 | `py_backend:1271-1365` | Micro-batch loop (`eff_accum` times): load sequence, forward pass, chunked cross-entropy loss, backward, accumulate gradients |
| 11 | `py_backend:1368-1411` | Average loss, adaptive LR, gradient clipping, `opt.step_accum()` (AdamW update), `scaler.update()` |
| 12 | `py_backend:1418-1442` | Save checkpoint every `save_every` steps (telemetry + trainer state + adapter weights) |
| 13 | `py_backend:1458-1501` | Validation loss evaluation, early stopping if `bad_evals >= 5` |
| 14 | `py_backend:1503-1524` | Write telemetry record to `telemetry.jsonl` |
| 15 | `trainer.py:186-187` | If `swa=True`, runs `_swa_average()` |
| 16 | `trainer.py:178-184` | If `grpo_data_path` set, runs `run_grpo()` |
| 17 | `trainer.py:185` | Returns telemetry path string |

**Checkpoint contents** (`checkpoint-<step>/`): `adapter.safetensors` (LoRA weights), `optimizer.safetensors`, `trainer_state.json` (step, scheduler, scaler, val_loss_best, etc.)

---

## 5. Import / Call Flow

### Name `train` used in three places (potential confusion):

| Location | Signature | Used by |
|----------|-----------|---------|
| `__init__.py:62` | `train(model, data, out, steps, epochs, seed, lora_r, lora_alpha, max_seq_len, gradient_checkpointing, merge, grow_layers, val_split, grpo)` | `mm.train()` public API |
| `trainer.py:93` | `train(model_dir, data_path, out_dir, steps, seq_len, lr, min_lr, warmup_ratio, weight_decay, lora_r, lora_alpha, lora_dropout, lora_targets, save_every, log_every, target_tokens_per_step, grad_accum, val_data_path, grpo_data_path, gradient_checkpointing, flash_attention, gradient_clip, label_smoothing, swa, world_size, curriculum, kv_cache_quant, qlora)` | `cli.py:80`, `__init__.py:359` (as `_rust_train`) |
| `py_backend:978` | `train_rust(model_dir, data_path, out_dir, steps, seq_len, lr, min_lr, warmup_ratio, weight_decay, lora_r, lora_alpha, lora_dropout, lora_targets, save_every, log_every, target_tokens_per_step, grad_accum, val_data_path, gradient_checkpointing, flash_attention, gradient_clip, label_smoothing, swa, fp8, world_size, kv_cache_quant, qlora, curriculum)` | `trainer.py:146` |

**Import chain for `python -m mymodel train`:**
```
__main__.py:3  →  cli.py:main()  →  cli.py:build_parser()  →  cli.py:cmd_train()
                                                       →  trainer.py:train()
                                                       →  py_backend:_C.train_rust()
```

**Import chain for `mm.train()`:**
```
__init__.py:train()  →  downloads model from HF  →  tokenizes data  →  _rust_train()  →  trainer.py:train()  →  py_backend:_C.train_rust()
```

**Repetition note:** The word `train` appears as: `mm.train()` (`__init__.py:62`), `trainer.train()` (`trainer.py:93`), `_C.train_rust()` (`py_backend:978`), `cli.cmd_train()` (`cli.py:70`), `main.py` phases call `main.py train` (but `main.py` has no train subcommand — this is a **documentation/code mismatch**).

---

## 6. Config Graph — Parameter Defaults by Layer

| Parameter | `cli.py` default | `trainer.py` default | `__init__.py` default | Auto-computed from VRAM? | File:Line |
|-----------|-----------------|---------------------|----------------------|--------------------------|-----------|
| `seq_len` | `None` (L181) | `None` (L98) → auto from VRAM | `None` (L71) → `auto_seq_len_for_vram()` | Yes | `cluster.py:53` |
| `lora_r` | `8` (L183) | `8` (L103) | `None` (L69) → `auto_lora_r_for_vram()` | Yes | `cluster.py:66` |
| `grad_accum` | — | `1` (L110) → auto if `<=1` | — | Yes | `cluster.py:77` |
| `steps` | `0` = auto (L180) | `None` | `None` | Yes (from token count) | `__init__.py:342` |
| `lr` | `1e-4` (L182) | `1e-4` (L99) | `1e-4` (hardcoded L365) | No | — |
| `lora_alpha` | `16.0` (L184) | `16.0` (L104) | `16.0` (L70) | No | — |
| `lora_dropout` | `0.0` (L185) | `0.0` (L105) | `0.0` (hardcoded L371) | No | — |
| `gradient_checkpointing` | `False` flag (L187) | `False` (L113) | `None` → `min_free < 8GB` (L134-135) | Yes | — |
| `flash_attention` | `False` flag (L188) | `False` (L114) | `False` (hardcoded L379) | Ignored in Rust | `py_backend:1016-1027` |
| `swa` | — | `False` (L116) | `False` (hardcoded L382) | No | — |
| `fp8` | — | `False` (L118) | `False` (hardcoded L383) | Ignored in Rust | `py_backend:1016-1027` |
| `qlora` | — | `False` (L122) | `False` (hardcoded L387) | Ignored in Rust | `py_backend:1016-1027` |
| `kv_cache_quant` | — | `False` (L121) | `False` (hardcoded L386) | Ignored in Rust | `py_backend:1016-1027` |
| `curriculum` | — | `False` (L120) | `False` (hardcoded L385) | Ignored in Rust | `py_backend:1016-1027` |
| `val_split` | — | — | `0.05` (L75) | No | — |
| `merge` | — | — | `False` (L73) | No | — |
| `grow_layers` | — | — | `0` (L74) | No | — |
| `grpo` | — | — | `False` (L76) | No | — |

**Note:** `cli.py` does NOT expose `grad_accum`, `val_split`, `merge`, `grow_layers`, `grpo`, `seed`, `epochs`. These are only available via `__init__.py` `mm.train()` or `trainer.py` directly.

---

## 7. Settings and Output Files

| Path | Created by | Contents |
|------|-----------|----------|
| `configs/run_config.json` | `main.py setup` (Phase 0) | Phase state, key numbers, commands |
| `configs/model.env` | — | Shell-compatible path defaults |
| `docs/state/phase-N.json` | `main.py` `write_phase_state()` L61 | Per-phase status, key_numbers, commands, timestamps |
| `docs/ENVIRONMENT.md` | Phase 0 | Environment documentation |
| `docs/MODEL_CARD_LOCAL.md` | Phase 1 | Local model card |
| `docs/FINAL_REPORT.md` | `main.py` L1230 | Final report of all phases |
| `docs/chat_template_golden.txt` | Phase 1 | Tokenizer chat template output |
| `docs/generation_samples.jsonl` | Phase 1 | Generation outputs |
| `docs/BENCHMARKS.md` | Phase 4 | Benchmark results |
| `docs/EVAL.md` | Phase 5 | Evaluation report |
| `docs/RELEASE_NOTES.md` | Phase 6 | Release notes |
| `runs/<out>/telemetry.jsonl` | `py_backend:1524` | Per-step training metrics |
| `runs/<out>/checkpoint-<step>/` | `py_backend:1431` | LoRA adapter, optimizer state, trainer state |
| `runs/<out>/best/adapter.safetensors` | `py_backend:1478` | Best validation adapter |
| `runs/<out>/shards/train.bin` | `__init__.py:326-333` | Tokenized training data (u32_le) |
| `runs/<out>/shards/val.bin` | `__init__.py:326-333` | Tokenized validation data |
| `runs/<out>/train.log` | `__init__.py:101` | Training log |
| `logs/run.log` | `main.py:41` | Phase execution log |
| `build.log` | `system_log.py:49` | Rust build log |
| `reports/xdp_report.jsonl` | `reports.py:12` | Structured report events |
| `reports/summary.md` | `reports.py:115` | Markdown summary of WARN/ERROR |
| `data/train.bin` | `scripts/prepare_cpu.py` | Pre-tokenized u32_le shard |
| `models/base_model/` | HF download | `config.json`, `model.safetensors`, tokenizer files |

---

## 8. Tests

### Python tests (`tests/`)

| File | Covers |
|------|--------|
| `tests/traintest.py` | `test_train_signature` — verifies `mm.train()` signature; `test_dedup_and_split_no_leakage` — dedup correctness; `test_hardware_auto_plan` — VRAM-based auto-config values; `test_end_to_end_real_training` — real GPU training (skipped without GPU/HF_TOKEN); `test_gpu_required_for_real_training` — skip logic |
| `tests/__init__.py` | Empty package marker |

### Rust tests (`cargo test --workspace`)

| File | Covers |
|------|--------|
| `py_backend/src/lib.rs:1592+` | `validation_split_handles_thresholds()` — verifies validation split count logic; `tiny_model()` test helper |

**Not covered by tests:**
- `gradient_checkpointing` + `lora_dropout` conflict (only a runtime error, no test)
- Auto-resume from checkpoint (logic exists but no dedicated test)
- GRPO end-to-end
- `merge_and_grow` with layer expansion
- Multi-GPU (single device only)

---

## 9. Risks and Technical Debt

| Risk | File:Line | Details |
|------|-----------|---------|
| **Flash Attention ignored** | `py_backend/src/lib.rs:1016-1027` | Accepted by API, `warn!` only, no implementation |
| **fp8 ignored** | `py_backend:1016-1027` | Accepted, `warn!` only |
| **QLoRA ignored** | `py_backend:1016-1027` | Accepted, `warn!` only |
| **KV-cache quant ignored** | `py_backend:1016-1027` | Accepted, `warn!` only |
| **SWA ignored** | `py_backend:1016-1027` | Accepted, `warn!` only |
| **Curriculum ignored** | `py_backend:1016-1027` | Accepted, `warn!` only |
| **`main.py train` doesn't exist** | `main.py` (no train subcommand) | README line 101 says `python main.py train` but `main.py` only has `--from` argument; train is in `cli.py` |
| **`__init__.py` vs `trainer.py` signature mismatch** | `__init__.py:62` vs `trainer.py:93` | Different parameter names (`model` vs `model_dir`, `data` vs `data_path`, `out` vs `out_dir`, `max_seq_len` vs `seq_len`) |
| **`cli.py` doesn't expose `grad_accum`** | `cli.py:166-214` | No `--grad-accum` argument; auto-computed only |
| **`lora_dropout` + `gradient_checkpointing` conflict** | `py_backend:1035-1039` | Returns error if both set; README mentions this (line 172) |
| **`model.safetensors` required** | `__init__.py:193` | Raises `FileNotFoundError` if weights missing |
| **HF_TOKEN required for gated models** | `__init__.py:164` | `snapshot_download` needs token for gated repos |
| **CPU mode limited** | `trainer.py:134-135` | Falls back to `seq_len=128` without GPU; no actual CPU training path |

---

## 10. How to Start as an Agent

### Suggested reading order

1. **`README.md`** — Overall purpose, features, limitations
2. **`main.py`** — Phase orchestration (understand the project's Phase 0-6 workflow)
3. **`python/mymodel/__init__.py`** — High-level `mm.train()` API (the main user entry point)
4. **`python/mymodel/cli.py`** — CLI subcommands and argument parsing
5. **`python/mymodel/trainer.py`** — The `train()` wrapper that calls Rust
6. **`rust/crates/py_backend/src/lib.rs`** — The actual Rust training loop (`train_rust`)
7. **`rust/crates/rt_core/src/cluster.rs`** — GPU detection and AutoPlan (VRAM-based auto-config)
8. **`rust/crates/models/src/transformer.rs`** — Model forward/backward/LoRA implementation
9. **`python/mymodel/cluster.py`** — Python auto-config functions (`auto_seq_len_for_vram`, etc.)

### First 5 questions a new agent should be able to answer

1. **How does training start?** → `python -m mymodel train` → `cli.py:cmd_train()` → `trainer.py:train()` → `_C.train_rust()` in Rust
2. **How is `seq_len` auto-computed?** → `cluster.py:auto_seq_len_for_vram()`: VRAM ≥24GB → 1024, ≥16GB → 512, ≥8GB → 256, ≥4GB → 128, else 64
3. **How is `grad_accum` computed?** → `cluster.py:auto_grad_accum_for_vram()`: micro_bs based on VRAM, then `ceil(target_tokens_per_step / (micro_bs * seq_len))`
4. **What happens with `flash_attention=True`?** → `py_backend:1016-1027`: `warn!` only, ignored in training
5. **How does auto-resume work?** → `py_backend:1101-1237`: scans `out_dir` for `checkpoint-*/`, validates state, loads optimizer/scheduler/scaler, resumes from `start_step`

---

## 11. Unconfirmed (cannot be determined from code alone)

| Item | Why unconfirmed |
|------|-----------------|
| Actual VRAM usage per `seq_len`/`lora_r` combination | Requires running training on GPU with `nvidia-smi` monitoring |
| Whether `model.safetensors` (~2.4 GB) fits in T4 15 GB VRAM alongside LoRA + gradients | Requires measurement; reported OOM at seq_len=256/512 with lora_r=4/8 |
| `candle-core` version compatibility with CUDA 13.0 / Driver 595.91.07 | Not specified in Cargo.toml or code |
| Whether `PackedShard::from_bin()` memory-maps or loads fully into RAM | `rt_core/src/data.rs` not fully read |
| Exact size of `detached_inputs` Vec in `forward_checkpointed` | `transformer.rs:507` stores `x.clone()` per layer; size depends on hidden_size × seq_len |
| Whether `dedup_sequences()` in `data.rs` loads entire shard into memory | Not fully read |
| GRPO reward engine scoring logic details | `rt_core/src/rl.rs` not fully read |
| `vision.py` Rust backend support | `rt_core/src/vision.rs` exists but not fully verified |

---

**Files read for this map:** README.md, main.py, python/mymodel/__init__.py, __main__.py, cli.py, trainer.py, cluster.py, models.py, reports.py, optim.py, rl.py, vision.py, tensor.py, nn.py, system_log.py, scripts/prepare_cpu.py, tests/traintest.py, rust/crates/py_backend/src/lib.rs (key sections), rust/crates/rt_core/src/lib.rs, cluster.rs, io.rs, tensor.rs (partial), optim/adamw.rs (partial), rust/crates/models/src/lib.rs, config.rs, transformer.rs (key sections)

**Files not read:** rust/crates/rt_core/src/data.rs, device.rs, nn/mod.rs, nn/lora.rs, optim/sched.rs, optim/scaler.rs, rl.rs, vision.rs, rust/crates/models/src/transformer.rs (full), python/mymodel/_autobuild.py, python/mymodel/_backend.so (binary), guard/forgetting_guard.py, docs/*.md (other than README)
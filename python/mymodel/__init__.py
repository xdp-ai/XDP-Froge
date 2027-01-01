"""MyModel — PyTorch-like Python frontend backed by Rust (PyO3 + Candle)."""

from .system_log import install as _install_system_logging

_install_system_logging()

from ._autobuild import ensure_backend

_backend = ensure_backend()  # May be None if Rust build failed (no MSVC/CUDA on Windows)

from .cluster import detect_gpus, auto_plan, auto_seq_len_for_vram, auto_lora_r_for_vram, auto_grad_accum_for_vram

# Tensor module requires the Rust backend; only import when available.
try:
    from .tensor import Tensor, zeros, ones, randn, tensor, cross_entropy
    _HAS_TENSOR = True
except Exception:
    Tensor = zeros = ones = randn = tensor = cross_entropy = None
    _HAS_TENSOR = False

from .models import AutoModel, supported_model_types
from .optim import CosineScheduler
from .dpo import dpo_loss_scalar
from .extras import export_gguf, export_ollama_modelfile, plot_telemetry, push_to_hub
from .multimodal import detect_modality, scan_multimodal_dir
from .pipeline_helpers import (
    build_masked_shard,
    evaluate_dpo_batch,
    prepare_multimodal_manifest,
    release_gate,
)
from .sft_mask import build_sft_loss_mask
from .trainer import train as _rust_train
from . import cli, nn, optim, trainer, cluster, rl, vision, reports

import sys as _sys
from pathlib import Path as _Path
_guard_root = str(_Path(__file__).resolve().parents[2] / "guard")
if _guard_root not in _sys.path:
    _sys.path.insert(0, _guard_root)
from forgetting_guard import ReplayPlanner, Reservoir

__all__ = [
    "Tensor",
    "zeros",
    "ones",
    "randn",
    "tensor",
    "cross_entropy",
    "AutoModel",
    "supported_model_types",
    "CosineScheduler",
    "dpo_loss_scalar",
    "build_sft_loss_mask",
    "export_gguf",
    "push_to_hub",
    "plot_telemetry",
    "detect_modality",
    "scan_multimodal_dir",
    "build_masked_shard",
    "evaluate_dpo_batch",
    "prepare_multimodal_manifest",
    "release_gate",
    "detect_gpus",
    "auto_plan",
    "train",
    "cli",
    "nn",
    "optim",
    "trainer",
    "cluster",
    "rl",
    "vision",
    "reports",
]


# ---------------------------------------------------------------------------
# High-level one-line training API: `mymodel.train(model=..., data=..., out=...)`
# Everything is computed automatically from GPU count / VRAM / data size.
# ---------------------------------------------------------------------------

def train(
    model: str,
    data: str | list[str] | tuple[str, ...],
    out: str = "runs/auto",
    steps: int | None = None,
    epochs: int = 1,
    seed: int = 42,
    lora_r: int | None = None,
    lora_alpha: float = 16.0,
    max_seq_len: int | None = None,
    gradient_checkpointing: bool | None = None,
    merge: bool = False,
    grow_layers: int = 0,
    val_split: float = 0.05,
    grpo: bool = False,
) -> str:
    """Fully automatic training entry point.

    Determines seq_len, lora_r, grad_accum, dtype, gradient_checkpointing and
    steps from the detected GPU(s) and dataset size. Logs every step.

    Auto-detects data format: `messages` (OpenFrontier/Dolphin) >
    `instruction`+`output` (Alpaca) > `prompt`+`solution`.
    Empty or unusable rows are filtered out automatically.

    Example:
        import mymodel as mm
        mm.train(model="dphn/Dolphin3.0-Llama3.2-1B", data="aimar00/OpenFrontier-10K", out="runs/auto")
    """
    import hashlib
    import json
    import math
    import os
    import time
    import array
    from pathlib import Path

    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train.log"

    def log(msg: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    gpus = detect_gpus()
    gpu_count = len(gpus)

    if gpu_count == 0:
        raise RuntimeError(
            "Training requires an NVIDIA GPU with CUDA. No GPU detected. "
            "CPU mode is for smoke tests only (see README)."
        )

    min_free = min(g["free_vram_mb"] for g in gpus)
    min_cc = min(g["compute_cap"] for g in gpus)
    dtype = "bf16" if min_cc >= 8.0 else "f16"
    log(f"GPU: {gpus[0]['name']} | free VRAM {min_free} MB | SM {min_cc} | dtype={dtype}")

    # --- Auto hardware plan -------------------------------------------------
    if max_seq_len is None:
        seq_len = auto_seq_len_for_vram(min_free)
    else:
        seq_len = max_seq_len

    if lora_r is None:
        lora_r = auto_lora_r_for_vram(min_free)

    grad_accum = auto_grad_accum_for_vram(min_free, seq_len)

    if gradient_checkpointing is None:
        gradient_checkpointing = min_free < 8_000

    log(f"seq_len={seq_len} | lora_r={lora_r} | grad_accum={grad_accum} | "
        f"gradient_checkpointing={gradient_checkpointing} | epochs={epochs} | seed={seed}")

    # --- Download model + tokenizer + weights ------------------------------
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    model_dir = Path("models") / "base_model"
    model_dir.mkdir(parents=True, exist_ok=True)

    # Record requested revision so we never silently reuse a stale model.
    meta_path = model_dir / "xdp_meta.json"
    requested_revision = None

    # Check if an existing model dir matches what we want.
    existing_meta = None
    if meta_path.exists():
        try:
            existing_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            existing_meta = None

    if existing_meta and existing_meta.get("repo_id") == model and existing_meta.get("revision"):
        requested_revision = existing_meta["revision"]
        log(f"Using cached model: {model} @ {requested_revision}")
    else:
        log(f"Downloading model: {model}")
        try:
            snapshot_download(
                repo_id=model,
                local_dir=str(model_dir),
                allow_patterns=[
                    "config.json",
                    "tokenizer.json",
                    "tokenizer_config.json",
                    "special_tokens_map.json",
                    "generation_config.json",
                    "model.safetensors",
                ],
            )
        except Exception as exc:
            msg = str(exc)
            exc_name = type(exc).__name__
            if exc_name == "GatedRepoError" or "401" in msg or "403" in msg or "gated" in msg.lower():
                raise RuntimeError(
                    f"Access denied downloading gated/private model '{model}'. "
                    "Steps to fix:\n"
                    "  1. Accept the model license on Hugging Face (https://huggingface.co/" + model + ").\n"
                    "  2. Create a read token at https://huggingface.co/settings/tokens.\n"
                    "  3. Export HF_TOKEN=<your_token> in your environment before running."
                ) from exc
            raise
        # Try to record the commit hash.
        try:
            from huggingface_hub import HfApi
            api = HfApi()
            info = api.model_info(repo_id=model)
            requested_revision = getattr(info, "sha", "unknown")
        except Exception:
            requested_revision = "unknown"
        meta_path.write_text(
            json.dumps({"repo_id": model, "revision": requested_revision}, indent=2),
            encoding="utf-8",
        )
        log(f"Model saved: {model} @ {requested_revision}")

    # Safety: confirm config.json + weights exist before training.
    if not (model_dir / "config.json").exists():
        raise FileNotFoundError(f"config.json missing in {model_dir}")
    if not (model_dir / "model.safetensors").exists():
        raise FileNotFoundError(f"model.safetensors missing in {model_dir} — weights not downloaded")

    tok = AutoTokenizer.from_pretrained(str(model_dir))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # --- Build chat-formatted texts from data ------------------
    # Auto-detect column format: messages > instruction+output (Alpaca) > prompt+solution > question+answer > text
    texts: list[str] = []
    skipped_rows: int = 0

    def _first_non_empty(row: dict, keys: tuple[str, ...]) -> str:
        for k in keys:
            v = row.get(k)
            if isinstance(v, str) and v.strip():
                return v.strip()
        return ""

    def _build_from_messages(messages: list[dict]) -> str | None:
        normalized: list[dict[str, str]] = []
        user_parts: list[str] = []
        assistant_parts: list[str] = []
        system_parts: list[str] = []
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role", "") or "").strip().lower()
            content = (msg.get("content") or "").strip()
            if not content:
                continue
            if role in ("user", "human"):
                user_parts.append(content)
                normalized.append({"role": "user", "content": content})
            elif role in ("assistant", "model", "gpt"):
                assistant_parts.append(content)
                normalized.append({"role": "assistant", "content": content})
            elif role in ("system", "developer"):
                system_parts.append(content)
                normalized.append({"role": "system", "content": content})
        if not normalized:
            return None
        if getattr(tok, "chat_template", None):
            try:
                return tok.apply_chat_template(normalized, tokenize=False, add_generation_prompt=False)
            except Exception:
                pass
        user_part = "\n".join(system_parts + user_parts) if system_parts else "\n".join(user_parts)
        outp = "\n".join(assistant_parts)
        return f"### Instruction:\n{user_part}\n\n### Response:\n{outp}"

    def row_to_text(row: dict) -> str | None:
        # 1. messages (OpenFrontier / Dolphin / ShareGPT chat style)
        messages = row.get("messages")
        if messages and isinstance(messages, list):
            t = _build_from_messages(messages)
            if t:
                return t

        # 2. conversations list (ShareGPT style with from/to or human/gpt)
        conversations = row.get("conversations")
        if conversations and isinstance(conversations, list):
            t = _build_from_messages(conversations)
            if t:
                return t

        # 3. instruction + input + output (Alpaca style)
        instr = _first_non_empty(row, ("instruction", "query", "question", "prompt", "input"))
        inp = _first_non_empty(row, ("input", "context"))
        outp = _first_non_empty(row, ("output", "response", "answer", "solution", "completion"))
        if instr or outp:
            user_part = instr + (("\n" + inp) if inp else "")
            return f"### Instruction:\n{user_part}\n\n### Response:\n{outp}"

        # 4. prompt + solution / response / answer
        prompt = _first_non_empty(row, ("prompt", "instruction", "query", "question"))
        solution = _first_non_empty(row, ("solution", "response", "answer", "output"))
        if prompt or solution:
            return f"### Instruction:\n{prompt}\n\n### Response:\n{solution}"

        # 5. Single text field
        text = _first_non_empty(row, ("text", "content", "passage"))
        if text:
            return f"### Instruction:\n{text}\n\n### Response:\n"

        return None

    data_items = [data] if isinstance(data, (str, Path)) else list(data)
    if not data_items:
        raise ValueError("data must be a non-empty dataset id, path, or list of datasets")

    for item in data_items:
        data_path = Path(item)
        if data_path.exists() and data_path.suffix.lower() == ".jsonl":
            with data_path.open(encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        skipped_rows += 1
                        continue
                    t = row_to_text(row)
                    if t:
                        texts.append(t)
                    else:
                        skipped_rows += 1
        else:
            # HF dataset id
            from datasets import load_dataset
            log(f"Loading HF dataset: {item}")
            ds = load_dataset(str(item), split="train")
            for row in ds:
                t = row_to_text(row)
                if t:
                    texts.append(t)
                else:
                    skipped_rows += 1

    if not texts:
        raise ValueError(f"No usable rows found in dataset: {data} (skipped {skipped_rows} rows)")

    # Deterministic dedup by content hash.
    seen: set[str] = set()
    unique_texts: list[str] = []
    for t in texts:
        h = hashlib.blake2b(t.encode("utf-8"), digest_size=8).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        unique_texts.append(t)
    log(f"Dataset: {len(unique_texts)} unique rows (deduped from {len(texts)}, skipped {skipped_rows} unusable)")

    # --- Split examples BEFORE tokenization (no val leakage) ----------------
    import random
    rng = random.Random(seed)
    rng.shuffle(unique_texts)
    n_val = max(1, int(len(unique_texts) * val_split))
    train_texts = unique_texts[n_val:]
    val_texts = unique_texts[:n_val]
    log(f"Split: train={len(train_texts)} val={n_val} (seed={seed}, val_split={val_split})")

    # --- Tokenize into separate u32_le shards ------------------------------
    shards_dir = out_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    def tokenize_shard(rows: list[str], name: str) -> tuple[Path, int]:
        ids = array.array("I")
        for t in rows:
            ids.extend(tok.encode(t, add_special_tokens=False))
        path = shards_dir / f"{name}.bin"
        with path.open("wb") as f:
            ids.tofile(f)
        return path, len(ids)

    train_shard, train_tokens = tokenize_shard(train_texts, "train")
    val_shard, val_tokens = tokenize_shard(val_texts, "val")
    log(f"Train shard: {train_tokens:,} tokens -> {train_shard}")
    log(f"Val shard: {val_tokens:,} tokens -> {val_shard}")

    # --- Auto steps from token count ---------------------------------------
    tokens_per_step = seq_len * grad_accum
    if steps is None:
        steps = max(1, (train_tokens * epochs) // tokens_per_step)
        log(f"Auto steps: {steps} ({train_tokens:,} train tokens x {epochs} epoch(s) / {tokens_per_step} per step)")
    else:
        log(f"Steps: {steps} (manual)")

    # --- Forgetting guard (actually used) ----------------------------------
    planner = ReplayPlanner(["text"], min_old_share=0.0, min_current_share=0.5)
    reservoir = Reservoir(cap=1000, seed=seed)
    # Reserve a small replay buffer from train texts for anti-forgetting.
    replay_count = max(1, len(train_texts) // 100)
    for t in train_texts[:replay_count]:
        reservoir.add("text", t)
    log(f"Forgetting guard: reservoir={reservoir.seen.get('text', 0)} examples collected (replay is not wired into training yet)")

    # --- Run Rust training (keyword args, no positional ambiguity) ---------
    t0 = time.time()
    telemetry = _rust_train(
        model_dir=str(model_dir),
        data_path=str(train_shard),
        out_dir=str(out_dir),
        steps=steps,
        seq_len=seq_len,
        lr=1e-4,
        min_lr=1e-5,
        warmup_ratio=0.03,
        weight_decay=0.01,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.0,
        lora_targets=["q_proj", "k_proj", "v_proj", "o_proj"],
        save_every=50,
        log_every=1,
        target_tokens_per_step=tokens_per_step,
        grad_accum=grad_accum,
        val_data_path=str(val_shard),
        gradient_checkpointing=gradient_checkpointing,
        flash_attention=False,
        gradient_clip=None,
        label_smoothing=0.0,
        swa=False,
        fp8=False,
        world_size=1,
        curriculum=False,
        kv_cache_quant=False,
        qlora=False,
    )

    dt = time.time() - t0
    log(f"Training finished in {dt:.1f}s -> {out_dir}")

    # --- Optional merge -----------------------------------------------------
    if merge:
        import argparse
        adapter = out_dir / "best" / "adapter.safetensors"
        if not adapter.is_file():
            # Fall back to latest checkpoint.
            ckpts = sorted(
                [p for p in out_dir.iterdir() if p.is_dir() and p.name.startswith("checkpoint-")],
                key=lambda p: int(p.name.split("-", 1)[1]) if p.name.split("-", 1)[1].isdigit() else 0,
            )
            if ckpts:
                adapter = ckpts[-1] / "adapter.safetensors"
        if adapter.is_file():
            cli.cmd_merge(argparse.Namespace(
                base=str(model_dir),
                adapter=str(adapter),
                out=str(out_dir / "merged"),
                lora_r=lora_r,
                lora_alpha=lora_alpha,
                targets="q_proj,k_proj,v_proj,o_proj",
                grow_layers=grow_layers,
            ))
            log(f"Merged model -> {out_dir / 'merged'}")
        else:
            log("Merge skipped: no adapter found")

    # --- Optional GRPO ------------------------------------------------------
    if grpo:
        trainer.run_grpo(
            model_dir=str(model_dir),
            out_dir=str(out_dir),
            lora_r=lora_r,
            lora_alpha=lora_alpha,
        )
        log("GRPO fine-tuning complete")

    return telemetry

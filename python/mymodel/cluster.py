"""Thin Python wrapper for Rust `AutoCluster` / `AutoPlan` with hardware-aware auto-config."""

import json
import os

try:
    from . import _backend as _C
except ImportError:
    _C = None


def _env_gpu_hint() -> bool:
    if os.environ.get("COLAB_GPU") == "1":
        return True
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):
        return True
    if os.environ.get("LIGHTNING_STUDIO"):
        return True
    return False


def detect_gpus():
    if _C is not None:
        return json.loads(_C.detect_gpus_json())
    # Fallback: no Rust backend (pure-Python mode). Report no GPUs unless a
    # cloud GPU hint is set (then we can't enumerate them, but we know one exists).
    if _env_gpu_hint():
        return [{"index": 0, "name": "cloud-gpu", "free_vram_mb": 0, "total_vram_mb": 0, "compute_cap": 8.0}]
    return []


def auto_plan(seq_len: int = 512, target_tokens_per_step: int = 4096):
    if _C is not None:
        return json.loads(_C.auto_plan_json(seq_len, target_tokens_per_step))
    # Pure-Python fallback plan (CPU-only).
    return {
        "world_size": 1,
        "devices": ["cpu"],
        "dtype": "f32",
        "seq_len": 128,
        "micro_batch_size": 1,
        "grad_accum": max(1, target_tokens_per_step // 128),
        "min_free_vram_mb": 0,
        "lora_r": 2,
        "seq_len_source": "cpu-fallback",
    }


# ---------------------------------------------------------------------------
# Hardware-aware auto-config (zero hardcoded GPU counts, works 0..N GPUs)
# ---------------------------------------------------------------------------

def auto_seq_len_for_vram(vram_mb: int) -> int:
    """Pick `seq_len` from free VRAM per GPU. 16 GB-class cards (e.g. T4 ~14.9 GB free) get 512."""
    if vram_mb >= 22_000:
        return 1024
    if vram_mb >= 14_000:
        return 512
    if vram_mb >= 8_000:
        return 256
    if vram_mb >= 4_000:
        return 128
    return 64


def auto_lora_r_for_vram(vram_mb: int) -> int:
    """Pick LoRA rank from free VRAM per GPU. 16 GB-class cards (e.g. T4 ~14.9 GB free) get 16."""
    if vram_mb >= 14_000:
        return 16
    if vram_mb >= 8_000:
        return 8
    if vram_mb >= 4_000:
        return 4
    return 2


def auto_grow_layers(train_tokens: int) -> int:
    """Suggest how many identity-safe decoder layers to append during merge based on token count."""
    if train_tokens >= 50_000_000:
        return 4
    if train_tokens >= 10_000_000:
        return 2
    if train_tokens >= 2_000_000:
        return 1
    return 0


def auto_grad_accum_for_vram(vram_mb: int, seq_len: int, target_tokens_per_step: int = 4096) -> int:
    """Pick gradient-accumulation steps so effective batch fits VRAM."""
    # The Rust loop runs one sequence per micro-step, so VRAM does not change the count.
    tokens_per_micro = seq_len
    if tokens_per_micro <= 0:
        tokens_per_micro = 1
    return max(1, (target_tokens_per_step + tokens_per_micro - 1) // tokens_per_micro)


def auto_hardware_plan(target_tokens_per_step: int = 4096) -> dict:
    """Compute a complete training plan from detected GPUs: seq_len, lora_r, grad_accum, dtype."""
    gpus = detect_gpus()
    if not gpus:
        return {
            "world_size": 1,
            "devices": ["cpu"],
            "dtype": "f32",
            "seq_len": 128,
            "micro_batch_size": 1,
            "grad_accum": max(1, target_tokens_per_step // 128),
            "min_free_vram_mb": 0,
            "lora_r": 2,
            "seq_len_source": "cpu-fallback",
        }

    min_free_vram_mb = min(g["free_vram_mb"] for g in gpus)
    min_cc = min(g["compute_cap"] for g in gpus)
    dtype = "bf16" if min_cc >= 8.0 else "f16"

    seq_len = auto_seq_len_for_vram(min_free_vram_mb)
    lora_r = auto_lora_r_for_vram(min_free_vram_mb)
    micro_bs = 1 if min_free_vram_mb < 8_000 else (2 if min_free_vram_mb < 16_000 else 4)
    grad_accum = auto_grad_accum_for_vram(min_free_vram_mb, seq_len, target_tokens_per_step)

    return {
        "world_size": len(gpus),
        "devices": [f"cuda:{g['index']}" for g in gpus],
        "dtype": dtype,
        "seq_len": seq_len,
        "micro_batch_size": micro_bs,
        "grad_accum": grad_accum,
        "min_free_vram_mb": min_free_vram_mb,
        "lora_r": lora_r,
        "seq_len_source": "auto-from-vram",
        "compute_cap": min_cc,
    }

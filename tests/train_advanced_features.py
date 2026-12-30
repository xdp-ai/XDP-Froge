"""Example 5: Training with all advanced features enabled.

Enables:
  - SwiGLU MLP (stronger capacity than GELU)          -> config.json use_swiglu=true
  - NTK RoPE scaling (longer context without retrain)  -> config.json rope_scaling="ntk"
  - Sliding Window Attention (less VRAM for long ctx)   -> config.json sliding_window=4096
  - Gradient clipping (prevent exploding gradients)    -> --gradient-clip 1.0
  - Label smoothing (prevent overconfidence)           -> --label-smoothing 0.1
  - SWA (average last checkpoints for stronger model)  -> --swa
  - fp8 mixed precision (Hopper/Ada GPUs, less VRAM)   -> --fp8
  - QLoRA (4-bit quantized LoRA, low-VRAM training)    -> --qlora
  - KV-cache quant (int8 KV cache, inference VRAM)     -> --kv-cache-quant
  - Curriculum learning (short-to-long sequences)      -> --curriculum

Run via CLI:
    python main.py train --datasets data/clean.jsonl --out runs/advanced \
        --gradient-clip 1.0 --label-smoothing 0.1 --swa --fp8 --qlora \
        --kv-cache-quant --curriculum --world-size 1

Or via Python API:
    python tests/train_advanced_features.py
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

import mymodel as mm
from mymodel.cluster import auto_hardware_plan


def main() -> None:
    print("=== XDP-Forge Advanced Features Training Example ===\n")

    hw = auto_hardware_plan()
    print(f"Hardware: {hw['devices']} | dtype={hw['dtype']} | "
          f"seq_len={hw['seq_len']} | lora_r={hw['lora_r']} | "
          f"grad_accum={hw['grad_accum']}\n")

    model_dir = "models/base_model"
    data_path = "data/train.bin"
    out_dir = "runs/advanced"

    telemetry = mm.train(
        model_dir=model_dir,
        data_path=data_path,
        out_dir=out_dir,
        steps=None,
        seq_len=hw["seq_len"],
        lr=1e-4,
        lora_r=hw["lora_r"],
        lora_alpha=16.0,
        save_every=100,
        gradient_checkpointing=True,
        flash_attention=hw["dtype"] == "bf16",
        gradient_clip=1.0,          # clip gradients by global norm
        label_smoothing=0.1,        # (1-eps)*NLL + eps*uniform
        swa=True,                   # average last 5 checkpoints
        fp8=True,                   # fp8 mixed precision (Hopper/Ada)
        world_size=hw["world_size"],
        curriculum=True,            # short-to-long sequence scheduling
        kv_cache_quant=True,        # int8 KV cache for inference
        qlora=True,                 # 4-bit quantized LoRA
    )

    print(f"\nAdvanced training done. Telemetry: {telemetry}")
    print(f"Best adapter (SWA-averaged): {out_dir}/best/adapter.safetensors")
    print(f"\nMerge to full model:")
    print(f"  python main.py merge --base {model_dir} "
          f"--adapter {out_dir}/best/adapter.safetensors --out models/merged_advanced")


if __name__ == "__main__":
    main()

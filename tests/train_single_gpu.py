"""Example 3: Single-GPU training (auto-detected hardware).

Detects your GPU VRAM and automatically picks:
  - dtype (bf16 on Ampere+, f16 otherwise)
  - seq_len (larger for 24GB+, smaller for 4-8GB)
  - lora_r (smaller rank for low VRAM)
  - grad_accum (to hit target tokens per step)

Run:
    python tests/train_single_gpu.py

Or via CLI:
    python main.py train --datasets data/clean.jsonl --out runs/single_gpu
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

import mymodel as mm
from mymodel.cluster import detect_gpus, auto_hardware_plan


def main() -> None:
    print("=== XDP-Forge Single-GPU Training Example ===\n")

    gpus = detect_gpus()
    if not gpus:
        print("[WARN] No GPU detected — this will run in CPU mode (smoke test only).")
    else:
        print(f"Using GPU: cuda:{gpus[0]['index']} | {gpus[0]['name']}")
        print(f"  VRAM: {gpus[0]['free_vram_mb']}/{gpus[0]['total_vram_mb']} MB | SM {gpus[0]['compute_cap']}")

    hw = auto_hardware_plan()
    print(f"\nAuto plan: dtype={hw['dtype']} seq_len={hw['seq_len']} "
          f"lora_r={hw['lora_r']} grad_accum={hw['grad_accum']} micro_bs={hw['micro_batch_size']}")

    model_dir = "models/base_model"
    data_path = "data/train.bin"
    out_dir = "runs/single_gpu"

    telemetry = mm.train(
        model_dir=model_dir,
        data_path=data_path,
        out_dir=out_dir,
        steps=None,            # 0 = auto from shard size
        seq_len=hw["seq_len"],
        lr=1e-4,
        lora_r=hw["lora_r"],
        lora_alpha=16.0,
        save_every=100,
        gradient_checkpointing=hw["min_free_vram_mb"] < 8_000,
        flash_attention=hw["dtype"] == "bf16",
        gradient_clip=1.0,     # prevent exploding gradients
        label_smoothing=0.1,   # prevent overconfidence
        swa=True,              # average last checkpoints for stronger final model
        fp8=False,             # set True on Hopper/Ada GPUs
        world_size=1,          # single GPU
        curriculum=False,      # set True for short-to-long scheduling
    )

    print(f"\nTraining done. Telemetry: {telemetry}")
    print(f"Checkpoints in: {out_dir}/")
    print(f"Best adapter:   {out_dir}/best/adapter.safetensors")


if __name__ == "__main__":
    main()

"""Example 4: Multi-GPU training (DistributedDataParallel).

When you have 2+ GPUs, set --world-size to the number of cards and let
AutoPlan shard work across ranks. Each rank trains on its own data slice.

Run via CLI (recommended):
    python main.py train --datasets data/clean.jsonl --out runs/multi_gpu \
        --world-size 2 --gpus "0,1" --ddp

Or via Python API:
    python tests/train_multi_gpu.py
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

import mymodel as mm
from mymodel.cluster import detect_gpus, auto_hardware_plan


def main() -> None:
    print("=== XDP-Forge Multi-GPU (DDP) Training Example ===\n")

    gpus = detect_gpus()
    world_size = len(gpus)
    print(f"Detected {world_size} GPU(s):")
    for g in gpus:
        print(f"  cuda:{g['index']} | {g['name']} | {g['free_vram_mb']}/{g['total_vram_mb']} MB")

    if world_size < 2:
        print("[WARN] Only 1 GPU detected — DDP will fall back to single-device mode.")
    else:
        print(f"\nDDP world_size = {world_size} — shard your data across ranks before launch.")

    hw = auto_hardware_plan()
    print(f"Auto plan: dtype={hw['dtype']} seq_len={hw['seq_len']} "
          f"lora_r={hw['lora_r']} grad_accum={hw['grad_accum']}")

    model_dir = "models/base_model"
    data_path = "data/train.bin"
    out_dir = "runs/multi_gpu"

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
        gradient_checkpointing=True,   # recommended for multi-GPU to save VRAM
        flash_attention=hw["dtype"] == "bf16",
        gradient_clip=1.0,
        label_smoothing=0.1,
        swa=True,
        fp8=False,
        world_size=world_size,         # number of GPU ranks
        curriculum=False,
    )

    print(f"\nMulti-GPU training done. Telemetry: {telemetry}")
    print(f"Checkpoints in: {out_dir}/")
    print(f"Merged model:   python main.py merge --base {model_dir} --adapter {out_dir}/best/adapter.safetensors --out models/merged")


if __name__ == "__main__":
    main()

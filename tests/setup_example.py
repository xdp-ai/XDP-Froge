"""Example 1: Hardware-aware setup (recommended first step).

This detects your GPUs, reads free VRAM per card, and computes an
automatic training plan (seq_len, lora_r, grad_accum, dtype, micro_bs).
It works for 0 GPUs (CPU smoke test), 1 GPU, or multiple GPUs.

Run:
    python tests/setup_example.py
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

import mymodel as mm
from mymodel.cluster import detect_gpus, auto_hardware_plan


def main() -> None:
    print("=== XDP-Forge Setup Example ===\n")

    gpus = detect_gpus()
    hw = auto_hardware_plan()

    print(f"Detected {len(gpus)} GPU(s):")
    for g in gpus:
        print(
            f"  cuda:{g['index']} | {g['name']} | "
            f"{g['free_vram_mb']}/{g['total_vram_mb']} MB free | SM {g['compute_cap']}"
        )
    if not gpus:
        print("  (none) -> CPU mode (smoke tests only)")

    print("\nAuto-computed hardware plan:")
    print(f"  world_size   : {hw['world_size']}")
    print(f"  devices      : {hw['devices']}")
    print(f"  dtype        : {hw['dtype']}  (bf16 if Ampere+ else f16)")
    print(f"  seq_len      : {hw['seq_len']}")
    print(f"  lora_r       : {hw['lora_r']}")
    print(f"  micro_bs     : {hw['micro_batch_size']}")
    print(f"  grad_accum   : {hw['grad_accum']}")
    print(f"  min_free_vram: {hw['min_free_vram_mb']} MB")

    print("\nNext: run  python main.py train  (uses this plan automatically)")


if __name__ == "__main__":
    main()

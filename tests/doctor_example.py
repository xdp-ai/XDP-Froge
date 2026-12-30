"""Example 7: Doctor — inspect GPUs, AutoPlan, and backend status.

Run via CLI:
    python main.py doctor

Or via Python API:
    python tests/doctor_example.py
"""

from pathlib import Path
import sys
import json

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

import mymodel as mm
from mymodel.cluster import detect_gpus, auto_hardware_plan


def main() -> None:
    print("=== XDP-Forge Doctor ===\n")

    # --- GPU inspection ---
    gpus = detect_gpus()
    print("--- GPUs ---")
    if not gpus:
        print("No CUDA GPUs detected. CPU mode only (smoke tests).")
    for g in gpus:
        print(
            f"  cuda:{g['index']} | {g['name']} | "
            f"{g['free_vram_mb']}/{g['total_vram_mb']} MB | SM {g['compute_cap']}"
        )

    # --- Hardware plan ---
    hw = auto_hardware_plan()
    print("\n--- AutoPlan ---")
    print(f"  world_size   : {hw['world_size']}")
    print(f"  devices      : {hw['devices']}")
    print(f"  dtype        : {hw['dtype']}")
    print(f"  seq_len      : {hw['seq_len']}")
    print(f"  lora_r       : {hw['lora_r']}")
    print(f"  micro_bs     : {hw['micro_batch_size']}")
    print(f"  grad_accum   : {hw['grad_accum']}")
    print(f"  min_free_vram: {hw['min_free_vram_mb']} MB")
    print(f"  compute_cap  : {hw['compute_cap']}")

    # --- Backend status ---
    print("\n--- Backend ---")
    try:
        import mymodel as _mm
        print("  mymodel._backend: loaded OK")
    except Exception as exc:
        print(f"  mymodel._backend: FAILED — {exc}")
        print("  Fix: run  python main.py setup  (auto-builds Rust backend)")

    print("\nDone. Fix any FAILED items above before training.")


if __name__ == "__main__":
    main()

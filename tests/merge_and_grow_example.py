"""Example 6: Merge LoRA adapter and grow model layers.

After training, merge the LoRA adapter into the base model weights and
optionally append new identity-safe decoder layers for further training.

Identity-safe expansion: new q/k/v/o projections start near-zero so
residual x + 0 = x; new down_proj starts zero so MLP residual x + 0 = x.
This lets you grow a small trained model into a larger one safely.

Run via CLI:
    # Merge only
    python main.py merge --base models/base_model \
        --adapter runs/auto/best/adapter.safetensors --out models/merged

    # Merge + grow by 4 new layers
    python main.py merge --base models/base_model \
        --adapter runs/auto/best/adapter.safetensors --out models/merged_grown \
        --grow-layers 4

Or via Python API:
    python tests/merge_and_grow_example.py
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

import mymodel as mm


def main() -> None:
    print("=== XDP-Forge Merge & Grow Example ===\n")

    base_model = "models/base_model"
    adapter = "runs/advanced/best/adapter.safetensors"
    merged_out = "models/merged"
    grown_out = "models/merged_grown"

    # --- Step 1: Merge LoRA into base model ---
    print("[1/2] Merging LoRA adapter into base model...")
    mm.cli.cmd_merge(
        type(
            "Args",
            (),
            {
                "base": base_model,
                "adapter": adapter,
                "out": merged_out,
                "lora_r": 8,
                "lora_alpha": 16.0,
                "targets": "q_proj,k_proj,v_proj,o_proj",
                "grow_layers": 0,
            },
        )()
    )
    print(f"  Merged model -> {merged_out}/\n")

    # --- Step 2: Merge + grow by N new identity-safe layers ---
    print("[2/2] Merging + growing by 4 new layers...")
    mm.cli.cmd_merge(
        type(
            "Args",
            (),
            {
                "base": base_model,
                "adapter": adapter,
                "out": grown_out,
                "lora_r": 8,
                "lora_alpha": 16.0,
                "targets": "q_proj,k_proj,v_proj,o_proj",
                "grow_layers": 4,
            },
        )()
    )
    print(f"  Grown model  -> {grown_out}/\n")

    print("Next: continue training on the grown model:")
    print(f"  python main.py train --model {grown_out} --data data/train.bin --out runs/grown_training")


if __name__ == "__main__":
    main()

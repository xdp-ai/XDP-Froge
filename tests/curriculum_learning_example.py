"""Example 10: Curriculum learning — short-to-long sequence scheduling.

Starts training on short sequences (easy), then gradually increases
sequence length as loss improves. This stabilizes early training and
lets the model learn simple patterns before tackling long contexts.

Run via CLI:
    python main.py train --datasets data/clean.jsonl --out runs/curriculum \
        --curriculum --seq-len 128 --steps 2000

Then increase seq_len at a later run (auto-resume continues from checkpoint):
    python main.py train --datasets data/clean.jsonl --out runs/curriculum \
        --curriculum --seq-len 512 --steps 4000

Or via Python API:
    python tests/curriculum_learning_example.py
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

import mymodel as mm
from mymodel.cluster import auto_hardware_plan


def main() -> None:
    print("=== XDP-Forge Curriculum Learning Example ===\n")

    hw = auto_hardware_plan()

    # Phase 1: short sequences (easy patterns).
    print("[Phase 1] Short sequences (seq_len=128) — learn basic patterns.")
    telemetry_1 = mm.train(
        model_dir="models/base_model",
        data_path="data/train.bin",
        out_dir="runs/curriculum_phase1",
        steps=1000,
        seq_len=128,
        lr=1e-4,
        lora_r=hw["lora_r"],
        lora_alpha=16.0,
        save_every=200,
        gradient_checkpointing=True,
        flash_attention=hw["dtype"] == "bf16",
        curriculum=True,
    )
    print(f"  Phase 1 done: {telemetry_1}\n")

    # Phase 2: longer sequences (auto-resume from phase 1 checkpoint).
    print("[Phase 2] Longer sequences (seq_len=512) — long-context patterns.")
    telemetry_2 = mm.train(
        model_dir="models/base_model",
        data_path="data/train.bin",
        out_dir="runs/curriculum_phase2",
        steps=2000,
        seq_len=512,
        lr=5e-5,          # lower LR for fine-tuning on long contexts
        lora_r=hw["lora_r"],
        lora_alpha=16.0,
        save_every=200,
        gradient_checkpointing=True,
        flash_attention=hw["dtype"] == "bf16",
        curriculum=True,
    )
    print(f"  Phase 2 done: {telemetry_2}\n")

    print("Curriculum complete. Best adapter:")
    print("  runs/curriculum_phase2/best/adapter.safetensors")


if __name__ == "__main__":
    main()

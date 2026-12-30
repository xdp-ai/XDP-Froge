"""Example 9: Python API — direct programmatic usage.

Shows how to use mymodel as a library without the CLI:

  - mm.train(...)         — supervised fine-tuning with LoRA
  - mm.cli.cmd_merge(...) — merge adapter into full model
  - mm.cluster.auto_hardware_plan() — hardware-aware config
  - mm.clean_jsonl(...)   — clean data before training

Run:
    python tests/python_api_example.py
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

import mymodel as mm
from mymodel.cluster import auto_hardware_plan, detect_gpus
from mymodel.data_clean import clean_jsonl


def main() -> None:
    print("=== XDP-Forge Python API Example ===\n")

    # 1. Detect hardware and get an automatic plan.
    gpus = detect_gpus()
    hw = auto_hardware_plan()
    print(f"Hardware: {len(gpus)} GPU(s), dtype={hw['dtype']}, "
          f"seq_len={hw['seq_len']}, lora_r={hw['lora_r']}")

    # 2. (Optional) Clean raw JSONL data before training.
    #    clean_jsonl returns stats and writes clean JSONL.
    # stats = clean_jsonl("data/raw.jsonl", "data/clean.jsonl", text_key="text")
    # print(f"Cleaned: {stats.kept_rows}/{stats.raw_rows} rows kept")

    # 3. Train directly via the Python API.
    telemetry = mm.train(
        model_dir="models/base_model",
        data_path="data/train.bin",
        out_dir="runs/api_example",
        steps=None,
        seq_len=hw["seq_len"],
        lr=1e-4,
        lora_r=hw["lora_r"],
        lora_alpha=16.0,
        save_every=100,
        gradient_checkpointing=True,
        flash_attention=hw["dtype"] == "bf16",
        gradient_clip=1.0,
        label_smoothing=0.1,
        swa=True,
        fp8=False,
        world_size=hw["world_size"],
    )
    print(f"\nTraining telemetry: {telemetry}")

    # 4. Merge LoRA into a standalone full model.
    mm.cli.cmd_merge(
        type(
            "Args",
            (),
            {
                "base": "models/base_model",
                "adapter": "runs/api_example/best/adapter.safetensors",
                "out": "models/merged_api",
                "lora_r": hw["lora_r"],
                "lora_alpha": 16.0,
                "targets": "q_proj,k_proj,v_proj,o_proj",
                "grow_layers": 0,
            },
        )()
    )
    print("\nMerged full model -> models/merged_api/")

    # 5. Generate a report.
    summary = mm.reports.generate_summary()
    print(f"\nReport -> {summary}")


if __name__ == "__main__":
    main()

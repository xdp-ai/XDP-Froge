"""Run all XDP-Forge examples in order.

This is a convenience script that executes each example file sequentially.
Use it to verify the full pipeline end-to-end on your machine.

Run:
    python tests/run_all_examples.py

Note: Examples that actually train models will skip if required files
(models/base_model, data/train.bin) don't exist — they print a skip
message instead of failing.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

EXAMPLES = [
    "setup_example.py",
    "clean_data_example.py",
    "train_single_gpu.py",
    "train_multi_gpu.py",
    "train_advanced_features.py",
    "merge_and_grow_example.py",
    "doctor_example.py",
    "report_example.py",
    "python_api_example.py",
    "curriculum_learning_example.py",
]


def main() -> None:
    tests_dir = Path(__file__).resolve().parent
    print("=== XDP-Forge: Running all examples ===\n")

    for name in EXAMPLES:
        path = tests_dir / name
        print(f"{'=' * 60}")
        print(f"Running: {name}")
        print(f"{'=' * 60}")
        result = subprocess.run([sys.executable, str(path)], capture_output=True, text=True)
        # Print stdout (examples print their own progress).
        if result.stdout:
            print(result.stdout)
        if result.returncode != 0:
            print(f"[SKIP/FAIL] {name} exited with code {result.returncode}")
            if result.stderr:
                print(result.stderr[-2000:])  # tail of stderr
        else:
            print(f"[OK] {name}\n")

    print(f"{'=' * 60}")
    print("All examples finished.")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()

"""Example 8: Report — generate XDP-REPORT summary.

Shows training telemetry, best checkpoint, hardware used, and feature flags.

Run via CLI:
    python main.py report

Or via Python API:
    python tests/report_example.py
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

import mymodel as mm


def main() -> None:
    print("=== XDP-Forge Report Example ===\n")

    # Generate and print the XDP-REPORT summary.
    # This reads telemetry.jsonl, checkpoints, and config from the last run.
    summary_path = mm.reports.generate_summary()
    print(f"Report saved -> {summary_path}")

    # Also print via CLI-style command.
    mm.cli.cmd_report(type("Args", (), {})())


if __name__ == "__main__":
    main()

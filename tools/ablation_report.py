#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tools/ablation_report.py: compares the three configurations on the SAME frozen data.

  A. base      : the untouched base model                 (eval only)
  B. lora      : LoRA only                             (--brain-every 0)
  C. lora+brain: LoRA + BrainFilterStack               (--brain-every N, built with BRAIN=1)

Each configuration writes one eval JSON with eval_baseline.py (--label base|lora|lora_brain). This script
prints a table and states which difference is larger than the noise. With a single seed, a difference
smaller than --noise is reported as "not distinguishable", not as a win.

  python tools/ablation_report.py --eval runs/ablation/base.json runs/ablation/lora.json runs/ablation/lora_brain.json
"""
import argparse
import json
import math
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", nargs="+", required=True, help="one eval_baseline JSON per configuration")
    ap.add_argument("--noise", type=float, default=0.02, help="differences below this are not meaningful")
    a = ap.parse_args()

    rows = []
    for path in a.eval:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        for label, v in data.items():
            if isinstance(v, dict) and "task_loss" in v:
                rows.append((Path(path).stem, label, v["task_loss"], v["general_loss"]))
    if not rows:
        raise SystemExit("no eval entries found")

    print(f"{'config':<14}{'task_loss':>12}{'general_loss':>15}")
    for name, _, t, g in rows:
        print(f"{name:<14}{t:>12.4f}{g:>15.4f}")

    base = next((r for r in rows if r[0] == "base" or r[1] == "base"), None)
    if base is None:
        print("\n(no base row: differences cannot be computed)")
        return
    print()
    for name, _, t, g in rows:
        if base is not None and (name, _) != (base[0], base[1]):
            dt, dg = base[2] - t, g - base[3]
            if not (math.isfinite(dt) and math.isfinite(dg)):
                verdict = "non-finite: investigate"
            else:
                gain = "task gain " + ("significant" if dt > a.noise else "not distinguishable")
                forget = "forgetting " + ("significant" if dg > a.noise else "not distinguishable")
                verdict = f"{gain}; {forget}"
            print(f"{name:<14} vs base: task {dt:+.4f} | general {-dg:+.4f} -> {verdict}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Acceptance gate. Still used by the notebook (promotion after merge).

pipeline/promote.py: acceptance gate for LoRA-merged models.

The `latest` pointer moves ONLY when the candidate passes the gate. Otherwise the previous
pointer stays and the process exits with code 2, so a bad run cannot become the default.

Rules (all from runs/eval.json, produced by eval_baseline.py):
  * bootstrap is refused unless --allow-bootstrap (no previous `latest`)
  * task_gain must be finite and >= --min-task-gain
  * forgetting must be finite and <= --max-forgetting
  * rollback: if the CURRENT latest is now worse than --rollback-tol on general text,
    it is rolled back to the previous entry in history.

  python pipeline/promote.py --eval runs/eval.json --candidate models/merged \
      --latest runs/latest.json
"""
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path


def sha256_file(path, limit_mb=None):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(path, default):
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default


def finite(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--latest", default="runs/latest.json")
    ap.add_argument("--max-forgetting", type=float, default=0.02)
    ap.add_argument("--min-task-gain", type=float, default=0.01)
    ap.add_argument("--rollback-tol", type=float, default=0.10)
    ap.add_argument("--allow-bootstrap", action="store_true")
    a = ap.parse_args()

    ev = load(a.eval, {})
    cmp_ = ev.get("comparison", {})
    gain, forget = cmp_.get("task_gain"), cmp_.get("forgetting")
    state = load(a.latest, {"current": None, "history": []})
    cand = Path(a.candidate) / "model.safetensors"

    # 1) rollback: re-measure of the CURRENT model (eval_baseline.py --label current) drifted
    #    past the tolerance on general text -> move the pointer back to the previous entry.
    cur = state.get("current")
    if cur and state.get("history") and isinstance(ev.get("current"), dict):
        base = ev.get("base", {}).get("general_loss")
        now = ev["current"].get("general_loss")
        if finite(base) and finite(now) and (now - base) > a.rollback_tol:
            state.setdefault("rolled_back", []).append(cur)   # keep the bad entry for inspection
            state["current"] = state["history"].pop()          # previous good entry becomes current
            Path(a.latest).write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"ROLLED BACK: general drift {now - base:+.4f} > tol {a.rollback_tol} -> {state['current']['model']}")
            sys.exit(3)
        if not finite(now) and ev["current"] is not None:
            print("WARNING: current model general_loss is NaN/Inf; treat as failed and investigate.")

    # 2) gate the candidate
    reasons = []
    if not cand.exists():
        reasons.append(f"candidate weights missing: {cand}")
    if not finite(gain):
        reasons.append("task_gain is not finite (run eval_baseline.py after training)")
    elif gain < a.min_task_gain:
        reasons.append(f"task_gain {gain:+.4f} < min {a.min_task_gain}")
    if not finite(forget):
        reasons.append("forgetting is not finite")
    elif forget > a.max_forgetting:
        reasons.append(f"forgetting {forget:+.4f} > max {a.max_forgetting}")
    if state["current"] is None and not a.allow_bootstrap:
        reasons.append("bootstrap refused: no previous latest (pass --allow-bootstrap to override)")

    if reasons:
        print("REJECTED:", *reasons, sep="\n  - ")
        print(f"latest stays: {cur['model'] if cur else None}")
        sys.exit(2)

    entry = {
        "model": a.candidate,
        "sha256": sha256_file(cand),
        "task_gain": gain,
        "forgetting_at_promotion": forget,
        "promoted_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    if cur:
        state["history"].append(cur)
    state["current"] = entry
    Path(a.latest).parent.mkdir(parents=True, exist_ok=True)
    Path(a.latest).write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    print("PROMOTED:", a.candidate, f"| task_gain={gain:+.4f} forgetting={forget:+.4f}")


if __name__ == "__main__":
    main()

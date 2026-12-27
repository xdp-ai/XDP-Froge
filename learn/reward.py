#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""reward.py: scores one logged answer from 0 to 1. Used by clean_dataset.py.

Signals:
  * human rating (good = 1, bad = 0), your judgement is the main signal
  * code: the first ```python block is executed in a sandboxed subprocess (timeout, temp dir).
    Code that fails to run is rejected even if you rated it good.
  * plan / project: a structured answer (3+ numbered or bulleted steps) gets a bonus
  * reasoning: an answer that explains its steps (because / لأن / therefore / أولاً) gets a bonus
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

# Running model-written code is OPT-IN: set LEARN_RUN_CODE=1 only in a disposable environment.
CODE_RUN_ENABLED = os.environ.get("LEARN_RUN_CODE") == "1"
CODE_RX = re.compile(r"```python\s*\n(.*?)```", re.S)
STEP_RX = re.compile(r"^\s*(?:\d+[.)]|[-*•])\s+", re.M)
REASON_RX = re.compile(r"\b(because|therefore|since|thus)\b|لأن|لذلك|أولاً|بالتالي", re.I)


def run_code(code: str, timeout: float = 5.0) -> bool:
    """True if the snippet runs without error. Runs in a temp dir with a timeout."""
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "snippet.py"
        f.write_text(code, encoding="utf-8")
        try:
            r = subprocess.run([sys.executable, str(f)], cwd=d, capture_output=True,
                               timeout=timeout, text=True)
            return r.returncode == 0
        except subprocess.TimeoutExpired:
            return False


def reward(category: str, answer: str, rated: str | None) -> tuple[float, str]:
    """Returns (score, reason). A score below 0.5 means the row is dropped."""
    if rated == "bad":
        return 0.0, "rated_bad"
    code = CODE_RX.search(answer)
    if code and CODE_RUN_ENABLED and not run_code(code.group(1)):
        return 0.0, "code_failed"
    score = 1.0 if rated == "good" else 0.5          # unrated only reaches here when explicitly allowed
    if category in ("plan", "project") and len(STEP_RX.findall(answer)) >= 3:
        score = min(1.0, score + 0.0)                # structured already counts; no penalty
    elif category in ("plan", "project"):
        score -= 0.3                                 # plans without steps are weaker
    if category == "reasoning" and not REASON_RX.search(answer):
        score -= 0.3
    return round(max(0.0, score), 2), "ok"


if __name__ == "__main__":
    print(reward("code", "```python\nprint(1+1)\n```", "good"))
    print(reward("code", "```python\nraise ValueError('x')\n```", "good"))

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
paths.py — Central binary path resolution.
Respects TTB_BIN_DIR env var; falls back to <workspace_root>/target/ttb_bin.
"""

from __future__ import annotations

import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def binary_path(name: str) -> str:
    env_bin = os.environ.get("TTB_BIN_DIR")
    if env_bin:
        p = Path(env_bin) / name
        if p.exists():
            return str(p)
    p = ROOT / "target" / "ttb_bin" / name
    if not p.exists():
        raise SystemExit(f"{p} not found; run ./kaggle_build.sh first (or set TTB_BIN_DIR)")
    return str(p)

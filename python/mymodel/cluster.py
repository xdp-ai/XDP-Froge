"""Thin Python wrapper for Rust `AutoCluster` / `AutoPlan`."""

import json
from . import _backend as _C


def detect_gpus():
    return json.loads(_C.detect_gpus_json())


def auto_plan(seq_len: int = 512, target_tokens_per_step: int = 4096):
    return json.loads(_C.auto_plan_json(seq_len, target_tokens_per_step))

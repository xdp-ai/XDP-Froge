"""Thin Python wrapper for Rust automated RL (`RewardEngine` + `GRPO`)."""

import json
from . import _backend as _C


def score_response(response: str, expected: str = None) -> dict:
    """Score a model response automatically using Rust `RewardEngine`."""
    return json.loads(_C.score_response_json(response, expected))


def compute_advantages(rewards, eps: float = 1e-6):
    """Compute normalized GRPO group advantages from a list of reward scores."""
    return list(_C.grpo_advantages(list(rewards), eps))

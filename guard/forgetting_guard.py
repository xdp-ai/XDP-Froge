#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""forgetting_guard.py: anti-forgetting controls for multi-modality training and layer merging.

Three pieces, all deterministic and unit-tested without a GPU:

1) ReplayPlanner: every batch keeps a minimum share for each OLD modality, so no modality
   is starved while a new one trains. Share per modality is a plan, not a guess.

2) choose_merge_scale: a LoRA delta is merged at scale s in [0, 1]. Instead of always
   merging at 1.0, pick the largest s that improves the task while keeping forgetting
   within budget. s is measured, never assumed.

3) reservoir: a uniform sample of past training examples per modality (replay memory).

GPU-free: the evaluation function is passed in, so the same logic runs on real models later.
"""
from __future__ import annotations

import random
from typing import Callable, Dict, List, Sequence, Tuple


class ReplayPlanner:
    """Splits a batch of size `batch` between the current modality and old ones.

    min_old_share: minimum fraction reserved for EACH old modality (e.g. 0.10 = 10%).
    The current modality gets whatever remains, and never less than min_current_share.
    """

    def __init__(self, modalities: Sequence[str], min_old_share: float = 0.10, min_current_share: float = 0.5):
        self.modalities = list(modalities)
        self.min_old_share = min_old_share
        self.min_current_share = min_current_share

    def plan(self, current: str, batch: int, old: Sequence[str]) -> Dict[str, int]:
        if current not in self.modalities:
            raise ValueError(f"unknown modality {current!r}")
        old = [m for m in old if m != current]
        reserved = {m: max(1, int(round(self.min_old_share * batch))) for m in old}
        budget = batch - sum(reserved.values())
        cur = max(int(round(self.min_current_share * batch)), budget)
        if cur + sum(reserved.values()) > batch:
            # too many old modalities for this batch: give every old one one row, current the rest
            reserved = {m: 1 for m in old}
            cur = batch - len(old)
        if cur < 1:
            raise ValueError("batch too small for the requested replay plan")
        plan = {current: cur, **reserved}
        assert sum(plan.values()) == batch, plan
        return plan


def choose_merge_scale(
    evaluate: Callable[[float], Tuple[float, float]],
    base_task: float,
    base_general: float,
    max_forgetting: float = 0.02,
    min_gain: float = 0.01,
    grid: Sequence[float] = (0.25, 0.5, 0.75, 1.0),
) -> Dict[str, float]:
    """evaluate(s) -> (task_loss, general_loss) for the model merged at scale s.

    Returns the largest scale that satisfies both limits, or 0.0 (do not merge) if none does.
    Gains and forgetting are relative, matching promote.py.
    """
    best = {"scale": 0.0, "task_gain": 0.0, "forgetting": 0.0, "accepted": False}
    for s in sorted(grid):
        task, general = evaluate(s)
        gain = (base_task - task) / base_task
        forgetting = (general - base_general) / base_general
        if gain >= min_gain and forgetting <= max_forgetting and s >= best["scale"]:
            best = {"scale": s, "task_gain": round(gain, 6), "forgetting": round(forgetting, 6), "accepted": True}
    return best


class Reservoir:
    """Uniform replay memory per modality (Algorithm R). Keeps `cap` examples."""

    def __init__(self, cap: int = 1000, seed: int = 0):
        self.cap = cap
        self.rng = random.Random(seed)
        self.items: Dict[str, List] = {}
        self.seen: Dict[str, int] = {}

    def add(self, modality: str, example) -> None:
        n = self.seen.get(modality, 0)
        store = self.items.setdefault(modality, [])
        if len(store) < self.cap:
            store.append(example)
        else:
            j = self.rng.randint(0, n)
            if j < self.cap:
                store[j] = example
        self.seen[modality] = n + 1

    def sample(self, modality: str, k: int) -> List:
        store = self.items.get(modality, [])
        return self.rng.sample(store, min(k, len(store)))


if __name__ == "__main__":
    p = ReplayPlanner(["text", "image", "code"])
    print("plan:", p.plan("image", 8, ["text", "code"]))
    fake = lambda s: (2.0 - 0.4 * s, 2.0 + 0.1 * s * s)
    print("scale:", choose_merge_scale(fake, base_task=2.0, base_general=2.0))

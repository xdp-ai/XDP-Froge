"""Optimizer and scheduler helpers backed by Rust (`mymodel._C`)."""

from . import _backend as _C


class CosineScheduler:
    def __init__(self, peak_lr: float, min_lr: float, warmup_steps: int, total_steps: int):
        self._inner = _C.CosineScheduler(peak_lr, min_lr, warmup_steps, total_steps)

    def lr_at(self, step: int) -> float:
        return self._inner.lr_at(step)

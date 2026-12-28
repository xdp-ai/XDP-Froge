"""MyModel — PyTorch-like Python frontend backed by Rust (PyO3 + Candle)."""

from .system_log import install as _install_system_logging

_install_system_logging()

from ._autobuild import ensure_backend

ensure_backend()

from .tensor import Tensor, zeros, ones, randn, tensor, cross_entropy
from .models import AutoModel, supported_model_types
from .optim import CosineScheduler
from .cluster import detect_gpus, auto_plan
from .trainer import train
from . import nn, optim, trainer, cluster, rl, vision, reports

__all__ = [
    "Tensor",
    "zeros",
    "ones",
    "randn",
    "tensor",
    "cross_entropy",
    "AutoModel",
    "supported_model_types",
    "CosineScheduler",
    "detect_gpus",
    "auto_plan",
    "train",
    "nn",
    "optim",
    "trainer",
    "cluster",
    "rl",
    "vision",
    "reports",
]

"""Direct Preference Optimization (DPO) math utilities (no external reward model required)."""

import math


def dpo_loss_scalar(
    logp_chosen: float,
    logp_rejected: float,
    ref_logp_chosen: float,
    ref_logp_rejected: float,
    beta: float = 0.1,
) -> float:
    """Compute the standard DPO loss for a single `(chosen, rejected)` pair.

    L_DPO = -log(sigmoid(beta * ((logp_w - ref_w) - (logp_l - ref_l))))
    Uses numerically stable `log1p(exp(-x))` formulation.
    """
    if beta <= 0.0:
        raise ValueError(f"beta must be > 0, got {beta}")
    chosen_ratio = logp_chosen - ref_logp_chosen
    rejected_ratio = logp_rejected - ref_logp_rejected
    margin = beta * (chosen_ratio - rejected_ratio)
    if margin >= 0.0:
        return math.log1p(math.exp(-margin))
    return -margin + math.log1p(math.exp(margin))

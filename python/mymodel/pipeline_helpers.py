"""High-level training pipeline helpers connecting SFT masking, DPO, multimodal manifests, and release gating."""

import array
import json
from pathlib import Path
from typing import Iterable, List, Mapping, Sequence, Tuple

from .dpo import dpo_loss_scalar
from .multimodal import scan_multimodal_dir
from .sft_mask import build_sft_loss_mask


def build_masked_shard(
    examples: Sequence[Tuple[Sequence[int], Sequence[int]]],
    max_seq_len: int,
    out_dir: str | Path,
    name: str = "train",
    pad_token_id: int = 0,
) -> Tuple[Path, Path, int]:
    """Write paired `tokens` (`u32_le`) and `mask` (`f32_le`) shards for masked SFT training.

    Returns `(tokens_path, mask_path, active_token_count)`.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tok_arr = array.array("I")
    mask_arr = array.array("f")
    active = 0

    for prompt_ids, response_ids in examples:
        ids, mask = build_sft_loss_mask(prompt_ids, response_ids, max_seq_len, pad_token_id)
        tok_arr.extend(ids)
        mask_arr.extend(mask)
        active += sum(1 for m in mask if m > 0.0)

    tok_path = out / f"{name}.bin"
    mask_path = out / f"{name}.mask.bin"
    with tok_path.open("wb") as f:
        tok_arr.tofile(f)
    with mask_path.open("wb") as f:
        mask_arr.tofile(f)
    return tok_path, mask_path, active


def evaluate_dpo_batch(
    pairs: Iterable[Mapping[str, float]],
    beta: float = 0.1,
) -> dict:
    """Compute mean DPO loss and preference accuracy for a batch of logprob dicts.

    Each dict must contain: `logp_chosen`, `logp_rejected`, `ref_logp_chosen`, `ref_logp_rejected`.
    """
    losses: List[float] = []
    wins = 0
    for p in pairs:
        lc, lr = p["logp_chosen"], p["logp_rejected"]
        rc, rr = p["ref_logp_chosen"], p["ref_logp_rejected"]
        losses.append(dpo_loss_scalar(lc, lr, rc, rr, beta=beta))
        if (lc - rc) > (lr - rr):
            wins += 1
    if not losses:
        raise ValueError("pairs must be non-empty")
    return {
        "count": len(losses),
        "mean_loss": sum(losses) / len(losses),
        "accuracy": wins / len(losses),
    }


def prepare_multimodal_manifest(
    directory: str | Path,
    out_jsonl: str | Path,
) -> Tuple[Path, dict]:
    """Scan a directory and write a unified JSONL manifest grouped by detected modality."""
    grouped = scan_multimodal_dir(directory)
    out = Path(out_jsonl)
    out.parent.mkdir(parents=True, exist_ok=True)
    counts = {}
    with out.open("w", encoding="utf-8") as f:
        for modality, paths in sorted(grouped.items()):
            counts[modality] = len(paths)
            for p in paths:
                f.write(json.dumps({"modality": modality, "path": p}, ensure_ascii=False) + "\n")
    return out, counts


def release_gate(
    base_val_loss: float,
    merged_val_loss: float,
    min_improvement: float = 0.0,
) -> dict:
    """Decide whether a merged model passes the quality gate for export / upload."""
    improvement = base_val_loss - merged_val_loss
    passed = improvement >= min_improvement
    return {
        "passed": passed,
        "base_val_loss": base_val_loss,
        "merged_val_loss": merged_val_loss,
        "improvement": improvement,
        "min_improvement": min_improvement,
    }

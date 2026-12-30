"""Utilities for building SFT per-token loss masks (`1.0` = assistant response, `0.0` = prompt/pad)."""

from typing import List, Sequence, Tuple


def build_sft_loss_mask(
    prompt_ids: Sequence[int],
    response_ids: Sequence[int],
    max_seq_len: int,
    pad_token_id: int = 0,
) -> Tuple[List[int], List[float]]:
    """Combine `prompt_ids` + `response_ids` and return `(input_ids, loss_mask)`.

    - Prompt and padding tokens receive mask `0.0` (ignored in loss).
    - Response tokens receive mask `1.0` (included in loss).
    - Output lists are truncated or padded to exactly `max_seq_len`.
    """
    if max_seq_len <= 0:
        raise ValueError(f"max_seq_len must be > 0, got {max_seq_len}")

    ids: List[int] = list(prompt_ids) + list(response_ids)
    mask: List[float] = [0.0] * len(prompt_ids) + [1.0] * len(response_ids)

    if len(ids) > max_seq_len:
        ids = ids[:max_seq_len]
        mask = mask[:max_seq_len]
    elif len(ids) < max_seq_len:
        pad_n = max_seq_len - len(ids)
        ids.extend([pad_token_id] * pad_n)
        mask.extend([0.0] * pad_n)

    return ids, mask

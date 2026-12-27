import math


def choose_seq_len(free_vram_gb, max_seq_len):
    cap = 256 if free_vram_gb < 12 else 512 if free_vram_gb < 20 else 1024
    return max(64, min(cap, max_seq_len))


def choose_grad_accum(seq_len, batch=1, target_tokens_per_step=8192):
    return max(1, min(64, math.ceil(target_tokens_per_step / (seq_len * batch))))


def choose_steps(train_tokens, seq_len, grad_accum, cap=2000):
    micro = max(1, train_tokens // seq_len)
    return max(20, min(cap, micro // grad_accum))

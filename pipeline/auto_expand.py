"""Token-budget driven layer expansion. Deterministic: same inputs always give the same decision.

Heuristic: growth is allowed only when the data is dense relative to the model's parameters
(tokens per parameter). Each added layer is bounded by free VRAM. Unsupported layouts never grow.
"""
MIN_TOKENS = 10_000_000
MAX_ADD = 4
SAFETY_GB = 2.0


def decide(token_count, layers, hidden, free_vram_gb, layout_ok, bytes_per_param=16):
    block_params = 12 * hidden * hidden                    # attention + MLP block, approximate
    params = layers * block_params
    tpp = token_count / params if params else 0.0
    per_layer_gb = block_params * bytes_per_param / 1e9
    inputs = {"token_count": token_count, "layers": layers, "hidden": hidden,
              "free_vram_gb": round(free_vram_gb, 3), "layout_ok": bool(layout_ok),
              "tokens_per_param": round(tpp, 4), "per_layer_gb": round(per_layer_gb, 4)}
    formula = "want = 0 if tpp<20 | 1 if tpp<40 | 2 if tpp<80 | 4; add = min(want, MAX_ADD, floor((free-SAFETY)/per_layer))"
    if not layout_ok:
        return {"add": 0, "reason": "unsupported layout", "inputs": inputs, "formula": formula}
    if token_count < MIN_TOKENS:
        return {"add": 0, "reason": f"below {MIN_TOKENS} tokens", "inputs": inputs, "formula": formula}
    want = 0 if tpp < 20 else 1 if tpp < 40 else 2 if tpp < 80 else 4
    by_vram = int((free_vram_gb - SAFETY_GB) // per_layer_gb) if per_layer_gb > 0 else 0
    add = max(0, min(want, MAX_ADD, by_vram))
    reason = f"want {want}, vram allows {max(by_vram, 0)}"
    return {"add": add, "reason": reason, "inputs": inputs, "formula": formula}

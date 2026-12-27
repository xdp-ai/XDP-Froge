import array, json, random
from pathlib import Path


def normalize_record(row):
    """Return ('messages', [...]) or ('text', str). Raises on unknown layouts (no silent guessing)."""
    if "messages" in row:
        msgs = row["messages"]
        if not isinstance(msgs, list) or not msgs or not all(isinstance(m, dict) and "role" in m and "content" in m for m in msgs):
            raise ValueError("messages must be a non-empty list of {role, content}")
        return "messages", msgs
    if "prompt" in row and "response" in row:
        return "messages", [{"role": "user", "content": row["prompt"]}, {"role": "assistant", "content": row["response"]}]
    if "text" in row:
        return "text", row["text"]
    raise ValueError(f"unknown row layout: keys={sorted(row)}")


def read_rows(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def count_tokens(path, tokenizer=None):
    p = Path(path)
    if p.suffix == ".bin":
        return p.stat().st_size // 4, "exact (u32 shard)"
    total, exact = 0, tokenizer is not None
    for row in read_rows(path):
        kind, val = normalize_record(row)
        text = val if kind == "text" else "\n".join(m["content"] for m in val)
        total += len(tokenizer(text, add_special_tokens=False).input_ids) if exact else max(1, len(text) // 4)
    return total, "exact (tokenizer)" if exact else "estimate (chars/4)"


def split_jsonl(path, out_dir, val_fraction=0.02, seed=0):
    rows = read_rows(path)
    rng = random.Random(seed)
    idx = list(range(len(rows)))
    rng.shuffle(idx)
    n_val = max(1, int(len(rows) * val_fraction)) if len(rows) >= 50 else 0
    val_idx = set(idx[:n_val])
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tr, va = out / "train.jsonl", out / "val.jsonl"
    tr.write_text("".join(json.dumps(rows[i], ensure_ascii=False) + "\n" for i in range(len(rows)) if i not in val_idx), encoding="utf-8")
    va.write_text("".join(json.dumps(rows[i], ensure_ascii=False) + "\n" for i in sorted(val_idx)), encoding="utf-8")
    return str(tr), (str(va) if n_val else None)


def write_u32(path, ids):
    arr = array.array("I", ids)
    Path(path).write_bytes(arr.tobytes())

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build chat-format training shards directly from Hugging Face datasets.

Reads the datasets' real columns (no intermediate converted files):
  * conversations-style rows: {"conversations": [{"from": "human"|"gpt", "value": ...}, ...]}
  * alpaca-style rows:        {"instruction": ..., "input": ..., "output": ...}

Each example becomes ChatML (multi-turn kept):
  rendered by the tokenizer's chat template (apply_chat_template)

Outputs (u32 little-endian token ids, 4 bytes each, same as train_gpu.sh expects):
  <out>/train_shard_000.bin, <out>/val_tokens.bin, <out>/val.jsonl, <out>/chat_report.json

  python3 pipeline/prepare_chat.py --tokenizer models/active/base --out data/chat \
      --datasets FreedomIntelligence/alpaca-gpt4-arabic FreedomIntelligence/evol-instruct-arabic \
                 iamtarun/python_code_instructions_18k_alpaca --max-rows 50000 --max-tokens 6000000
"""
import argparse, ast, json, os, random, sys, array
from pathlib import Path

from chat_format import render as render_chat
MAX_CHARS = 8000


def _turns(row):
    """Return a list of (role, text) or None when the row has no known layout."""
    conv = row.get("conversations")
    if conv is not None:
        if isinstance(conv, str):
            try:
                conv = ast.literal_eval(conv)
            except (ValueError, SyntaxError):
                return None
        out = []
        for t in conv or []:
            if not isinstance(t, dict):
                return None
            who = (t.get("from") or t.get("role") or "").lower()
            val = (t.get("value") or t.get("content") or "").strip()
            if who in ("human", "user"):
                out.append(("user", val))
            elif who in ("gpt", "assistant", "bot"):
                out.append(("assistant", val))
        return out or None
    instr = (row.get("instruction") or "").strip()
    inp = (row.get("input") or "").strip()
    outp = (row.get("output") or "").strip()
    if instr and outp:
        user = f"{instr}\n\n{inp}" if inp else instr
        return [("user", user), ("assistant", outp)]
    return None


def render(turns, tok=None):
    """Chat text through the tokenizer's own template (no hardcoded special tokens)."""
    if not turns or turns[-1][0] != "assistant":
        return None, "bad_turn_order"
    for i, (role, val) in enumerate(turns):
        if not val:
            return None, "empty_turn"
        if role != ("user" if i % 2 == 0 else "assistant"):
            return None, "bad_turn_order"
    text = render_chat(tok, [{"role": r, "content": v} for r, v in turns])
    if len(text) > MAX_CHARS:
        return None, "too_long"
    if len(text) < 30:
        return None, "too_short"
    return text, None


def write_u32(path, ids):
    arr = array.array("I", ids)
    if sys.byteorder == "big":
        arr.byteswap()
    with open(path, "wb") as f:
        arr.tofile(f)


def load_rows(name, max_rows, token):
    from datasets import load_dataset
    ds = load_dataset(name, split="train", streaming=True, token=token)
    for i, row in enumerate(ds):
        if i >= max_rows:
            break
        yield row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", required=True, help="Hugging Face dataset ids")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-rows", type=int, default=50000, help="rows read per dataset")
    ap.add_argument("--max-tokens", type=int, default=6_000_000)
    ap.add_argument("--val-fraction", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    eos = tok.eos_token_id
    token = os.environ.get("HF_TOKEN") or None

    examples, reasons, per_ds = [], {}, {}
    for name in a.datasets:
        kept = seen = 0
        try:
            for row in load_rows(name, a.max_rows, token):
                seen += 1
                turns = _turns(row)
                if turns is None:
                    reasons["unknown_layout"] = reasons.get("unknown_layout", 0) + 1
                    continue
                text, why = render(turns, tok)
                if text is None:
                    reasons[why] = reasons.get(why, 0) + 1
                    continue
                examples.append(text)
                kept += 1
        except Exception as e:  # a dataset that cannot load must not stop the others
            print(f"[SKIP] {name}: {type(e).__name__}: {str(e)[:200]}", file=sys.stderr)
            per_ds[name] = f"skipped: {type(e).__name__}"
            continue
        per_ds[name] = {"read": seen, "kept": kept}
        print(f"[OK] {name}: read {seen}, kept {kept}")

    if not examples:
        sys.exit("no usable examples from any dataset; see [SKIP] lines above")

    random.Random(a.seed).shuffle(examples)
    n_val = max(1, int(len(examples) * a.val_fraction))
    val_ex, train_ex = examples[:n_val], examples[n_val:]

    def encode(texts, cap):
        ids = []
        for t in texts:
            piece = tok(t, add_special_tokens=False).input_ids + [eos]
            if len(ids) + len(piece) > cap:
                break
            ids.extend(piece)
        return ids

    train_ids = encode(train_ex, a.max_tokens)
    val_ids = encode(val_ex, max(1, a.max_tokens // 50))
    if len(train_ids) < 10_000:
        sys.exit(f"too few training tokens ({len(train_ids)}); add datasets or raise --max-rows")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    write_u32(out / "train_shard_000.bin", train_ids)
    write_u32(out / "val_tokens.bin", val_ids)
    with open(out / "val.jsonl", "w", encoding="utf-8") as f:
        for t in val_ex:
            f.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")
    report = {"datasets": per_ds, "skipped_rows": reasons,
              "examples": len(examples), "train_examples": len(train_ex), "val_examples": len(val_ex),
              "train_tokens": len(train_ids), "val_tokens": len(val_ids)}
    (out / "chat_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

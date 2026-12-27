#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""make_replay_bank.py: builds the general-text replay bank the Rust trainer mixes into batches.

Writes <out> in the exact format of crates/llm_core/src/replay.rs:
  u32 LE rows, u32 LE width, then rows*width u32 LE token ids. width = seq_len + 1.
Called automatically by train_gpu.sh when GENERAL_JSONL exists and REPLAY_RATIO > 0.
"""
from __future__ import annotations

import argparse
import array
import json
import random
import sys
from pathlib import Path


def build_windows(texts, encode, eos, width, cap, seed=0):
    """Tokenize texts (each followed by eos), cut into non-overlapping windows, keep <= cap (reservoir)."""
    flat = []
    for t in texts:
        flat.extend(encode(t))
        flat.append(eos)
    n = len(flat) // width
    rng = random.Random(seed)
    if n <= cap:
        idx = range(n)
    else:
        idx = sorted(rng.sample(range(n), cap))
    return [flat[i * width:(i + 1) * width] for i in idx]


def write_bank(path, rows, width):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = array.array("I", [t for r in rows for t in r])
    head = array.array("I", [len(rows), width])
    if sys.byteorder == "big":
        head.byteswap(); data.byteswap()
    tmp = path.with_suffix(".bin.tmp")
    with open(tmp, "wb") as f:
        head.tofile(f); data.tofile(f)
    tmp.replace(path)


def read_bank(path):
    """Reader used by tests: returns (rows, width)."""
    raw = Path(path).read_bytes()
    rows, width = int.from_bytes(raw[0:4], "little"), int.from_bytes(raw[4:8], "little")
    assert len(raw) == 8 + rows * width * 4, "size mismatch"
    body = array.array("I"); body.frombytes(raw[8:])
    return [list(body[i * width:(i + 1) * width]) for i in range(rows)], width


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cap", type=int, default=4096)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    eos = tok.convert_tokens_to_ids("<|endoftext|>")
    texts = [json.loads(l)["text"] for l in Path(a.jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    width = a.seq_len + 1
    rows = build_windows(texts, lambda t: tok(t, add_special_tokens=False).input_ids, eos, width, a.cap)
    if not rows:
        sys.exit("replay bank empty: general text too short for seq_len")
    write_bank(a.out, rows, width)
    print(f"replay bank: {len(rows)} windows of width {width} -> {a.out}")


if __name__ == "__main__":
    main()

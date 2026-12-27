#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tokenize_learn.py: turns data/learn/{train,val}.jsonl into the u32 shards train_gpu.sh reads.
Each example ends with the end-of-text token, exactly like prepare_chat.py.

  python3 learn/tokenize_learn.py --tokenizer models/active/base --src data/learn --out data/learn
"""
from __future__ import annotations

import argparse
import array
import json
import sys
from pathlib import Path


def encode_file(path: Path, encode, eos: int, cap: int | None = None) -> array.array:
    ids = array.array("I")
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        piece = encode(json.loads(line)["text"]) + [eos]
        if cap is not None and len(ids) + len(piece) > cap:
            break
        ids.extend(piece)
    if sys.byteorder == "big":
        ids.byteswap()
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--src", default="data/learn")
    ap.add_argument("--out", default="data/learn")
    ap.add_argument("--max-tokens", type=int, default=6_000_000)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    eos = tok.convert_tokens_to_ids("<|endoftext|>")
    enc = lambda t: tok(t, add_special_tokens=False).input_ids
    src, out = Path(a.src), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    train = encode_file(src / "train.jsonl", enc, eos, a.max_tokens)
    val = encode_file(src / "val.jsonl", enc, eos, max(1, a.max_tokens // 50))
    if len(train) < 10_000:
        sys.exit(f"too few training tokens ({len(train)}): collect more rated conversations first")
    with open(out / "train_shard_000.bin", "wb") as f: train.tofile(f)
    with open(out / "val_tokens.bin", "wb") as f: val.tofile(f)
    print(f"train tokens: {len(train)} | val tokens: {len(val)} -> {out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pipeline/fetch_dataset.py: downloads a Hugging Face text dataset to a local .jsonl file.

This is the only step that needs the Python `datasets` library. `mymodel prepare` calls it when
dataset.source starts with "hf:", then does everything else (filtering, tokenizing, freezing) in Rust.

  python pipeline/fetch_dataset.py --dataset HuggingFaceFW/fineweb-edu --config sample-10BT \
      --split train --field text --max-docs 20000 --out data/raw/task.jsonl

Writes one {"text": ...} per line and prints the number of documents. Exits non-zero on failure.
Set HF_TOKEN in the environment (never in a file) for higher rate limits.
"""
import argparse
import json
import os
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--config", default=None)
    p.add_argument("--split", default="train")
    p.add_argument("--field", default="text")
    p.add_argument("--max-docs", type=int, required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    try:
        from datasets import load_dataset  # pip install datasets
    except ImportError:
        sys.exit("fetch_dataset: pip install datasets")

    token = os.environ.get("HF_TOKEN") or None
    ds = load_dataset(a.dataset, a.config, split=a.split, streaming=True, token=token)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out.open("w", encoding="utf-8") as f:
        for row in ds:
            txt = row.get(a.field)
            if not isinstance(txt, str) or not txt.strip():
                continue
            f.write(json.dumps({"text": txt}, ensure_ascii=False) + "\n")
            n += 1
            if n >= a.max_docs:
                break
    if n == 0:
        sys.exit(f"fetch_dataset: no usable rows in {a.dataset} (field={a.field!r})")
    print(n)


if __name__ == "__main__":
    main()

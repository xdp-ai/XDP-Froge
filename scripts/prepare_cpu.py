#!/usr/bin/env python3
"""Single CPU preparation script for Lightning AI Studio / Colab / Kaggle / Local.

1. Downloads Hugging Face model metadata/tokenizer (optional full model download).
2. Downloads one or more datasets, filters empty rows, deduplicates exact texts.
3. Batch-tokenizes to a zero-padding `u32_le` `.bin` shard (`data/train.bin`).
4. Optionally builds the Rust `py_backend` wheel (`--build`, auto-enables CUDA if `nvcc` exists).
"""

import argparse
import array
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


def extract_text(row: dict) -> str:
    for key in ("text", "instruction", "prompt", "content"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return json.dumps(row, ensure_ascii=False).strip()


def prepare_datasets(datasets_list, model_id: str, model_dir: Path, out_bin: Path, min_chars: int = 10):
    from datasets import load_dataset
    from transformers import AutoTokenizer

    tok_src = str(model_dir) if (model_dir / "tokenizer.json").exists() else model_id
    print(f"[tokenizer] Loading from: {tok_src}", flush=True)
    tok = AutoTokenizer.from_pretrained(tok_src)

    seen_hashes = set()
    ids = array.array("I")
    kept_rows = 0
    removed_dups = 0
    removed_short = 0

    for item in datasets_list:
        if ":" in item:
            parts = item.split(":")
            name = parts[0]
            config = parts[1] if len(parts) > 1 and parts[1] else None
            split = parts[2] if len(parts) > 2 and parts[2] else "train"
        else:
            name, config, split = item, None, "train"

        print(f"[dataset] Downloading {name} (config={config}, split={split}) ...", flush=True)
        ds = load_dataset(name, config, split=split)
        total = len(ds)
        print(f"[dataset] Filtering & tokenizing {total:,} rows on CPU ...", flush=True)

        batch_size = 512
        for start in range(0, total, batch_size):
            chunk = ds[start : start + batch_size]
            keys = list(chunk.keys())
            n_rows = len(chunk[keys[0]]) if keys else 0

            texts = []
            for i in range(n_rows):
                row = {k: chunk[k][i] for k in keys}
                t = extract_text(row)
                if len(t) < min_chars:
                    removed_short += 1
                    continue
                h = hashlib.blake2b(t.encode("utf-8", errors="ignore"), digest_size=8).digest()
                if h in seen_hashes:
                    removed_dups += 1
                    continue
                seen_hashes.add(h)
                texts.append(t)

            if texts:
                enc = tok(texts, add_special_tokens=False).input_ids
                for seq in enc:
                    ids.extend(seq)
                kept_rows += len(texts)

            done = min(start + batch_size, total)
            if done % 2048 == 0 or done == total:
                print(
                    f"  [{done:,}/{total:,}] kept={kept_rows:,} dups={removed_dups:,} "
                    f"short={removed_short:,} tokens={len(ids):,}",
                    flush=True,
                )

    out_bin.parent.mkdir(parents=True, exist_ok=True)
    out_bin.write_bytes(ids.tobytes())
    print(f"[done] Saved {len(ids):,} tokens ({out_bin.stat().st_size / (1024 * 1024):.1f} MB) -> {out_bin}", flush=True)


def build_rust_backend(root: Path):
    if not shutil.which("cargo"):
        raise RuntimeError("cargo not found. Install Rust first: https://rustup.rs")
    has_cuda = shutil.which("nvcc") is not None
    wheel_dir = root / "target" / "wheels"
    wheel_dir.mkdir(parents=True, exist_ok=True)
    for old in wheel_dir.glob("*.whl"):
        old.unlink()

    env = os.environ.copy()
    cmd = [sys.executable, "-m", "maturin", "build", "--release", "--auditwheel", "skip", "--out", str(wheel_dir)]
    if has_cuda:
        env.setdefault("CUDA_COMPUTE_CAP", "75")
        cmd += ["--features", "cuda"]

    print(f"[build] Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=root / "rust" / "crates" / "py_backend", env=env, check=True)
    wheels = sorted(wheel_dir.glob("*.whl"))
    subprocess.run([sys.executable, "-m", "pip", "install", "--force-reinstall", str(wheels[-1])], check=True)
    print(f"[build] Installed {wheels[-1].name} ({'CUDA' if has_cuda else 'CPU'})", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Single CPU prep (+ optional Rust build) script.")
    parser.add_argument("--model-id", default="dphn/Dolphin3.0-Llama3.2-1B")
    parser.add_argument("--model-dir", default="models/base_model")
    parser.add_argument("--download-model", action="store_true", help="Also download full model weights")
    parser.add_argument("--datasets", nargs="+", default=["oi-uae/cyber-security"], help="HF datasets (name or name:config:split)")
    parser.add_argument("--out", default="data/train.bin")
    parser.add_argument("--min-chars", type=int, default=10)
    parser.add_argument("--build", action="store_true", help="Build & install rust/crates/py_backend")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    model_dir = Path(args.model_dir)

    if args.download_model and not (model_dir / "config.json").exists():
        from huggingface_hub import snapshot_download
        print(f"[model] Downloading {args.model_id} -> {model_dir}", flush=True)
        snapshot_download(repo_id=args.model_id, local_dir=str(model_dir))

    prepare_datasets(args.datasets, args.model_id, model_dir, Path(args.out), min_chars=args.min_chars)

    if args.build:
        build_rust_backend(root)


if __name__ == "__main__":
    main()

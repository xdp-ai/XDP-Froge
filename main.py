#!/usr/bin/env python3
"""MyModel — Local GPU / Multi-GPU training entry point.

Run directly on any local machine or server (Linux/Windows, 0..N GPUs):
    python main.py --model dphn/Dolphin3.0-Llama3.2-1B --datasets oi-uae/cyber-security
    python main.py --model models/base_model --data data/train.bin --steps 3000 --merge
"""

import argparse
import array
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PYTHON_DIR = str(ROOT / "python")
if PYTHON_DIR not in sys.path:
    sys.path.insert(0, PYTHON_DIR)

import mymodel as mm  # Triggers automatic Rust/CUDA build on first run if needed.


def ensure_model(model_arg: str, model_dir: Path) -> Path:
    if (model_dir / "config.json").exists():
        return model_dir
    candidate = Path(model_arg)
    if (candidate / "config.json").exists():
        return candidate
    from huggingface_hub import snapshot_download

    mm.reports.info("model", f"Downloading model: {model_arg} -> {model_dir}")
    snapshot_download(repo_id=model_arg, local_dir=str(model_dir))
    return model_dir


# Edit directly or override via --datasets
DATASETS = [
    # "oi-uae/cyber-security",
    # "path/to/local.jsonl",
    # "path/to/jsonl_folder",
]


def _extract_text(row: dict) -> str:
    for key in ("text", "instruction", "prompt", "content"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return json.dumps(row, ensure_ascii=False).strip()


def _tokenize_texts(tok, texts, ids: array.array):
    for seq in tok(texts, add_special_tokens=False).input_ids:
        ids.extend(seq)


def ensure_data(datasets_list, model_dir: Path, data_path: Path) -> Path:
    if data_path.exists():
        mm.reports.info("data", f"Using existing shard: {data_path}")
        return data_path
    if not datasets_list:
        raise ValueError(
            f"Data shard not found: {data_path}. Set DATASETS=[...] in main.py, pass --datasets <hf_id|local.jsonl>, or pass --data <train.bin>."
        )

    from datasets import load_dataset
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(model_dir))
    ids = array.array("I")
    batch_size = 512

    for item in datasets_list:
        local = Path(item)
        if local.exists():
            jsonl_files = sorted(local.glob("*.jsonl")) if local.is_dir() else [local]
            for jf in jsonl_files:
                mm.reports.info("data", f"Reading local JSONL: {jf}")
                buf = []
                rows = 0
                with open(jf, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        row = json.loads(line)
                        buf.append(_extract_text(row))
                        rows += 1
                        if len(buf) >= batch_size:
                            _tokenize_texts(tok, buf, ids)
                            buf.clear()
                            if rows % 2048 == 0:
                                print(f"  [{rows:,} rows] tokens={len(ids):,}", flush=True)
                if buf:
                    _tokenize_texts(tok, buf, ids)
                print(f"  [done {jf.name}: {rows:,} rows] tokens={len(ids):,}", flush=True)
            continue

        parts = item.split(":")
        name = parts[0]
        config = parts[1] if len(parts) > 1 and parts[1] else None
        split = parts[2] if len(parts) > 2 and parts[2] else "train"
        mm.reports.info("data", f"Downloading HF dataset: {name} (config={config}, split={split})")
        ds = load_dataset(name, config, split=split)
        total = len(ds)
        for start in range(0, total, batch_size):
            chunk = ds[start : start + batch_size]
            keys = list(chunk.keys())
            n_rows = len(chunk[keys[0]]) if keys else 0
            texts = [_extract_text({k: chunk[k][i] for k in keys}) for i in range(n_rows)]
            _tokenize_texts(tok, texts, ids)
            done = min(start + batch_size, total)
            if done % 2048 == 0 or done == total:
                print(f"  [{done:,}/{total:,} rows] tokens={len(ids):,}", flush=True)

    data_path.parent.mkdir(parents=True, exist_ok=True)
    data_path.write_bytes(ids.tobytes())
    mm.reports.info("data", f"Saved {len(ids):,} tokens -> {data_path}")
    return data_path


def find_latest_adapter(out_dir: Path):
    ckpts = []
    if not out_dir.exists():
        return None
    for p in out_dir.iterdir():
        if p.is_dir() and p.name.startswith("checkpoint-"):
            try:
                step = int(p.name.split("-", 1)[1])
            except ValueError:
                continue
            adapter = p / "adapter.safetensors"
            if adapter.exists():
                ckpts.append((step, adapter))
    if not ckpts:
        return None
    ckpts.sort(key=lambda x: x[0])
    return ckpts[-1][1]


def main():
    parser = argparse.ArgumentParser(description="MyModel local automated trainer (Rust + CUDA backend)")
    parser.add_argument("--model", default="dphn/Dolphin3.0-Llama3.2-1B", help="Local model dir or HF repo id")
    parser.add_argument("--model-dir", default="models/base_model", help="Where to store downloaded HF model")
    parser.add_argument("--datasets", nargs="*", default=DATASETS, help="HF datasets or local .jsonl files/folders")
    parser.add_argument("--data", default="data/train.bin", help="Path to u32_le .bin token shard")
    parser.add_argument("--val-data", default=None, help="Optional separate u32_le validation shard")
    parser.add_argument("--grpo-data", default=None, help="Optional GRPO JSONL path (auto-detects data/grpo.jsonl)")
    parser.add_argument("--out", default="runs/auto", help="Output directory for checkpoints & telemetry.jsonl")
    parser.add_argument("--steps", type=int, default=0, help="0 = auto from shard size")
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=float, default=16.0)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--merge", action="store_true", help="Merge latest LoRA adapter into models/merged after training")
    parser.add_argument("--merged-out", default="models/merged", help="Output dir for merged model")
    args = parser.parse_args()

    print("=== MyModel Local Trainer ===")
    gpus = mm.detect_gpus()
    plan = mm.auto_plan(seq_len=args.seq_len)
    print(f"GPUs detected: {len(gpus)}")
    for g in gpus:
        print(f"  - cuda:{g['index']} | {g['name']} | {g['free_vram_mb']}/{g['total_vram_mb']} MB | SM {g['compute_cap']}")
    print("AutoPlan:", plan)

    try:
        model_dir = ensure_model(args.model, Path(args.model_dir))
        data_path = ensure_data(args.datasets, model_dir, Path(args.data))

        mm.reports.info(
            "train",
            f"Starting local run: model={model_dir} data={data_path} out={args.out} steps={args.steps or 'auto'}",
        )
        tele = mm.train(
            model_dir=str(model_dir),
            data_path=str(data_path),
            out_dir=args.out,
            steps=args.steps if args.steps > 0 else None,
            seq_len=args.seq_len,
            lr=args.lr,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            save_every=args.save_every,
            val_data_path=args.val_data,
            grpo_data_path=args.grpo_data,
        )
        mm.reports.info("train", f"Done. Telemetry: {tele}")

        if args.merge:
            grpo_best = Path(args.out) / "grpo" / "best" / "adapter.safetensors"
            validation_best = Path(args.out) / "best" / "adapter.safetensors"
            adapter = (
                grpo_best
                if grpo_best.is_file()
                else validation_best
                if validation_best.is_file()
                else find_latest_adapter(Path(args.out))
            )
            if adapter is None:
                mm.reports.warn("merge", f"No adapter.safetensors found in {args.out}")
            else:
                mm.cli.cmd_merge(
                    argparse.Namespace(
                        base=str(model_dir),
                        adapter=str(adapter),
                        out=args.merged_out,
                        lora_r=args.lora_r,
                        lora_alpha=args.lora_alpha,
                        targets="q_proj,k_proj,v_proj,o_proj",
                    )
                )
    except KeyboardInterrupt:
        mm.reports.warn("train", "Interrupted by user (last valid checkpoint kept).")
    except Exception as exc:
        mm.reports.capture_exception("main", exc)
        raise
    finally:
        summary = mm.reports.generate_summary()
        print(f"[XDP-REPORT] Summary saved -> {summary}", flush=True)


if __name__ == "__main__":
    main()

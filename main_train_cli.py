#!/usr/bin/env python3
"""MyModel — Local GPU / Multi-GPU training entry point (PyTorch-like CLI).

Usage examples:
    python main.py setup                          # Interactive hardware-aware setup
    python main.py clean-data                     # Auto-clean dataset before training
    python main.py train                          # Train with auto-detected hardware
    python main.py train --model foo --data bar   # Override defaults
    python main.py merge --adapter runs/auto/best/adapter.safetensors --grow-layers 2
    python main.py doctor                         # Inspect GPUs & backend
    python main.py report                         # Show XDP-REPORT summary
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PYTHON_DIR = str(ROOT / "python")
if PYTHON_DIR not in sys.path:
    sys.path.insert(0, PYTHON_DIR)

import mymodel as mm  # Triggers automatic Rust/CUDA build on first run if needed.
from mymodel.cluster import auto_hardware_plan, detect_gpus
from mymodel.data_clean import clean_jsonl, clean_and_tokenize


CONFIG_PATH = ROOT / "configs" / "run_config.json"
DEFAULT_MODEL = "dphn/Dolphin3.0-Llama3.2-1B"
DEFAULT_MODEL_DIR = "models/base_model"
DEFAULT_DATA = "data/train.bin"
DEFAULT_OUT = "runs/auto"
DEFAULT_CLEAN_DATA = "data/clean.jsonl"


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------

def load_config() -> dict:
    if CONFIG_PATH.exists():
        try:
            return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_config(cfg: dict) -> None:
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")


def prompt(message: str, default: str | None = None) -> str:
    suffix = f" [{default}]" if default else ""
    ans = input(f"{message}{suffix}: ").strip()
    return ans if ans else (default or "")


def prompt_yes_no(message: str, default: bool = True) -> bool:
    suffix = "Y/n" if default else "y/N"
    ans = input(f"{message} [{suffix}]: ").strip().lower()
    if not ans:
        return default
    return ans in ("y", "yes")


# ---------------------------------------------------------------------------
# Model & data
# ---------------------------------------------------------------------------

def ensure_model(model_arg: str, model_dir: Path) -> Path:
    if (model_dir / "config.json").exists():
        return model_dir
    candidate = Path(model_arg)
    if candidate.exists() and (candidate / "config.json").exists():
        return candidate
    from huggingface_hub import snapshot_download

    mm.reports.info("model", f"Downloading model: {model_arg} -> {model_dir}")
    snapshot_download(repo_id=model_arg, local_dir=str(model_dir))
    return model_dir


def _extract_text(row: dict) -> str:
    for key in ("text", "instruction", "prompt", "content"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return json.dumps(row, ensure_ascii=False).strip()


def _tokenize_texts(tok, texts, ids) -> None:
    for seq in tok(texts, add_special_tokens=False).input_ids:
        ids.extend(seq)


def ensure_data(datasets_list, model_dir: Path, data_path: Path) -> Path:
    if data_path.exists():
        mm.reports.info("data", f"Using existing shard: {data_path}")
        return data_path
    if not datasets_list:
        raise ValueError(
            f"Data shard not found: {data_path}. "
            f"Run `python main.py setup` to configure datasets, or pass --datasets <hf_id|local.jsonl>, "
            f"or pass --data <train.bin>."
        )

    from datasets import load_dataset
    from transformers import AutoTokenizer

    import array

    tok = AutoTokenizer.from_pretrained(str(model_dir))
    ids = array.array("I")
    batch_size = 512
    seen_hashes: set = set()
    removed_dups = 0
    removed_short = 0
    min_chars = 10

    def _add_texts(texts):
        nonlocal removed_short, removed_dups
        kept = []
        for t in texts:
            if len(t) < min_chars:
                removed_short += 1
                continue
            h = hashlib.blake2b(t.encode("utf-8", errors="ignore"), digest_size=8).digest()
            if h in seen_hashes:
                removed_dups += 1
                continue
            seen_hashes.add(h)
            kept.append(t)
        return kept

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
                            kept = _add_texts(buf)
                            _tokenize_texts(tok, kept, ids)
                            buf.clear()
                            if rows % 2048 == 0:
                                print(f"  [{rows:,} rows] tokens={len(ids):,}", flush=True)
                if buf:
                    kept = _add_texts(buf)
                    _tokenize_texts(tok, kept, ids)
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
            kept = _add_texts(texts)
            _tokenize_texts(tok, kept, ids)
            done = min(start + batch_size, total)
            if done % 2048 == 0 or done == total:
                print(f"  [{done:,}/{total:,} rows] tokens={len(ids):,}", flush=True)

    data_path.parent.mkdir(parents=True, exist_ok=True)
    data_path.write_bytes(ids.tobytes())
    mm.reports.info(
        "data",
        f"Saved {len(ids):,} tokens -> {data_path} (dedup_removed={removed_dups}, short_removed={removed_short})",
    )
    return data_path


def cmd_clean_data(args) -> None:
    """Automated data cleaning: dedup, perplexity filter, toxicity filter, save clean JSONL."""
    print("=== MyModel Clean Data ===")
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"[ERROR] Input file not found: {input_path}")
        raise SystemExit(1)

    output_path = Path(args.output) if args.output else Path(DEFAULT_CLEAN_DATA)
    stats = clean_jsonl(
        input_path,
        output_path,
        text_key=args.text_key,
        min_chars=args.min_chars,
        dedup_threshold=args.dedup_threshold,
        perp_threshold=args.perp_threshold,
        tox_threshold=args.tox_threshold,
        remove_duplicates=not args.no_dedup,
        filter_perplexity=not args.no_perp,
        filter_toxicity=not args.no_tox,
    )

    print(f"\n[Clean Data] Raw rows: {stats.raw_rows:,}")
    print(f"[Clean Data] Kept rows: {stats.kept_rows:,}")
    print(f"[Clean Data] Removed duplicates: {stats.removed_dup:,}")
    print(f"[Clean Data] Removed short: {stats.removed_short:,}")
    print(f"[Clean Data] Removed perplexity: {stats.removed_perplexity:,}")
    print(f"[Clean Data] Removed toxic: {stats.removed_toxic:,}")
    print(f"[Clean Data] Removed empty: {stats.removed_empty:,}")
    print(f"\n[Clean Data] Saved -> {output_path}")
    print(f"[Clean Data] Run: python main.py train --datasets {output_path}")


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


# ---------------------------------------------------------------------------
# Interactive setup
# ---------------------------------------------------------------------------

def cmd_setup(args) -> None:
    """Interactive setup: detect hardware, pick model & datasets, save config."""
    print("=== MyModel Setup ===")
    gpus = detect_gpus()
    hw = auto_hardware_plan()

    print(f"\nDetected {len(gpus)} GPU(s):")
    for g in gpus:
        print(f"  - cuda:{g['index']} | {g['name']} | {g['free_vram_mb']}/{g['total_vram_mb']} MB | SM {g['compute_cap']}")
    if not gpus:
        print("  (none) -> CPU mode (smoke tests only)")

    print(f"\nHardware-aware plan:")
    print(f"  dtype       : {hw['dtype']}")
    print(f"  seq_len     : {hw['seq_len']}")
    print(f"  lora_r      : {hw['lora_r']}")
    print(f"  grad_accum  : {hw['grad_accum']}")
    print(f"  micro_bs    : {hw['micro_batch_size']}")

    model = prompt("Base model (HF repo id or local path)", DEFAULT_MODEL)
    model_dir = prompt("Model directory", DEFAULT_MODEL_DIR)
    datasets_raw = prompt("Datasets (comma-separated HF ids or local .jsonl paths)", "")
    datasets = [d.strip() for d in datasets_raw.split(",") if d.strip()] if datasets_raw else []
    data_path = prompt("Token shard output path", DEFAULT_DATA)
    out_dir = prompt("Run output directory", DEFAULT_OUT)
    merged_out = prompt("Merged model output directory", "models/merged")
    steps = prompt("Steps (0 = auto from shard size)", "0")
    lr = prompt("Learning rate", "1e-4")
    merge = prompt_yes_no("Merge LoRA into a full model after training?", True)
    grow_layers = prompt("Grow model by N new layers after merge (0 = none)", "0")

    cfg = {
        "model": model,
        "model_dir": model_dir,
        "datasets": datasets,
        "data": data_path,
        "out": out_dir,
        "merged_out": merged_out,
        "steps": int(steps) if steps else 0,
        "lr": float(lr) if lr else 1e-4,
        "seq_len": hw["seq_len"],
        "lora_r": hw["lora_r"],
        "lora_alpha": 16.0,
        "save_every": 100,
        "merge": merge,
        "grow_layers": int(grow_layers) if grow_layers else 0,
        "gradient_checkpointing": hw["min_free_vram_mb"] < 8_000,
        "flash_attention": hw["dtype"] == "bf16",
        "no_auto_hw": False,
    }
    save_config(cfg)
    print(f"\nConfig saved -> {CONFIG_PATH}")
    print("Run: python main.py train")


# ---------------------------------------------------------------------------
# Train
# ---------------------------------------------------------------------------

def _apply_config(args, cfg: dict) -> None:
    for key in ("model", "model_dir", "datasets", "data", "out", "merged_out",
                "steps", "lr", "seq_len", "lora_r", "lora_alpha", "save_every",
                "merge", "grow_layers", "gradient_checkpointing", "flash_attention",
                "no_auto_hw"):
        if key in cfg and getattr(args, key, None) in (None, "", 0, False):
            setattr(args, key, cfg[key])


def cmd_train(args) -> None:
    """Start automated training (hardware-aware by default)."""
    print("=== MyModel Train ===")
    gpus = mm.detect_gpus()
    hw = auto_hardware_plan()
    print(f"GPUs detected: {len(gpus)}")
    for g in gpus:
        print(f"  - cuda:{g['index']} | {g['name']} | {g['free_vram_mb']}/{g['total_vram_mb']} MB | SM {g['compute_cap']}")
    if not gpus:
        print("  (none) -> CPU mode")

    if not args.no_auto_hw:
        if args.seq_len == 0:
            args.seq_len = hw["seq_len"]
            print(f"[AutoHW] seq_len={args.seq_len} (from min free VRAM {hw['min_free_vram_mb']} MB)")
        if args.lora_r == 0:
            args.lora_r = hw["lora_r"]
            print(f"[AutoHW] lora_r={args.lora_r} (from min free VRAM {hw['min_free_vram_mb']} MB)")
        print(f"[AutoHW] grad_accum={hw['grad_accum']} (target_tokens={hw.get('target_tokens_per_step', 4096)})")
        if hw["dtype"] == "bf16" and not args.flash_attention:
            print("[AutoHW] Ampere+ detected — consider --flash-attention for faster training")
    else:
        if args.seq_len == 0:
            args.seq_len = 256
        if args.lora_r == 0:
            args.lora_r = 8

    try:
        model_dir = ensure_model(args.model, Path(args.model_dir))

        # Auto-clean JSONL data before tokenizing if input is raw JSONL
        data_in = Path(args.data)
        if data_in.suffix.lower() == ".jsonl" and data_in.exists():
            clean_path = Path(args.out) / "data_clean.jsonl"
            mm.reports.info("data", f"Auto-cleaning input: {data_in} -> {clean_path}")
            stats = clean_jsonl(
                data_in,
                clean_path,
                text_key="text",
                min_chars=10,
                dedup_threshold=0.85,
                perp_threshold=0.70,
                tox_threshold=0.50,
            )
            mm.reports.info(
                "data",
                f"Cleaned: {stats.kept_rows:,}/{stats.raw_rows:,} rows kept "
                f"(dup={stats.removed_dup}, perp={stats.removed_perplexity}, tox={stats.removed_toxic})",
            )
            # ensure_data will re-tokenize from the clean JSONL
            data_path = ensure_data([str(clean_path)], model_dir, Path(args.data).with_suffix(".bin"))
        else:
            data_path = ensure_data(args.datasets, model_dir, Path(args.data))

        mm.reports.info(
            "train",
            f"Starting run: model={model_dir} data={data_path} out={args.out} "
            f"steps={args.steps or 'auto'} seq_len={args.seq_len} lora_r={args.lora_r}",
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
            gradient_checkpointing=args.gradient_checkpointing,
            flash_attention=args.flash_attention,
            gradient_clip=args.gradient_clip,
            label_smoothing=args.label_smoothing,
            swa=args.swa,
            fp8=args.fp8,
            world_size=args.world_size,
            curriculum=args.curriculum,
            kv_cache_quant=args.kv_cache_quant,
            qlora=args.qlora,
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
                        grow_layers=args.grow_layers,
                    )
                )
    except KeyboardInterrupt:
        mm.reports.warn("train", "Interrupted by user (last valid checkpoint kept).")
    except Exception as exc:
        mm.reports.capture_exception("train", exc)
        raise
    finally:
        summary = mm.reports.generate_summary()
        print(f"[XDP-REPORT] Summary saved -> {summary}", flush=True)


# ---------------------------------------------------------------------------
# Merge (standalone)
# ---------------------------------------------------------------------------

def cmd_merge(args) -> None:
    """Merge a LoRA adapter into the base model and optionally grow layers."""
    print("=== MyModel Merge ===")
    mm.cli.cmd_merge(args)


# ---------------------------------------------------------------------------
# Doctor
# ---------------------------------------------------------------------------

def cmd_doctor(args) -> None:
    """Inspect GPUs, AutoPlan, and backend status."""
    print("=== MyModel Doctor ===")
    mm.cli.cmd_doctor(args)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def cmd_report(args) -> None:
    """Generate and print XDP-REPORT summary."""
    print("=== MyModel Report ===")
    mm.cli.cmd_report(args)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main",
        description="MyModel — PyTorch-like local LLM training (Rust backend)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # setup
    p_setup = sub.add_parser("setup", help="Interactive hardware-aware setup (recommended first step)")
    p_setup.add_argument("--gpus", type=str, default="auto", help="GPU IDs to use (e.g. '0,1' or 'auto' for all)")
    p_setup.add_argument("--ddp", action="store_true", help="Enable DistributedDataParallel across multiple GPUs")
    p_setup.add_argument("--gradient-clip", type=float, default=None, help="Max gradient norm for clipping (e.g. 1.0)")
    p_setup.add_argument("--label-smoothing", type=float, default=0.0, help="Label smoothing epsilon (0.0 = off)")
    p_setup.add_argument("--swa", action="store_true", help="Stochastic weight averaging checkpoints")
    p_setup.add_argument("--fp8", action="store_true", help="Enable fp8 mixed precision (Hopper/Ada GPUs)")
    p_setup.add_argument("--world-size", type=int, default=1, help="DDP world size (number of GPU ranks)")
    p_setup.add_argument("--curriculum", action="store_true", help="Curriculum learning: short-to-long sequences")
    p_setup.add_argument("--kv-cache-quant", action="store_true", help="Int8 KV cache for inference VRAM savings")
    p_setup.add_argument("--qlora", action="store_true", help="4-bit quantized LoRA for low-VRAM training")
    p_setup.set_defaults(func=cmd_setup)

    # clean-data
    p_clean = sub.add_parser("clean-data", help="Auto-clean dataset before training (dedup, perplexity, toxicity)")
    p_clean.add_argument("--input", required=True, help="Input JSONL file or folder of JSONL files")
    p_clean.add_argument("--output", default=DEFAULT_CLEAN_DATA, help="Output clean JSONL path")
    p_clean.add_argument("--text-key", default="text", help="JSON key containing text")
    p_clean.add_argument("--min-chars", type=int, default=10, help="Minimum characters per text")
    p_clean.add_argument("--dedup-threshold", type=float, default=0.85, help="MinHash LSH near-dup threshold")
    p_clean.add_argument("--perp-threshold", type=float, default=0.70, help="Perplexity gibberish threshold")
    p_clean.add_argument("--tox-threshold", type=float, default=0.50, help="Toxicity threshold")
    p_clean.add_argument("--no-dedup", action="store_true", help="Disable near-duplicate removal")
    p_clean.add_argument("--no-perp", action="store_true", help="Disable perplexity filtering")
    p_clean.add_argument("--no-tox", action="store_true", help="Disable toxicity filtering")
    p_clean.set_defaults(func=cmd_clean_data)

    # train
    p_train = sub.add_parser("train", help="Run automated training (with Auto-Resume & NaN guard)")
    p_train.add_argument("--model", default=DEFAULT_MODEL, help="Base model dir or HF repo id")
    p_train.add_argument("--model-dir", default=DEFAULT_MODEL_DIR, help="Where to store downloaded HF model")
    p_train.add_argument("--datasets", nargs="*", help="HF datasets or local .jsonl files/folders")
    p_train.add_argument("--data", default=DEFAULT_DATA, help="Path to u32_le .bin token shard")
    p_train.add_argument("--val-data", default=None, help="Optional separate u32_le validation shard")
    p_train.add_argument("--grpo-data", default=None, help="GRPO JSONL path (auto-detects data/grpo.jsonl)")
    p_train.add_argument("--out", default=DEFAULT_OUT, help="Output directory")
    p_train.add_argument("--steps", type=int, default=0, help="0 = auto from shard size")
    p_train.add_argument("--seq-len", type=int, default=0, help="0 = auto from GPU VRAM")
    p_train.add_argument("--lr", type=float, default=1e-4)
    p_train.add_argument("--lora-r", type=int, default=0, help="0 = auto from GPU VRAM")
    p_train.add_argument("--lora-alpha", type=float, default=16.0)
    p_train.add_argument("--save-every", type=int, default=100)
    p_train.add_argument("--merge", action="store_true", help="Merge LoRA into full model after training")
    p_train.add_argument("--merged-out", default="models/merged", help="Merged model output dir")
    p_train.add_argument("--grow-layers", type=int, default=0, help="Add N new identity-safe layers after merge")
    p_train.add_argument("--no-auto-hw", action="store_true", help="Disable automatic hardware-aware settings")
    p_train.add_argument("--gradient-checkpointing", action="store_true", help="Trade compute for activation memory")
    p_train.add_argument("--flash-attention", action="store_true", help="Enable flash attention on Ampere+ GPUs")
    p_train.add_argument("--ddp", action="store_true", help="Enable DistributedDataParallel across multiple GPUs")
    p_train.add_argument("--gpus", type=str, default="auto", help="GPU IDs to use (e.g. '0,1' or 'auto' for all)")
    p_train.add_argument("--gradient-clip", type=float, default=None, help="Max gradient norm for clipping (e.g. 1.0)")
    p_train.add_argument("--label-smoothing", type=float, default=0.0, help="Label smoothing epsilon (0.0 = off)")
    p_train.add_argument("--swa", action="store_true", help="Stochastic weight averaging checkpoints")
    p_train.add_argument("--fp8", action="store_true", help="Enable fp8 mixed precision (Hopper/Ada GPUs)")
    p_train.add_argument("--world-size", type=int, default=1, help="DDP world size (number of GPU ranks)")
    p_train.add_argument("--curriculum", action="store_true", help="Curriculum learning: short-to-long sequences")
    p_train.add_argument("--kv-cache-quant", action="store_true", help="Int8 KV cache for inference VRAM savings")
    p_train.add_argument("--qlora", action="store_true", help="4-bit quantized LoRA for low-VRAM training")
    p_train.add_argument("--config", default=str(CONFIG_PATH), help="Load/save run config JSON")
    p_train.set_defaults(func=cmd_train)

    # merge
    p_merge = sub.add_parser("merge", help="Merge LoRA adapter into base model")
    p_merge.add_argument("--base", required=True, help="Base model directory")
    p_merge.add_argument("--adapter", required=True, help="Path to adapter.safetensors")
    p_merge.add_argument("--out", default="models/merged", help="Output merged model directory")
    p_merge.add_argument("--lora-r", type=int, default=8)
    p_merge.add_argument("--lora-alpha", type=float, default=16.0)
    p_merge.add_argument("--targets", default="q_proj,k_proj,v_proj,o_proj")
    p_merge.add_argument("--grow-layers", type=int, default=0, help="Add N new layers after merging")
    p_merge.set_defaults(func=cmd_merge)

    # doctor
    p_doc = sub.add_parser("doctor", help="Inspect GPUs, AutoPlan, and backend status")
    p_doc.add_argument("--smoke", action="store_true", help="Run a tensor matmul smoke test on CPU (local) or GPU (cloud)")
    p_doc.set_defaults(func=cmd_doctor)

    # report
    p_rep = sub.add_parser("report", help="Generate and print XDP-REPORT summary")
    p_rep.set_defaults(func=cmd_report)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    # Load config if --config provided and command is train/setup
    cfg = {}
    if getattr(args, "config", None):
        cfg_path = Path(args.config)
        if cfg_path.exists():
            try:
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            except Exception:
                cfg = {}
    if args.command == "train" and cfg:
        _apply_config(args, cfg)

    args.func(args)


if __name__ == "__main__":
    main()

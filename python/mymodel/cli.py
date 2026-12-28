"""Unified CLI for MyModel: `python -m mymodel {doctor,train,merge}`."""

import argparse
import shutil
from pathlib import Path


def cmd_doctor(_args):
    from . import auto_plan, detect_gpus, supported_model_types

    gpus = detect_gpus()
    plan = auto_plan(seq_len=512)
    print("=== MyModel Doctor ===")
    print("GPUs detected:", len(gpus))
    for g in gpus:
        print(f"  - cuda:{g['index']} | {g['name']} | {g['free_vram_mb']}/{g['total_vram_mb']} MB | SM {g['compute_cap']}")
    print("AutoPlan:", plan)
    print("Supported architectures:", supported_model_types())


def cmd_train(args):
    from . import reports, train

    reports.info(
        "train",
        f"Starting training: model={args.model} data={args.data} out={args.out} steps={args.steps or 'auto'} seq_len={args.seq_len}",
    )
    try:
        tele = train(
            model_dir=args.model,
            data_path=args.data,
            out_dir=args.out,
            steps=args.steps if args.steps and args.steps > 0 else None,
            seq_len=args.seq_len,
            lr=args.lr,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            save_every=args.save_every,
            val_data_path=args.val_data,
            grpo_data_path=args.grpo_data,
        )
        reports.info("train", f"Training completed. Telemetry: {tele}")
    except KeyboardInterrupt:
        reports.warn("train", "Training interrupted by user (last valid checkpoint kept).")
    except Exception as exc:
        reports.capture_exception("train", exc)
        raise
    finally:
        summary = reports.generate_summary()
        print(f"[XDP-REPORT] Summary saved -> {summary}", flush=True)


def cmd_report(_args):
    from . import reports

    summary = reports.generate_summary()
    print(f"[XDP-REPORT] Summary generated -> {summary}")
    print(Path(summary).read_text(encoding="utf-8"))


def cmd_train_grpo(args):
    from .trainer import run_grpo

    run_grpo(
        model_dir=args.model,
        out_dir=args.out,
        data_path=args.data,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        grpo_steps=args.steps,
    )


def cmd_merge(args):
    from . import AutoModel, reports

    base = Path(args.base)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if shutil.which("nvcc") else "cpu"
    dtype = "f16" if device == "cuda" else "f32"

    try:
        model = AutoModel.from_pretrained(str(base), dtype=dtype, device=device)
        targets = [t.strip() for t in args.targets.split(",") if t.strip()]
        model.inject_lora(targets, r=args.lora_r, alpha=args.lora_alpha)
        loaded = model.load_lora_safetensors(args.adapter)
        reports.info("merge", f"Loaded {loaded} LoRA layers from {args.adapter}")
        model.merge_lora()
        model.save_safetensors(str(out / "model.safetensors"))

        for fname in ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
            src = base / fname
            if src.exists():
                shutil.copy2(src, out / fname)
        reports.info("merge", f"Merged model saved to {out}")
    except Exception as exc:
        reports.capture_exception("merge", exc)
        raise
    finally:
        reports.generate_summary()


def main():
    parser = argparse.ArgumentParser(prog="mymodel", description="MyModel CLI (Rust backend + Python frontend)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="Inspect GPUs, AutoPlan, and backend status")
    p_doc.set_defaults(func=cmd_doctor)

    p_train = sub.add_parser("train", help="Run automated pure-Rust training (with Auto-Resume & NaN guard)")
    p_train.add_argument("--model", required=True, help="Base model directory")
    p_train.add_argument("--data", required=True, help="u32_le .bin token shard")
    p_train.add_argument("--val-data", default=None, help="Optional separate u32_le validation shard")
    p_train.add_argument("--grpo-data", default=None, help="GRPO JSONL path (auto-detects data/grpo.jsonl)")
    p_train.add_argument("--out", default="runs/auto", help="Output directory")
    p_train.add_argument("--steps", type=int, default=0, help="0 = auto from shard size")
    p_train.add_argument("--seq-len", type=int, default=512)
    p_train.add_argument("--lr", type=float, default=1e-4)
    p_train.add_argument("--lora-r", type=int, default=8)
    p_train.add_argument("--lora-alpha", type=float, default=16.0)
    p_train.add_argument("--save-every", type=int, default=100)
    p_train.set_defaults(func=cmd_train)

    p_grpo = sub.add_parser("train-grpo", help="Run sampled GRPO updates on a trained adapter")
    p_grpo.add_argument("--model", required=True, help="Base model directory")
    p_grpo.add_argument("--data", default=None, help="GRPO JSONL file; auto-detects default data files")
    p_grpo.add_argument("--out", default="runs/auto", help="Training output directory")
    p_grpo.add_argument("--steps", type=int, default=10, help="Number of GRPO updates")
    p_grpo.add_argument("--lora-r", type=int, default=8)
    p_grpo.add_argument("--lora-alpha", type=float, default=16.0)
    p_grpo.set_defaults(func=cmd_train_grpo)

    p_merge = sub.add_parser("merge", help="Merge LoRA adapter.safetensors into base model")
    p_merge.add_argument("--base", required=True, help="Base model directory")
    p_merge.add_argument("--adapter", required=True, help="Path to adapter.safetensors")
    p_merge.add_argument("--out", default="models/merged", help="Output merged model directory")
    p_merge.add_argument("--lora-r", type=int, default=8)
    p_merge.add_argument("--lora-alpha", type=float, default=16.0)
    p_merge.add_argument("--targets", default="q_proj,k_proj,v_proj,o_proj")
    p_merge.set_defaults(func=cmd_merge)

    p_rep = sub.add_parser("report", help="Generate and print XDP-REPORT summary")
    p_rep.set_defaults(func=cmd_report)

    args = parser.parse_args()
    args.func(args)

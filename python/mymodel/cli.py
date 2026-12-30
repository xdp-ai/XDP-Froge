"""Unified CLI for MyModel: `python -m mymodel {doctor,train,merge,report}`."""

import argparse
import json
import os
import shutil
from pathlib import Path


def _cloud_gpu_hint() -> bool:
    """Return True when running on a known cloud GPU platform."""
    if os.environ.get("COLAB_GPU") == "1":
        return True
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):
        return True
    if os.environ.get("LIGHTNING_STUDIO"):
        return True
    return False


def _smoke_test() -> int:
    """Move a tensor to the best available device and run a matmul.

    Returns 0 on success, non-zero on failure.
    """
    try:
        import torch
    except Exception as exc:
        print(f"[smoke] torch not available: {exc}")
        return 1

    use_cuda = _cloud_gpu_hint() and torch.cuda.is_available()
    device = "cuda:0" if use_cuda else "cpu"
    dtype = torch.float16 if use_cuda else torch.float32

    try:
        a = torch.randn(512, 512, device=device, dtype=dtype)
        b = torch.randn(512, 512, device=device, dtype=dtype)
        c = a @ b
        if not torch.isfinite(c).all():
            print(f"[smoke] FAIL: non-finite values in matmul result on {device}")
            return 1
        print(f"[smoke] OK: matmul 512x512 @ 512x512 on {device} ({dtype}), finite={bool(torch.isfinite(c).all())}")
        if use_cuda:
            print(f"[smoke] GPU: {torch.cuda.get_device_name(0)} | allocated={torch.cuda.memory_allocated(0) // 1024 // 1024} MB")
        return 0
    except Exception as exc:
        print(f"[smoke] FAIL: matmul on {device} raised {exc}")
        return 1


def cmd_doctor(_args):
    import platform
    from . import auto_plan, detect_gpus, supported_model_types

    gpus = detect_gpus()
    plan = auto_plan(seq_len=512)
    print("=== MyModel Doctor ===")
    print(f"GPUs detected: {len(gpus)}")
    for g in gpus:
        print(f"  - cuda:{g['index']} | {g['name']} | {g['free_vram_mb']}/{g['total_vram_mb']} MB | SM {g['compute_cap']}")
    print(f"AutoPlan: {plan}")
    print(f"Supported architectures: {supported_model_types()}")
    if platform.system() == "Windows":
        has_cl = bool(shutil.which("cl"))
        has_link = bool(shutil.which("link"))
        print(f"Windows MSVC build tools: cl.exe={'found' if has_cl else 'missing'}, link.exe={'found' if has_link else 'missing'}")
        if not (has_cl and has_link):
            print(
                "Hint: Building the Rust backend on Windows requires Visual Studio C++ Build Tools: "
                "https://visualstudio.microsoft.com/visual-cpp-build-tools/"
            )
    if not gpus:
        print("Hint: No GPU detected. Training will run on CPU (smoke tests only).")
    if getattr(_args, "smoke", False):
        code = _smoke_test()
        print(f"[smoke] exit code: {code}")
        raise SystemExit(code)


def cmd_train(args):
    from . import reports
    from .trainer import train

    reports.info(
        "train",
        f"Starting training: model={args.model} data={args.data} out={args.out} "
        f"steps={args.steps or 'auto'} seq_len={args.seq_len} lora_r={args.lora_r}",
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
            lora_dropout=args.lora_dropout,
            save_every=args.save_every,
            grad_accum=args.grad_accum,
            val_data_path=args.val_data,
            grpo_data_path=args.grpo_data,
            gradient_checkpointing=args.gradient_checkpointing,
            flash_attention=args.flash_attention,
            strict=args.strict,
        )
        reports.info("train", f"Training completed. Telemetry: {tele}")
        if args.merge:
            import argparse as _ap
            out_path = Path(args.out)
            adapter = out_path / "best" / "adapter.safetensors"
            if not adapter.is_file():
                ckpts = sorted(
                    [p for p in out_path.iterdir() if p.is_dir() and p.name.startswith("checkpoint-")],
                    key=lambda p: int(p.name.split("-", 1)[1]) if p.name.split("-", 1)[1].isdigit() else 0,
                )
                if ckpts:
                    adapter = ckpts[-1] / "adapter.safetensors"
            if adapter.is_file():
                cmd_merge(_ap.Namespace(
                    base=args.model,
                    adapter=str(adapter),
                    out=str(out_path / "merged"),
                    lora_r=args.lora_r,
                    lora_alpha=args.lora_alpha,
                    targets="q_proj,k_proj,v_proj,o_proj",
                    grow_layers=args.grow_layers,
                ))
            else:
                reports.warn("merge", "Merge requested but no adapter.safetensors found.")
        if args.grpo:
            from .trainer import run_grpo
            run_grpo(
                model_dir=args.model,
                out_dir=args.out,
                data_path=args.grpo_data,
                lora_r=args.lora_r,
                lora_alpha=args.lora_alpha,
            )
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
        if args.grow_layers and args.grow_layers > 0:
            grown = model.merge_and_grow(args.grow_layers)
            grown_total = model.num_layers
            reports.info(
                "merge",
                f"Merged LoRA and grew model by {args.grow_layers} layer(s); total layers now {grown}",
            )
        else:
            model.merge_lora()
        model.save_safetensors(str(out / "model.safetensors"))

        for fname in ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
            src = base / fname
            if src.exists():
                shutil.copy2(src, out / fname)
        if args.grow_layers and args.grow_layers > 0:
            cfg_path = out / "config.json"
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            cfg["num_hidden_layers"] = grown_total
            cfg.pop("layer_types", None)
            cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        reports.info("merge", f"Merged model saved to {out}")
    except Exception as exc:
        reports.capture_exception("merge", exc)
        raise
    finally:
        reports.generate_summary()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mymodel", description="MyModel CLI (Rust backend + Python frontend)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="Inspect GPUs, AutoPlan, and backend status")
    p_doc.add_argument("--smoke", action="store_true", help="Run a tensor matmul smoke test on CPU (local) or GPU (cloud)")
    p_doc.set_defaults(func=cmd_doctor)

    p_train = sub.add_parser("train", help="Run automated pure-Rust training (with Auto-Resume & NaN guard)")
    p_train.add_argument("--model", required=True, help="Base model directory")
    p_train.add_argument("--data", required=True, help="u32_le .bin token shard")
    p_train.add_argument("--val-data", default=None, help="Optional separate u32_le validation shard")
    p_train.add_argument("--grpo-data", default=None, help="GRPO JSONL path (auto-detects data/grpo.jsonl)")
    p_train.add_argument("--out", default="runs/auto", help="Output directory")
    p_train.add_argument("--steps", type=int, default=0, help="0 = auto from shard size")
    p_train.add_argument("--seq-len", type=int, default=None, help="Sequence length (None = auto from VRAM)")
    p_train.add_argument("--grad-accum", type=int, default=None, help="Gradient accumulation steps (None = auto from VRAM)")
    p_train.add_argument("--val-split", type=float, default=0.05, help="Validation split ratio")
    p_train.add_argument("--merge", action="store_true", help="Merge LoRA adapter into base model after training")
    p_train.add_argument("--grow-layers", type=int, default=0, help="Add N identity-safe decoder layers when merging")
    p_train.add_argument("--grpo", action="store_true", help="Run GRPO reinforcement learning after training")
    p_train.add_argument("--seed", type=int, default=42, help="Random seed")
    p_train.add_argument("--no-strict", dest="strict", action="store_false", help="Warn instead of raising on unimplemented flags")
    p_train.set_defaults(strict=False)
    p_train.add_argument("--lr", type=float, default=1e-4)
    p_train.add_argument("--lora-r", type=int, default=8)
    p_train.add_argument("--lora-alpha", type=float, default=16.0)
    p_train.add_argument("--lora-dropout", type=float, default=0.0, help="Dropout applied to LoRA delta during training")
    p_train.add_argument("--save-every", type=int, default=100)
    p_train.add_argument("--gradient-checkpointing", action="store_true", help="Trade compute for activation memory")
    p_train.add_argument("--flash-attention", action="store_true", help="Enable flash attention on Ampere+ GPUs")
    p_train.add_argument("--no-auto-hw", action="store_true", help="Disable automatic hardware-aware seq_len/lora_r")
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
    p_merge.add_argument("--grow-layers", type=int, default=0, help="After merging, add N new identity-safe decoder layers to grow the model")
    p_merge.set_defaults(func=cmd_merge)

    p_rep = sub.add_parser("report", help="Generate and print XDP-REPORT summary")
    p_rep.set_defaults(func=cmd_report)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
train_real.py — Real end-to-end training script for XDP-Forge / MyModel.

Usage:
    export HF_TOKEN=your_huggingface_token
    python train_real.py

Or with custom arguments:
    python train_real.py --model dphn/Dolphin3.0-Llama3.2-1B \
        --data aimar00/OpenFrontier-10K \
        --out runs/my_training \
        --steps 500 \
        --lora-r 8 \
        --epochs 1 \
        --merge
"""

import argparse
import os
import sys
from pathlib import Path

# Ensure local Python package is importable
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "python"))

import mymodel as mm


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Real LLM training with XDP-Forge (MyModel)"
    )
    parser.add_argument(
        "--model",
        default="dphn/Dolphin3.0-Llama3.2-1B",
        help="Hugging Face model repo id or local path",
    )
    parser.add_argument(
        "--data",
        default="aimar00/OpenFrontier-10K",
        help="HF dataset id or path to JSONL file",
    )
    parser.add_argument(
        "--out",
        default="runs/real_training",
        help="Output directory for checkpoints and telemetry",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=100,
        help="Number of training steps (auto-computed if not set)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=1,
        help="Number of epochs",
    )
    parser.add_argument(
        "--lora-r",
        type=int,
        default=4,
        help="LoRA rank (auto-computed from VRAM if not set)",
    )
    parser.add_argument(
        "--lora-alpha",
        type=float,
        default=16.0,
        help="LoRA alpha",
    )
    parser.add_argument(
        "--max-seq-len",
        type=int,
        default=None,
        help="Max sequence length (auto-computed from VRAM if not set)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )
    parser.add_argument(
        "--val-split",
        type=float,
        default=0.05,
        help="Validation split ratio",
    )
    parser.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        help="Enable gradient checkpointing (saves VRAM, slower)",
    )
    parser.add_argument(
        "--merge",
        action="store_true",
        help="Merge LoRA adapter into base model after training",
    )
    parser.add_argument(
        "--grow-layers",
        type=int,
        default=0,
        help="Add N identity-safe layers when merging",
    )
    parser.add_argument(
        "--grpo",
        action="store_true",
        help="Run GRPO after supervised training",
    )

    args = parser.parse_args()

    # Check HF token
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        print("[ERROR] HF_TOKEN environment variable is not set.")
        print("   Get a token at: https://huggingface.co/settings/tokens")
        print("   Then run: export HF_TOKEN=your_token")
        sys.exit(1)

    # Detect GPUs
    gpus = mm.detect_gpus()
    if not gpus:
        print("[ERROR] No NVIDIA GPU with CUDA detected. Training requires a GPU.")
        sys.exit(1)

    print(f"[INFO] GPU detected: {gpus[0]['name']} | "
          f"Free VRAM: {gpus[0]['free_vram_mb']} MB | "
          f"SM: {gpus[0]['compute_cap']}")

    print(f"[INFO] Starting training...")
    print(f"   Model: {args.model}")
    print(f"   Data:  {args.data}")
    print(f"   Out:   {args.out}")
    print(f"   Steps: {args.steps}")
    print(f"   LoRA r: {args.lora_r}")
    print()

    # Run training
    result = mm.train(
        model=args.model,
        data=args.data,
        out=args.out,
        steps=args.steps,
        epochs=args.epochs,
        seed=args.seed,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        max_seq_len=args.max_seq_len,
        gradient_checkpointing=args.gradient_checkpointing,
        merge=args.merge,
        grow_layers=args.grow_layers,
        val_split=args.val_split,
        grpo=args.grpo,
    )

    print()
    print("[TRAINING COMPLETE]")
    print(f"   Steps: {result['steps']}")
    print(f"   Total tokens: {result['total_tokens']:,}")
    print(f"   Telemetry: {result['telemetry']}")
    print(f"   Output dir: {args.out}")

    # Show final loss
    tele_path = Path(args.out) / "telemetry.jsonl"
    if tele_path.exists():
        losses = []
        with tele_path.open(encoding="utf-8") as f:
            for line in f:
                import json
                rec = json.loads(line)
                losses.append(rec["loss"])
        if losses:
            print(f"   Final loss: {losses[-1]:.4f}")
            print(f"   Best loss:  {min(losses):.4f}")

    print()
    print("[DONE]")


if __name__ == "__main__":
    main()

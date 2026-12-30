#!/usr/bin/env python3
"""Compare a base model against a merged XDP-Forge model on fixed prompts."""

import argparse
import json
from pathlib import Path

DEFAULT_PROMPTS = [
    "Explain quantum computing in one sentence.",
    "Write a Python function to reverse a string.",
    "ما هي عاصمة السعودية؟",
    "def fibonacci(n):",
    "Summarize the difference between supervised learning and reinforcement learning.",
]


def load_model(model_dir: str, device: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=dtype).to(device)
    model.eval()
    return tok, model


def generate(tok, model, prompt: str, device: str, max_new_tokens: int) -> str:
    import torch

    inputs = tok(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
        )
    gen_ids = out[0][inputs["input_ids"].shape[1] :]
    return tok.decode(gen_ids, skip_special_tokens=True).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare base vs merged model outputs")
    parser.add_argument("--base", required=True, help="Base model directory or HF repo")
    parser.add_argument("--merged", required=True, help="Merged model directory")
    parser.add_argument("--out", default="runs/eval_compare.jsonl", help="Output JSONL path")
    parser.add_argument("--max-new-tokens", type=int, default=96)
    args = parser.parse_args()

    import torch

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"[eval] device={device}")

    base_tok, base_model = load_model(args.base, device)
    merged_tok, merged_model = load_model(args.merged, device)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for i, prompt in enumerate(DEFAULT_PROMPTS, 1):
            base_out = generate(base_tok, base_model, prompt, device, args.max_new_tokens)
            merged_out = generate(merged_tok, merged_model, prompt, device, args.max_new_tokens)
            rec = {"index": i, "prompt": prompt, "base": base_out, "merged": merged_out}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"\n--- Prompt {i}: {prompt} ---")
            print(f"[BASE]   {base_out}")
            print(f"[MERGED] {merged_out}")

    print(f"\n[eval] Saved comparison -> {out_path}")


if __name__ == "__main__":
    main()

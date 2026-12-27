#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pipeline/verify_merge.py: checks that merging LoRA into the base is faithful.

Two independent checks:
  1) tensor level: merged W == W_base + (alpha/r) * B @ A for every LoRA target.
  2) output level: logits of the merged model == logits of the base model with the LoRA applied
     as forward hooks (x -> W x + (alpha/r) * B(A x)), which never touches the merge code.
If either fails, every evaluation of the merged model is wrong. Run this before trusting `after`.

  python pipeline/verify_merge.py --base models/base --merged models/merged \
      --adapter runs/train/lora_adapter.safetensors --alpha 32 --rank 16
"""
import argparse
import sys

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer


def lora_targets(adapter):
    """{module_prefix: (A, B)} for every lora_A/lora_B pair, e.g. 'model.layers.0.self_attn.q_proj'."""
    sd = load_file(adapter)
    out = {}
    for k in sd:
        if k.endswith(".lora_A.weight"):
            prefix = k[: -len(".lora_A.weight")]
            out[prefix] = (sd[k].float(), sd[k[: -len(".lora_A.weight")] + ".lora_B.weight"].float())
    return out


def check_tensors(base_dir, merged_dir, targets, scale, tol):
    base = load_file(f"{base_dir}/model.safetensors")
    with safe_open(f"{merged_dir}/model.safetensors", framework="pt") as f:
        merged_keys = set(f.keys())
        worst = 0.0
        for prefix, (A, B) in targets.items():
            wname = prefix + ".weight"
            if wname not in merged_keys:
                print(f"MISSING in merged: {wname}")
                return False
            expect = base[wname].float() + scale * (B @ A)
            got = f.get_tensor(wname).float()
            err = (expect - got).abs().max().item()
            worst = max(worst, err)
    print(f"[tensors] {len(targets)} targets, max |merged - expected| = {worst:.3e}")
    return worst <= tol


def check_logits(base_dir, merged_dir, targets, scale, tol):
    tok = AutoTokenizer.from_pretrained(base_dir)
    model = AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.float32).eval()
    mods = dict(model.named_modules())
    handles = []
    for prefix, (A, B) in targets.items():
        mod = mods[prefix]

        def hook(m, inputs, output, A=A, B=B):
            x = inputs[0].float()
            delta = scale * ((x @ A.T) @ B.T)
            return output + delta.to(output.dtype)

        handles.append(mod.register_forward_hook(hook))
    ids = tok("The quick brown fox jumps over the lazy dog. Verification sentence.", return_tensors="pt").input_ids
    with torch.no_grad():
        lora_logits = model(ids).logits
    for h in handles:
        h.remove()

    merged = AutoModelForCausalLM.from_pretrained(merged_dir, dtype=torch.float32).eval()
    with torch.no_grad():
        merged_logits = merged(ids).logits
    diff = (lora_logits - merged_logits).abs().max().item()
    print(f"[logits]  max |merged - lora-forward| = {diff:.3e}")
    return diff <= tol


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--merged", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--tol-tensor", type=float, default=1e-3)
    ap.add_argument("--tol-logits", type=float, default=1e-2)
    args = ap.parse_args()
    scale = args.alpha / args.rank
    targets = lora_targets(args.adapter)
    if not targets:
        sys.exit("no lora_A/lora_B pairs found in adapter")
    ok1 = check_tensors(args.base, args.merged, targets, scale, args.tol_tensor)
    ok2 = check_logits(args.base, args.merged, targets, scale, args.tol_logits)
    print("MERGE VERIFIED" if ok1 and ok2 else "MERGE MISMATCH: do not trust `after` evaluations")
    sys.exit(0 if ok1 and ok2 else 2)

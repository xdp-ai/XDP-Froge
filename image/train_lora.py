#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""train_lora.py: LoRA fine-tuning of a Stable Diffusion UNet on (image, caption) pairs.

STATUS: written but NOT executed in this environment (no GPU, no weights, no image data).
Validate with --dry-run first: it checks the manifest and counts pairs without loading torch.

Frozen: VAE, text encoder, scheduler. Trained: LoRA adapters on the UNet attention layers only.
Manifest (jsonl): {"image": "path.jpg", "caption": "text"}

  python3 image/train_lora.py --manifest data/diffusion/pairs.jsonl --dry-run
  python3 image/train_lora.py --manifest data/diffusion/pairs.jsonl \
      --base stable-diffusion-v1-5/stable-diffusion-v1-5 --out runs/diffusion --steps 2000
"""
import argparse
import json
import os
import random
import sys
from pathlib import Path


def read_manifest(path):
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if not r.get("image") or not r.get("caption"):
            continue
        if not os.path.isfile(r["image"]):
            continue
        rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--base", default="stable-diffusion-v1-5/stable-diffusion-v1-5")
    ap.add_argument("--out", default="runs/diffusion")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--resolution", type=int, default=512)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    rows = read_manifest(a.manifest)
    print(f"valid pairs: {len(rows)}")
    if len(rows) < 20:
        sys.exit("too few valid pairs (need at least 20); check image paths in the manifest")
    if a.dry_run:
        print("dry-run OK: manifest is usable; no training was started")
        return

    import torch
    import torch.nn.functional as F
    from PIL import Image
    import torchvision.transforms as T
    from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
    from transformers import CLIPTextModel, CLIPTokenizer
    from peft import LoraConfig, get_peft_model_state_dict
    from peft import inject_adapter_in_model

    dev = "cuda"
    tok = CLIPTokenizer.from_pretrained(a.base, subfolder="tokenizer")
    te = CLIPTextModel.from_pretrained(a.base, subfolder="text_encoder", dtype=torch.float16).to(dev).eval()
    vae = AutoencoderKL.from_pretrained(a.base, subfolder="vae", dtype=torch.float16).to(dev).eval()
    unet = UNet2DConditionModel.from_pretrained(a.base, subfolder="unet", dtype=torch.float32).to(dev)
    sched = DDPMScheduler.from_pretrained(a.base, subfolder="scheduler")
    te.requires_grad_(False); vae.requires_grad_(False); unet.requires_grad_(False)

    cfg = LoraConfig(r=a.rank, lora_alpha=a.rank, init_lora_weights="gaussian",
                     target_modules=["to_k", "to_q", "to_v", "to_out.0"])
    inject_adapter_in_model(cfg, unet)
    params = [p for p in unet.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr)
    tf = T.Compose([T.Resize(a.resolution), T.CenterCrop(a.resolution), T.ToTensor(), T.Normalize([0.5] * 3, [0.5] * 3)])
    unet.enable_gradient_checkpointing() if hasattr(unet, "enable_gradient_checkpointing") else None

    for step in range(a.steps):
        r = random.choice(rows)
        img = tf(Image.open(r["image"]).convert("RGB"))[None].to(dev, torch.float16)
        ids = tok(r["caption"], padding="max_length", max_length=77, truncation=True, return_tensors="pt").input_ids.to(dev)
        with torch.no_grad():
            latents = vae.encode(img).latent_dist.sample() * vae.config.scaling_factor
            cond = te(ids)[0].float()
        noise = torch.randn_like(latents).float()
        t = torch.randint(0, sched.config.num_train_timesteps, (1,), device=dev)
        noisy = sched.add_noise(latents.float(), noise, t)
        with torch.autocast("cuda", dtype=torch.float16):
            pred = unet(noisy, t, encoder_hidden_states=cond).sample
        loss = F.mse_loss(pred.float(), noise)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        if step % 100 == 0:
            print(f"step {step} loss {loss.item():.4f}", flush=True)

    os.makedirs(a.out, exist_ok=True)
    from safetensors.torch import save_file
    lora = {k: v.detach().cpu() for k, v in get_peft_model_state_dict(unet).items()}
    save_file(lora, os.path.join(a.out, "unet_lora.safetensors"))
    print("saved", os.path.join(a.out, "unet_lora.safetensors"))


if __name__ == "__main__":
    main()

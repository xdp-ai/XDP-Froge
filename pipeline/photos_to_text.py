#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pipeline/photos_to_text.py: turns a folder of photos into a text dataset with a vision-language model.

Automatically shards captioning across all available CUDA GPUs (e.g. 2x Tesla T4 on Kaggle).

  python pipeline/photos_to_text.py --photos data/photos --out data/photos_captions.jsonl \
      --model Qwen/Qwen2-VL-2B-Instruct
"""
import argparse
import gc
import json
import subprocess
import sys
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

EXTS = {".jpg", ".jpeg", ".png", ".webp"}
PROMPT = "Describe this photo in detail: the subjects, setting, colours, actions and any visible text."


def _run_worker(files, out_path: Path, model_name: str, device: str, max_new_tokens: int, min_chars: int):
    use_cuda = device.startswith("cuda") and torch.cuda.is_available()
    dtype = torch.float16 if use_cuda else torch.float32
    model = Qwen2VLForConditionalGeneration.from_pretrained(model_name, torch_dtype=dtype).eval()
    if use_cuda:
        model = model.to(device)
    proc = AutoProcessor.from_pretrained(model_name)

    kept = 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for img_path in files:
            img = Image.open(img_path).convert("RGB")
            msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
            prompt = proc.apply_chat_template(msgs, add_generation_prompt=True)
            inputs = proc(text=[prompt], images=[img], return_tensors="pt")
            if use_cuda:
                inputs = inputs.to(device)
            with torch.no_grad():
                ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
            caption = proc.batch_decode(ids[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0].strip()
            if len(caption) < min_chars:
                continue
            # "path" links each caption to its image, so the vision stage can pair them exactly.
            f.write(json.dumps({"path": str(img_path), "text": f"Photo {img_path.name}: {caption}"},
                               ensure_ascii=False) + "\n")
            kept += 1
    print(f"[{device}] OK: {kept}/{len(files)} captions written to {out_path}", flush=True)
    del model, proc
    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()
    return kept


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--photos", required=True)
    p.add_argument("--index", default=None, help="jsonl from `mymodel index-photos` (recommended)")
    p.add_argument("--out", required=True)
    p.add_argument("--model", required=True, help="vision-language model repo id (org/repo)")
    p.add_argument("--max-new-tokens", type=int, default=160)
    p.add_argument("--min-chars", type=int, default=80, help="drop captions shorter than this")
    p.add_argument("--device", default=None, help="internal: e.g. cuda:0, cuda:1, cpu")
    p.add_argument("--shard-idx", type=int, default=0, help="internal: shard index")
    p.add_argument("--num-shards", type=int, default=1, help="internal: total shards")
    a = p.parse_args()

    if a.index:
        # Index written by `mymodel index-photos`: unique images only, already hashed.
        files = [Path(json.loads(l)["path"]) for l in Path(a.index).read_text(encoding="utf-8").splitlines() if l.strip()]
    else:
        files = sorted(f for f in Path(a.photos).rglob("*") if f.suffix.lower() in EXTS)
    if not files:
        raise SystemExit(f"STOP: no images found under {a.photos}")

    out = Path(a.out)
    # Worker mode (explicit device or single shard)
    if a.device is not None or a.num_shards > 1:
        shard_files = files[a.shard_idx::a.num_shards]
        device = a.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        _run_worker(shard_files, out, a.model, device, a.max_new_tokens, a.min_chars)
        return

    num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if num_gpus <= 1:
        device = "cuda:0" if num_gpus == 1 else "cpu"
        kept = _run_worker(files, out, a.model, device, a.max_new_tokens, a.min_chars)
        if kept == 0:
            raise SystemExit("STOP: no caption passed --min-chars.")
        return

    # Multi-GPU mode: launch one worker subprocess per CUDA device in parallel.
    print(f"[MULTI-GPU] detected {num_gpus} CUDA GPUs; captioning {len(files)} images in parallel...", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    parts = [out.with_suffix(f"{out.suffix}.part{i}") for i in range(num_gpus)]
    procs = []
    for i in range(num_gpus):
        cmd = [
            sys.executable, __file__,
            "--photos", a.photos,
            "--out", str(parts[i]),
            "--model", a.model,
            "--max-new-tokens", str(a.max_new_tokens),
            "--min-chars", str(a.min_chars),
            "--device", f"cuda:{i}",
            "--shard-idx", str(i),
            "--num-shards", str(num_gpus),
        ]
        if a.index:
            cmd.extend(["--index", a.index])
        procs.append(subprocess.Popen(cmd))

    failed = [i for i, proc in enumerate(procs) if proc.wait() != 0]
    if failed:
        raise SystemExit(f"STOP: caption worker(s) failed on GPU(s): {failed}")

    kept = 0
    with out.open("w", encoding="utf-8") as fout:
        for part in parts:
            if part.is_file():
                for line in part.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        fout.write(line + "\n")
                        kept += 1
                part.unlink(missing_ok=True)
    print(f"OK: {kept}/{len(files)} captions written to {out} (using {num_gpus} GPUs)", flush=True)
    if kept == 0:
        raise SystemExit("STOP: no caption passed --min-chars.")


if __name__ == "__main__":
    main()

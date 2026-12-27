#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pipeline/extract_vision_features.py: stage A, step 1. Runs a FROZEN vision encoder once over every
captioned image and stores the features, so the trainer never decodes an image.

Inputs : captions jsonl from photos_to_text.py  ({"path": ..., "text": ...})
Outputs: <out>/vision_features.f16  little-endian float16, shape [N, DIM], one row per pair
         <out>/vision_pairs.jsonl   row i -> {"path", "text"}, same order as the features
         <out>/vision_manifest.json sha256 of both files, encoder name, dim, counts (frozen)

  python pipeline/extract_vision_features.py --captions data/photos_captions.jsonl \
      --out data/vision --encoder google/siglip-base-patch16-224
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, SiglipVisionModel


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--captions", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--encoder", default="google/siglip-base-patch16-224")
    ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()

    pairs = []
    for line in Path(a.captions).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if "path" not in row or not Path(row["path"]).exists():
            continue  # captions without a readable image cannot be paired
        pairs.append(row)
    if not pairs:
        raise SystemExit("STOP: no caption rows with a readable image path")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    proc = AutoImageProcessor.from_pretrained(a.encoder)
    enc = SiglipVisionModel.from_pretrained(a.encoder, torch_dtype=torch.float16 if device == "cuda" else torch.float32)
    enc = enc.to(device).eval()  # frozen: no gradients, no optimizer

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    feats_path = out / "vision_features.f16"
    dim = enc.config.hidden_size
    with feats_path.open("wb") as f, torch.no_grad():
        for i in range(0, len(pairs), a.batch):
            batch = pairs[i:i + a.batch]
            imgs = [Image.open(r["path"]).convert("RGB") for r in batch]
            px = proc(images=imgs, return_tensors="pt").pixel_values.to(device, enc.dtype)
            pooled = enc(pixel_values=px).pooler_output.float().cpu().numpy().astype("<f2")
            f.write(pooled.tobytes())

    (out / "vision_pairs.jsonl").write_text(
        "".join(json.dumps({"path": r["path"], "text": r["text"]}, ensure_ascii=False) + "\n" for r in pairs),
        encoding="utf-8")
    manifest = {
        "schema": "mymodel.vision.v1", "encoder": a.encoder, "dim": dim, "dtype": "f16_le",
        "rows": len(pairs), "features_sha256": sha256(feats_path),
        "pairs_sha256": sha256(out / "vision_pairs.jsonl"), "frozen": True,
    }
    (out / "vision_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"OK: {len(pairs)} features of dim {dim} -> {feats_path}")


if __name__ == "__main__":
    main()

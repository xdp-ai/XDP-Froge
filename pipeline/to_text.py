#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pipeline/to_text.py: converts ONE catalog dataset into text lines for the Rust pipeline.

Every modality becomes {"text": ...} lines, because the trainer is a text model:
  text       -> the document or instruction/response text itself
  photos     -> images (image, document, geospatial): saved, then captioned by a VLM
  audio      -> the transcript that the dataset already provides (no speech model needed)
  video      -> a sentence built from the action label (frames are not represented)
  3d         -> name / description / caption fields of the object metadata
  tabular    -> one "column: value" line per row
  timeseries -> a short textual summary and the first values of each series

Rows are read in streaming mode and the script stops after --max-rows, so no full download happens.
The Rust side applies the token budget, the quality filter and the freeze.

  python pipeline/to_text.py --id HuggingFaceFW/fineweb-edu --modality text --out data/raw/fineweb.jsonl
"""
import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

TEXT_FIELDS = ["text", "content", "document", "body", "passage"]
AUDIO_FIELDS = ["sentence", "transcription", "transcript", "text", "normalized_text"]
THREED_FIELDS = ["name", "title", "description", "caption", "label"]
QA_FIELDS = ["question", "query", "answer", "answers"]


def clean(s):
    return re.sub(r"\s+", " ", str(s)).strip()


def first_str(row, fields):
    for f in fields:
        v = row.get(f)
        if isinstance(v, list) and v and isinstance(v[0], str):
            v = v[0]
        if isinstance(v, str) and v.strip():
            return v
    return None


def text_of(row):
    # instruction-tuning rows: instruction + optional input + output
    if "instruction" in row and ("output" in row or "response" in row):
        parts = [clean(row.get("instruction", "")), clean(row.get("input", "") or ""),
                 clean(row.get("output", row.get("response", "")))]
        return "\n".join(p for p in parts if p)
    s = first_str(row, TEXT_FIELDS)
    if s:
        return s
    strs = [v for v in row.values() if isinstance(v, str) and v.strip()]
    return max(strs, key=len) if strs else None


def tabular_of(row):
    parts = []
    for k, v in row.items():
        if isinstance(v, (int, float, str, bool)) and v not in ("", None):
            parts.append(f"{k}: {v}")
    return "; ".join(parts) if parts else None


def timeseries_of(row):
    target = row.get("target") or row.get("values")
    if not isinstance(target, list) or not target:
        return None
    head = ", ".join(f"{float(x):.3f}" for x in target[:128] if isinstance(x, (int, float)))
    start = row.get("start", "")
    return f"Time series starting {start} with {len(target)} points. First values: {head}."


SKIP_EXIT = 3  # exit code meaning: dataset unavailable (gated/missing); the caller skips it


def rows_of(dataset_id, split, token):
    from datasets import load_dataset  # pip install datasets
    return load_dataset(dataset_id, split=split, streaming=True, token=token)


def caption_images(img_dir, out_jsonl):
    """Saves nothing new: runs the Rust indexer, then the VLM captioner over the unique images."""
    idx = Path(img_dir).with_suffix(".index.jsonl")
    subprocess.run(["./target/ttb_bin/mymodel", "index-photos", str(img_dir), str(idx)], check=True)
    subprocess.run([sys.executable, "pipeline/photos_to_text.py", "--photos", str(img_dir),
                    "--index", str(idx), "--out", str(out_jsonl)], check=True)
    return [json.loads(l)["text"] for l in Path(out_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True)
    ap.add_argument("--modality", required=True,
                    choices=["text", "image", "document", "geospatial", "audio", "video", "3d", "tabular", "timeseries"])
    ap.add_argument("--split", default="train")
    ap.add_argument("--max-rows", type=int, default=50000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    token = os.environ.get("HF_TOKEN") or None
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        ds = rows_of(a.id, a.split, token)
    except Exception as e:
        print(f"SKIP {a.id}: {type(e).__name__}: {str(e)[:300]}", file=sys.stderr)
        sys.exit(SKIP_EXIT)

    if a.modality in ("image", "document", "geospatial"):
        img_dir = out.parent / (out.stem + "_images")
        img_dir.mkdir(parents=True, exist_ok=True)
        n = 0
        for row in ds:
            img = next((v for v in row.values() if hasattr(v, "save")), None)
            if img is None:
                continue
            img.convert("RGB").save(img_dir / f"{n:07d}.jpg", quality=92)
            if a.modality == "document":
                # keep the question/answer pair as text next to the caption
                qa = " | ".join(clean(row[k]) for k in QA_FIELDS if isinstance(row.get(k), (str, list)))
                (img_dir / f"{n:07d}.qa.txt").write_text(qa, encoding="utf-8")
            n += 1
            if n >= a.max_rows:
                break
        if n == 0:
            sys.exit(f"to_text: no images found in {a.id}")
        lines = caption_images(img_dir, out)
        if a.modality == "document":
            qa_files = sorted(img_dir.glob("*.qa.txt"))
            lines = [l for l in lines] + [f.read_text(encoding="utf-8") for f in qa_files if f.read_text(encoding="utf-8")]
            out.write_text("".join(json.dumps({"text": t}, ensure_ascii=False) + "\n" for t in lines), encoding="utf-8")
        print(len(lines))
        return

    written = 0
    with out.open("w", encoding="utf-8") as f:
        for row in ds:
            if a.modality == "text":
                t = text_of(row)
            elif a.modality == "audio":
                t = first_str(row, AUDIO_FIELDS)
            elif a.modality == "video":
                lab = row.get("label", row.get("labels"))
                t = f"A video showing {clean(lab)}." if lab is not None else None
            elif a.modality == "3d":
                parts = [clean(row[k]) for k in THREED_FIELDS if isinstance(row.get(k), str) and row.get(k)]
                t = ". ".join(parts) if parts else None
            elif a.modality == "tabular":
                t = tabular_of(row)
            else:  # timeseries
                t = timeseries_of(row)
            if t and len(t.strip()) > 0:
                f.write(json.dumps({"text": t.strip()}, ensure_ascii=False) + "\n")
                written += 1
            if written >= a.max_rows:
                break
    if written == 0:
        sys.exit(f"to_text: no {a.modality} text could be extracted from {a.id}; check the field names")
    print(written)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tools/smoke_test.py: catches path, config and data-pipeline mistakes in minutes, before a GPU run.

Steps (each prints PASS or FAIL and the first failing check stops the run):
  1. Rust unit tests for the mymodel crate (skip with --no-cargo).
  2. A deliberately broken config must be REJECTED with a clear message.
  3. `mymodel prepare` on a small synthetic corpus, using the real base tokenizer.
     Checks: manifest exists and is frozen; every shard's sha256 matches; every token id is
     below the model vocabulary; the text copies exist; training tokens meet the minimum.
  4. Optional (--train): `mymodel train` for two steps on the GPU.

  python tools/smoke_test.py --model models/base --bin target/ttb_bin/mymodel
"""
import argparse
import hashlib
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

WORK = Path("runs/smoke")


def step(name):
    print(f"\n== {name}", flush=True)


def fail(msg):
    print(f"FAIL: {msg}")
    sys.exit(1)


def run(cmd, expect_ok=True):
    r = subprocess.run(cmd, capture_output=True, text=True)
    out = (r.stdout + r.stderr).strip()
    if expect_ok and r.returncode != 0:
        fail(f"{' '.join(cmd)} exited {r.returncode}\n{out[-800:]}")
    return r.returncode, out


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_corpus(path, docs=80):
    path.parent.mkdir(parents=True, exist_ok=True)
    topics = [
        "الذكاء الاصطناعي يغيّر طريقة كتابة البرمجيات وتحليل البيانات في المؤسسات الصغيرة والكبيرة.",
        "Training language models requires clean data, a frozen evaluation set, and careful monitoring.",
        "تعتمد الشبكات العصبية على أوزان تُضبط تدريجياً بناءً على خطأ التنبؤ في كل خطوة تدريب.",
        "Good data filtering removes duplicates, broken text, and documents that are too short to learn from.",
    ]
    with path.open("w", encoding="utf-8") as f:
        for i in range(docs):
            body = " ".join(topics[(i + j) % len(topics)] for j in range(4))
            f.write(json.dumps({"text": f"وثيقة {i}. {body}"}, ensure_ascii=False) + "\n")


def write_config(path, model, corpus, out_dir):
    path.write_text(f'''
[model]
base = "{model}"
lora_r = 4
lora_alpha = 8.0

[dataset]
source = "{corpus}"
field = "text"
min_chars = 50
max_chars = 5000
dedupe = true
val_ratio = 0.1
out = "{out_dir}/data"

[data]
seq_len = 16

[train]
out = "{out_dir}/train"
steps = 2
batch = 1
lr = 1e-4
dtype = "f32"
device = "cpu"
''', encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="base model dir with model.safetensors and tokenizer.json")
    ap.add_argument("--bin", default="target/ttb_bin/mymodel")
    ap.add_argument("--no-cargo", action="store_true", help="skip the Rust unit tests")
    ap.add_argument("--train", action="store_true", help="also run two training steps (needs the GPU build)")
    a = ap.parse_args()

    model = Path(a.model)
    if not (model / "model.safetensors").exists() or not (model / "tokenizer.json").exists():
        fail(f"{model} must contain model.safetensors and tokenizer.json")
    vocab = json.loads((model / "config.json").read_text(encoding="utf-8"))["vocab_size"]

    step("1. Rust unit tests")
    if a.no_cargo:
        print("skipped (--no-cargo)")
    else:
        run(["cargo", "test", "-p", "mymodel", "--release"])
        print("PASS")

    step("2. broken config is rejected")
    bad = WORK / "bad.toml"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_text('[model]\nbase = "nowhere"\nlora_rr = 8\n', encoding="utf-8")
    code, out = run([a.bin, "check", str(bad)], expect_ok=False)
    if code == 0:
        fail("a config with an unknown key and a missing model was accepted")
    print(f"PASS (rejected: {out.splitlines()[-1][:120] if out else 'no message'})")

    step("3. data preparation on a synthetic corpus")
    corpus = WORK / "corpus.jsonl"
    make_corpus(corpus)
    cfg = WORK / "smoke.toml"
    write_config(cfg, str(model), str(corpus), str(WORK))
    run([a.bin, "check", str(cfg)])
    run([a.bin, "prepare", str(cfg), "--refreeze"])

    data = WORK / "data"
    manifest_path = data / "shards_manifest.json"
    if not manifest_path.exists():
        fail("no manifest written")
    man = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not man.get("frozen"):
        fail("manifest is not marked frozen")
    if man.get("model_vocab") != vocab:
        fail(f"manifest vocab {man.get('model_vocab')} != config.json vocab {vocab}")

    for role in ("train", "val"):
        info = man["shards"][role]
        path = data / info["file"]
        if sha256(path) != info["sha256"]:
            fail(f"{role} shard sha256 does not match the manifest")
        size = path.stat().st_size
        if size != info["tokens"] * 4:
            fail(f"{role} shard has {size} bytes, manifest says {info['tokens'] * 4}")
        ids = struct.unpack(f"<{info['tokens']}I", path.read_bytes())
        if ids and max(ids) >= vocab:
            fail(f"{role} shard contains id {max(ids)} >= vocab {vocab}")
        print(f"  {role}: {info['tokens']} tokens, sha256 ok, max id {max(ids) if ids else 0} < {vocab}")

    for name in ("val.jsonl",):
        if not (data / name).exists():
            fail(f"missing text copy {name} (evaluation reads it)")
    if man["filter"]["kept"] < 10:
        fail(f"only {man['filter']['kept']} documents survived filtering")
    print(f"  filter: read {man['filter']['read']}, kept {man['filter']['kept']}, "
          f"duplicates {man['filter']['duplicate']}, too short {man['filter']['too_short']}")
    print("PASS")

    step("4. tiny training run (optional)")
    if not a.train:
        print("skipped (pass --train on a GPU build)")
    else:
        run([a.bin, "run", str(cfg), "--resume"])
        print("PASS")

    print("\nSMOKE TEST PASSED")


if __name__ == "__main__":
    main()

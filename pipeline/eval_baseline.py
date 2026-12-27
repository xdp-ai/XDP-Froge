#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pipeline/eval_baseline.py: average next-token loss on two frozen sets.

  task    : data/prepared/val.jsonl      (did the model learn the new task?)
  general : data/prepared/general.jsonl  (did it forget general text?)

Run once on the base model (the baseline) and once on the merged model after training.
Forgetting = general_after - general_before. Results are appended to a JSON file so the
two runs can be compared.

  python pipeline/eval_baseline.py --model models/base --label base --out runs/eval.json
  python pipeline/eval_baseline.py --model models/merged --label after --out runs/eval.json
"""
import argparse
import json
import math
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def mean_nll(model, tok, texts, max_len, device):
    total, count = 0.0, 0
    model.eval()
    with torch.no_grad():
        for t in texts:
            ids = tok(t, return_tensors="pt", truncation=True, max_length=max_len).input_ids.to(device)
            if ids.shape[1] < 2:
                continue
            loss = model(ids, labels=ids).loss.float().item()
            if math.isfinite(loss):
                total += loss
                count += 1
    return total / max(count, 1), count


def load_texts(path):
    return [json.loads(l)["text"] for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--task", default="data/prepared/val.jsonl")
    p.add_argument("--general", default="data/prepared/general.jsonl")
    p.add_argument("--max-len", type=int, default=512)
    p.add_argument("--out", default="runs/eval.json")
    a = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model)
    # FP32 always: fp16 can overflow on some architectures (measured on T4), which would corrupt the baseline.
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).to(device)

    task_loss, n_task = mean_nll(model, tok, load_texts(a.task), a.max_len, device)
    gen_loss, n_gen = mean_nll(model, tok, load_texts(a.general), a.max_len, device)

    res_path = Path(a.out)
    res_path.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(res_path.read_text(encoding="utf-8")) if res_path.exists() else {}
    data[a.label] = {"model": a.model, "task_loss": task_loss, "general_loss": gen_loss,
                     "task_docs": n_task, "general_docs": n_gen}
    if "base" in data and "after" in data:
        data["comparison"] = {
            "task_gain": data["base"]["task_loss"] - data["after"]["task_loss"],
            "forgetting": data["after"]["general_loss"] - data["base"]["general_loss"],
        }
    res_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(data[a.label], ensure_ascii=False, indent=2))
    if "comparison" in data:
        c = data["comparison"]
        print(f"task gain = {c['task_gain']:+.4f} | forgetting = {c['forgetting']:+.4f} "
              "(forgetting > 0.05 means the model lost general ability)")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""clean_dataset.py: turns logged conversations into clean, split training data.

Rules (each dropped row is counted with its reason in the report):
  * only turns rated GOOD are kept (BAD is dropped; unrated only with --include-unrated)
  * redaction is applied again; any row that still contains a secret pattern is dropped
  * length limits, empty or identical query/answer, exact and near duplicates removed
  * grounded answers must pass the constitution citation check
  * category tags (code, plan, project, reasoning, chat) for per-category tracking
  * a stratified validation split is held out and never used for training

Outputs in --out (default data/learn):
  train.jsonl, val.jsonl   {"text": ChatML}   (same format as prepare_chat.py)
  report.json              counts, drops by reason, categories
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "learn"))
sys.path.insert(0, str(ROOT / "xdpai"))
from conversation_log import redact, LOG_DIR  # noqa: E402
from reward import reward  # noqa: E402

SECRET_RX = re.compile(r"hf_[A-Za-z0-9]{20,}|\[REDACTED|@[\w-]+\.[\w.]+")
CATEGORY_KEYS = {
    "code": ["python", "كود", "برمج", "function", "دالة", "script", "سكربت", "bug", "خطأ برمجي", "class"],
    "plan": ["خطة", "plan", "خطط", "جدول زمني", "milestone", "roadmap"],
    "project": ["مشروع", "project", "تطبيق", "app", "نظام"],
    "reasoning": ["لماذا", "why", "استنتج", "حلل", "reason", "خطوة بخطوة", "step by step"],
}
MIN_Q, MAX_Q, MIN_A, MAX_A = 3, 2000, 20, 6000


def category(text: str) -> str:
    low = text.lower()
    for cat, keys in CATEGORY_KEYS.items():
        if any(k in low for k in keys):
            return cat
    return "chat"


def load_turns(log_dir: Path):
    turns, ratings = {}, {}
    for f in sorted(log_dir.glob("*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("type") == "turn":
                turns[r["id"]] = r
            elif r.get("type") == "rating":
                ratings[r["id"]] = r["rating"]          # last rating wins
    return turns, ratings


def chatml(q: str, a: str) -> str:
    return f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n{a}<|im_end|>\n"


def clean(turns, ratings, include_unrated=False, constitution=None):
    rows, drops = [], collections.Counter()
    seen_exact, seen_prefix = set(), set()
    for tid, t in turns.items():
        rating = ratings.get(tid)
        if rating == "bad":
            drops["rated_bad"] += 1; continue
        if rating is None and not include_unrated:
            drops["unrated"] += 1; continue
        q, a = redact(t.get("query", "")).strip(), redact(t.get("answer", "")).strip()
        if SECRET_RX.search(q) or SECRET_RX.search(a):
            drops["secret_left"] += 1; continue
        if not (MIN_Q <= len(q) <= MAX_Q):
            drops["query_length"] += 1; continue
        if not (MIN_A <= len(a) <= MAX_A):
            drops["answer_length"] += 1; continue
        if q.lower() == a.lower():
            drops["query_equals_answer"] += 1; continue
        score, why = reward(category(q), a, rating)
        if score < 0.5:
            drops[why if why != 'ok' else 'low_reward'] += 1; continue
        if constitution is not None and t.get("sources", 0) > 0:
            if constitution.check_answer(a, int(t["sources"])):
                drops["constitution"] += 1; continue
        key = hashlib.md5(f"{q}\n{a}".encode("utf-8")).hexdigest()
        if key in seen_exact:
            drops["duplicate_exact"] += 1; continue
        prefix = q.lower()[:80]
        if prefix in seen_prefix:
            drops["duplicate_query"] += 1; continue
        seen_exact.add(key); seen_prefix.add(prefix)
        rows.append({"cat": category(q), "text": chatml(q, a)})
    return rows, drops


def split(rows, val_fraction, seed=0):
    rng = random.Random(seed)
    by_cat = collections.defaultdict(list)
    for r in rows:
        by_cat[r["cat"]].append(r)
    train, val = [], []
    for cat, items in by_cat.items():
        rng.shuffle(items)
        n_val = max(1, round(len(items) * val_fraction)) if len(items) >= 10 else 0
        val += items[:n_val]; train += items[n_val:]
    rng.shuffle(train)
    return train, val


def main():
    ap = argparse.ArgumentParser(description="Clean logged conversations into training data")
    ap.add_argument("--logs", default=str(LOG_DIR))
    ap.add_argument("--out", default=str(ROOT / "data" / "learn"))
    ap.add_argument("--val-fraction", type=float, default=0.1)
    ap.add_argument("--include-unrated", action="store_true")
    a = ap.parse_args()

    turns, ratings = load_turns(Path(a.logs))
    constitution = None
    try:
        from constitution import Constitution
        constitution = Constitution()
    except Exception:
        pass
    rows, drops = clean(turns, ratings, a.include_unrated, constitution)
    train, val = split(rows, a.val_fraction)

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for name, part in (("train.jsonl", train), ("val.jsonl", val)):
        with open(out / name, "w", encoding="utf-8") as f:
            for r in part:
                f.write(json.dumps({"text": r["text"]}, ensure_ascii=False) + "\n")
    report = {"turns": len(turns), "rated": len(ratings), "kept": len(rows),
              "train": len(train), "val": len(val), "dropped": dict(drops),
              "categories": dict(collections.Counter(r["cat"] for r in rows))}
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

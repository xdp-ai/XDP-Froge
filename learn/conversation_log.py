#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""conversation_log.py: records every chat turn and your rating (good / bad).

Stored one JSON object per line in data/conversations/<YYYY-MM-DD>.jsonl:
  {"type":"turn", "id", "ts", "session", "query", "answer", "model", "sources", "violations"}
  {"type":"rating", "id", "ts", "rating": "good"|"bad", "note"}
Secrets and personal identifiers are redacted BEFORE anything is written.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = ROOT / "data" / "conversations"

_REDACT = [
    (re.compile(r"hf_[A-Za-z0-9]{20,}"), "[REDACTED_TOKEN]"),
    (re.compile(r"\b[A-Za-z0-9_\-]{32,}\b"), "[REDACTED_KEY]"),
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "[REDACTED_EMAIL]"),
    (re.compile(r"\+?\d[\d\s\-]{8,}\d"), "[REDACTED_NUMBER]"),
]


def redact(text: str) -> str:
    out = text or ""
    for rx, repl in _REDACT:
        out = rx.sub(repl, out)
    return out


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _file(day: str | None = None) -> Path:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    return LOG_DIR / f"{day or dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d')}.jsonl"


def _append(rec: dict) -> None:
    with open(_file(), "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def log_turn(session: str, query: str, answer: str, model: str = "xdpai",
             sources: int = 0, violations=None) -> str:
    ts = _now()
    tid = hashlib.sha1(f"{session}|{ts}|{query}".encode("utf-8")).hexdigest()[:16]
    _append({"type": "turn", "id": tid, "ts": ts, "session": session,
             "query": redact(query), "answer": redact(answer), "model": model,
             "sources": int(sources), "violations": list(violations or [])})
    return tid


def rate(turn_id: str, rating: str, note: str = "") -> None:
    if rating not in ("good", "bad"):
        raise ValueError("rating must be good or bad")
    _append({"type": "rating", "id": turn_id, "ts": _now(), "rating": rating, "note": redact(note)[:300]})


if __name__ == "__main__":
    print("log folder:", LOG_DIR)

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
memory.py — Frontend memory helpers (interface only).
Every sampling and index operation runs in Rust (ttb-mem).
"""

import json
import subprocess
from pathlib import Path

from paths import binary_path  # noqa: E402


def run_ttb_mem(args) -> str:
    r = subprocess.run([binary_path("ttb-mem"), *map(str, args)], capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(f"ttb-mem failed: {r.stderr.decode().strip()}")
    return r.stdout.decode().strip()


def _cos(a, b):
    na = sum(v * v for v in a) ** 0.5 or 1e-12
    nb = sum(v * v for v in b) ** 0.5 or 1e-12
    return sum(p * q for p, q in zip(a, b)) / (na * nb)


def _read_yx(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(line)
    return rows


def reservoir_rows(csv_path, cap, seed, label):
    """Bounded-RAM reservoir sample of 'y,x' rows, computed by ttb-mem (Rust).

    Returns (label, row) pairs. The sampling itself is not implemented in Python."""
    out = run_ttb_mem(["sample", str(csv_path), str(cap), str(seed), label])
    pairs = []
    for line in out.splitlines():
        if line:
            lab, row = line.split("|", 1)
            pairs.append((lab, row))
    return pairs


def recall(mem_dir, queries_csv, k, modality):
    """Top-1 recall: fraction of queries whose nearest memory item comes from the same modality."""
    mem_dir = Path(mem_dir)
    meta = json.loads((mem_dir / "memory.meta.json").read_text())
    qvecs = [r.split(",", 1)[1] for r in _read_yx(queries_csv)]
    tmp = mem_dir / "queries.tmp.csv"
    tmp.write_text("\n".join(qvecs) + "\n")
    out = run_ttb_mem(["query", str(mem_dir / meta["index"]), str(tmp), str(k)])
    tmp.unlink()
    top1 = {}
    for line in out.splitlines():
        qi, rank, item, score = line.split(",")
        if int(rank) == 0:
            top1[int(qi)] = (int(item), float(score))
    if not top1:
        return {"queries": 0, "hit_rate": None}
    hits = sum(1 for qi, (item, _) in top1.items() if meta["items"][item] == modality)
    return {"queries": len(top1), "hit_rate": round(hits / len(top1), 4),
            "mean_top1_score": round(sum(s for _, s in top1.values()) / len(top1), 4),
            "bridges": len(meta["bridges"]), "items": meta["items_count"]}

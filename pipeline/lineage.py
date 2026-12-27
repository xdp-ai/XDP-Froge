#!/usr/bin/env python3
"""Minimal lineage writer for MyModel stages.

Writes `lineage.json` with required fields:
  stage, base, layers_before, layers_after, adapters_merged,
  sha256, parent_stage, accepted, created_at
"""
import argparse
import hashlib
import json
import time
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_lineage(
    out_path,
    *,
    stage: str,
    base: str,
    layers_before: int,
    layers_after: int,
    adapters_merged: list,
    sha256: str,
    parent_stage=None,
    accepted: bool = False,
    created_at: str = None,
) -> dict:
    record = {
        "stage": stage,
        "base": base,
        "layers_before": int(layers_before),
        "layers_after": int(layers_after),
        "adapters_merged": list(adapters_merged),
        "sha256": sha256,
        "parent_stage": parent_stage,
        "accepted": bool(accepted),
        "created_at": created_at or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return record


def main():
    ap = argparse.ArgumentParser(description="Write a lineage.json entry")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--layers-before", type=int, required=True)
    ap.add_argument("--layers-after", type=int, required=True)
    ap.add_argument("--adapter", action="append", default=[], dest="adapters_merged")
    ap.add_argument("--weights", default=None, help="File to hash for sha256")
    ap.add_argument("--sha256", default=None, help="Explicit sha256 if --weights not given")
    ap.add_argument("--parent-stage", default=None)
    ap.add_argument("--accepted", action="store_true")
    a = ap.parse_args()

    digest = a.sha256
    if not digest:
        if not a.weights:
            raise SystemExit("Provide either --weights or --sha256")
        digest = sha256_file(Path(a.weights))

    write_lineage(
        a.out,
        stage=a.stage,
        base=a.base,
        layers_before=a.layers_before,
        layers_after=a.layers_after,
        adapters_merged=a.adapters_merged,
        sha256=digest,
        parent_stage=a.parent_stage,
        accepted=a.accepted,
    )
    print(f"wrote lineage: {a.out}")


if __name__ == "__main__":
    main()

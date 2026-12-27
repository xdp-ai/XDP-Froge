#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ckpt.py — Frontend checkpoint registry (interface only).
Verifies and registers checkpoints by calling Rust binaries (ttb-st) via subprocess.
No training/filtering logic here.
"""

import hashlib
import json
import os
import shutil
import struct
import subprocess
from pathlib import Path

from paths import binary_path  # noqa: E402
import memory as MEM  # noqa: E402

EXEMPLAR_CAP = 1024

MANIFEST = "manifest.json"


def run_ttb_st(args, input_bytes: bytes | None = None) -> str:
    r = subprocess.run([binary_path("ttb-st"), *map(str, args)],
                       input=input_bytes, capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(f"ttb-st failed: {r.stderr.decode().strip()}")
    return r.stdout.decode().strip()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _atomic_json(path, obj):
    tmp = Path(f"{path}.tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)


def _copy_atomic(src, dst):
    tmp = Path(f"{dst}.tmp")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


class Refused(Exception):
    """Raised when a checkpoint fails verification or a guard; the registry is left unchanged."""


def reg_call(args):
    """Runs ttb-reg (Rust owns the registry). Exit 5 means refused; nothing was committed."""
    r = subprocess.run([binary_path("ttb-reg"), *map(str, args)], capture_output=True, text=True)
    if r.returncode == 5:
        raise Refused(r.stderr.strip().removeprefix("refused: "))
    if r.returncode != 0:
        raise RuntimeError(f"ttb-reg failed (rc={r.returncode}): {r.stderr.strip()}")
    return json.loads(r.stdout) if r.stdout.strip() else None


class Registry:
    """Thin wrapper over ttb-reg. No registry logic lives in Python."""

    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / MANIFEST

    def load(self):
        return reg_call(["load", self.root])

    def get(self, cid):
        return reg_call(["resolve", self.root, cid])

    def resolve(self, ref):
        return reg_call(["resolve", self.root, ref if ref is not None else "latest"])

    def ancestors(self, entry, depth=3):
        return reg_call(["ancestors", self.root, entry["checkpoint_id"], depth])

    def path_of(self, entry, key):
        return self.root / entry[key]

    def inspect_model(self, path):
        return reg_call(["inspect", path])

    def verify(self, entry):
        """Returns a list of problems. Empty list means the checkpoint is verified."""
        return reg_call(["verify", self.root, entry["checkpoint_id"]])

    def verified(self, entry):
        problems = self.verify(entry)
        if problems:
            raise Refused(f"{entry['checkpoint_id']} failed verification: {'; '.join(problems)}")
        return entry

    def register_child(self, run_dir, modality, parent, step, val_loss, frozen, val_src, train_src,
                       extra, seed, cap, spill_dir=None, max_ram_mb=0):
        """Copies a finished run in, builds its memory and commits the manifest, all in Rust.

        spill_dir/max_ram_mb are passed to ttb-reg only when a spill directory is set."""
        args = ["register", self.root, run_dir, modality,
                parent["checkpoint_id"] if parent else "none",
                int(step or 0), float(val_loss or 0.0), frozen or "",
                val_src, train_src, json.dumps(extra or {}), int(seed), int(cap)]
        if spill_dir:
            args += [spill_dir, int(max_ram_mb or 0)]
        return reg_call(args)


def eval_model(model, val_csv):
    """Run ttb-train with epochs=0 to get validation loss of a model."""
    import tempfile
    tmp = Path(tempfile.mkdtemp(prefix="ttb_eval_"))
    try:
        r = subprocess.run(
            [binary_path("ttb-train"), "--train", str(val_csv), "--val", str(val_csv),
             "--out", str(tmp), "--mode", "axis", "--seed", "0", "--epochs", "0",
             "--init", str(model)],
            capture_output=True, text=True,
        )
        if r.returncode != 0:
            return None
        import json
        lines = [l for l in r.stdout.strip().splitlines() if l.strip()]
        if not lines:
            return None
        rec = json.loads(lines[-1])
        return rec.get("final_val_loss")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def gate_decision(rollback_tol, parent_val_loss, new_on_parent):
    """Asks the Rust Best-to-Train gate (ttb-train gate) for the rollback decision.

    No comparison is made in Python. Exit 4 from the binary means refused."""
    cmd = [binary_path("ttb-train"), "gate",
           "--parent-val", str(parent_val_loss),
           "--new-on-parent", "none" if new_on_parent is None else str(new_on_parent),
           "--rollback-tol", str(rollback_tol)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    out = r.stdout.strip().splitlines()
    try:
        decision = json.loads(out[-1]) if out else {}
    except json.JSONDecodeError:
        decision = {}
    if r.returncode not in (0, 4):
        raise Refused(f"gate failed (rc={r.returncode}): {r.stderr.strip()}")
    return decision


def forget_model(reg, parent, new_model, depth, guard):
    """Forgetting gate, decided in Rust (ttb-reg forget-model). Python computes no delta.

    Raises Refused when the binary refuses (exit 5). Returns the Rust report: prior rows
    (before/after/delta per older checkpoint) and worst_delta."""
    return reg_call(["forget-model", reg.root, new_model,
                     parent["checkpoint_id"] if parent is not None else "none",
                     depth, guard])


def guard_and_register(reg, a, parent, run_dir, modality, summary, train_csv, val_csv,
                       frozen="", recall_csv=None):
    """Runs the Rust rollback/forgetting gate, then registers the checkpoint."""
    model = Path(run_dir) / "model.safetensors"
    info = reg.inspect_model(model)
    extra = {"coupling_norm": summary.get("coupling_norm", 0),
             "replay_used": summary.get("replay_used", 0)}
    forgetting = []
    if parent is not None:
        parent_val = reg.path_of(parent, "val_path")
        new_on_parent = eval_model(model, parent_val)
        decision = gate_decision(getattr(a, "rollback_tol", 0.05), parent["val_loss"], new_on_parent)
        if not decision.get("accepted"):
            raise Refused(decision.get("reason", "rollback guard refused"))
        report = forget_model(reg, parent, model, getattr(a, "forget_depth", 2),
                              getattr(a, "forgetting_guard", 0.05))
        forgetting = report["prior"]
        extra["forgetting_delta"] = report.get("worst_delta") or 0.0
    if recall_csv and parent is not None:
        mem_src = reg.path_of(parent, "memory_path")
        extra["recall_hit_rate"] = MEM.recall(mem_src, recall_csv, 5, modality)["hit_rate"]

    entry = reg.register_child(run_dir, modality, parent, summary.get("steps", 0),
                               summary.get("final_val_loss", 0), frozen, val_csv, train_csv,
                               extra, getattr(a, "seed", 42), EXEMPLAR_CAP,
                               spill_dir=getattr(a, "spill_dir", None),
                               max_ram_mb=getattr(a, "max_ram_mb", 0))
    entry["forgetting"] = forgetting
    return entry


def read_tensors(path):
    """Reads F32 tensors from a .safetensors file (python side; used for learning checks)."""
    b = Path(path).read_bytes()
    n = struct.unpack("<Q", b[:8])[0]
    header = json.loads(b[8:8 + n])
    body = b[8 + n:]
    out = {}
    for k, v in header.items():
        if k == "__metadata__":
            continue
        a, c = v["data_offsets"]
        out[k] = list(struct.unpack(f"<{(c - a) // 4}f", body[a:c]))
    return out

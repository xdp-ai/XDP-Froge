#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
auto_pipeline.py — Fully automated frontend (interface only).
Zero CLI args required: detects hardware, dataset format, configures itself,
prepares input, then invokes Rust binaries (ttb-filter, ttb-train) via subprocess.
Run:  python tools/auto_pipeline.py [--data <path>] [--out <dir>] [--seed <n>] [--config <json>] [--quantize|--no-quantize]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
import csv
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from paths import binary_path  # noqa: E402
import hardware as HW  # frontend-only hardware probe

DEFAULT_DIM = 16

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac"}
TEXT_EXTS = {".txt", ".md", ".text", ".log"}


def utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] [AUTO] {msg}", flush=True)


def binary(name: str) -> str:
    return binary_path(name)


def run_bin(name, args, stdin_data: Optional[str] = None) -> str:
    r = subprocess.run([binary(name), *map(str, args)],
                       input=stdin_data, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{name} failed: {r.stderr.strip()}")
    return r.stdout.strip()


def load_config(path: Optional[str]) -> dict:
    if not path:
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def ensure_binaries() -> None:
    needed = ["ttb-train", "ttb-st", "ttb-filter", "ttb-mem"]
    missing = []
    for b in needed:
        try:
            binary_path(b)
        except SystemExit:
            missing.append(b)
    if not missing:
        return
    log(f"Building missing Rust binaries: {missing}")
    script = ROOT / "kaggle_build.sh"
    if script.exists():
        subprocess.run(["bash", str(script)], check=False, cwd=str(ROOT),
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    still = []
    for b in missing:
        try:
            binary_path(b)
        except SystemExit:
            still.append(b)
    if still:
        log(f"WARNING: binaries still missing: {still}")


# ---------------------------------------------------------------------------
# Dataset format detection (frontend, stdlib only)
# ---------------------------------------------------------------------------
def detect_format(path: str) -> str:
    p = Path(path)
    if not p.exists():
        return "unknown"
    if p.is_dir():
        sample = [f for f in p.iterdir() if f.is_file()][:200]
        img = sum(1 for f in sample if f.suffix.lower() in IMAGE_EXTS)
        aud = sum(1 for f in sample if f.suffix.lower() in AUDIO_EXTS)
        if img >= aud and img > 0:
            return "imagefolder"
        if aud > 0:
            return "soundfolder"
        return "text"
    ext = p.suffix.lower()
    if ext in (".json", ".jsonl"):
        return "json"
    if ext == ".csv":
        return "csv"
    if ext in (".parquet", ".pq"):
        return "parquet"
    if ext in (".arrow", ".feather", ".ipc"):
        return "arrow"
    if ext in TEXT_EXTS:
        return "text"
    return "unknown"


# ---------------------------------------------------------------------------
# Normalized record -> Rust filter input line "meta|y,x1..xD"
# ---------------------------------------------------------------------------
def _normalize(raw: Dict[str, Any], dim: int) -> Optional[str]:
    modality = str(raw.get("modality", "text")).lower()
    try:
        y = float(raw.get("y", 0.0))
    except (TypeError, ValueError):
        y = 0.0

    x_raw = raw.get("x")
    if x_raw is None:
        nums = []
        for k, v in raw.items():
            if k in ("modality", "y", "label", "path", "text", "name", "data"):
                continue
            try:
                nums.append(float(v))
            except (TypeError, ValueError):
                pass
        x_raw = nums
    try:
        x = [float(v) for v in x_raw]
    except (TypeError, ValueError):
        return None

    if len(x) < dim:
        x = x + [0.0] * (dim - len(x))
    else:
        x = x[:dim]
    if any(v != v or abs(v) > 1e4 for v in x):
        return None

    meta = {}
    for k in ("width", "height", "fps", "duration_s", "sample_rate", "corrupt",
              "dropped_frames", "vertices", "faces", "nan", "clipped"):
        if k in raw:
            try:
                meta[k] = float(raw[k])
            except (TypeError, ValueError):
                meta[k] = 0.0

    if modality == "text":
        import collections as _c
        toks = str(raw.get("text", "")).encode("utf-8", errors="ignore")
        ent = (-sum((v / len(toks)) * math.log2(v / len(toks))
                    for v in _c.Counter(toks).values())) if toks else 0.0
        mv = [1.0, ent, 0.0]
    elif modality == "photo":
        mv = [meta.get("width", 512.0), meta.get("height", 384.0), meta.get("corrupt", 0.0)]
    elif modality == "video":
        mv = [meta.get("fps", 30.0), meta.get("duration_s", 4.0), meta.get("dropped_frames", 0.0)]
    elif modality == "3d":
        mv = [meta.get("vertices", 0.0), meta.get("faces", 0.0), meta.get("nan", 0.0)]
    elif modality == "audio":
        mv = [meta.get("sample_rate", 16000.0), meta.get("duration_s", 2.0), meta.get("clipped", 0.0)]
    else:
        mv = [0.0, 0.0, 0.0]

    meta_str = ",".join(f"{v:.6f}" for v in mv)
    feats = [f"{y:.6f}"] + [f"{v:.6f}" for v in x]
    while len(feats) < dim + 1:
        feats.append("0.000000")
    return f"{meta_str}|{','.join(feats)}"


# ---------------------------------------------------------------------------
# Readers (stdlib only). Each yields dicts; caller converts to filter lines.
# ---------------------------------------------------------------------------
def read_json(path: str, dim: int) -> Iterator[str]:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        first = f.read(1)
        f.seek(0)
        if first == "[":
            data = json.load(f)
            for row in data:
                ln = _normalize(row, dim)
                if ln:
                    yield ln
        else:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    ln = _normalize(json.loads(line), dim)
                    if ln:
                        yield ln
                except json.JSONDecodeError:
                    continue


def read_csv(path: str, dim: int) -> Iterator[str]:
    with open(path, "r", encoding="utf-8", errors="replace", newline="") as f:
        for row in csv.DictReader(f):
            ln = _normalize(row, dim)
            if ln:
                yield ln


def read_parquet(path: str, dim: int) -> Iterator[str]:
    try:
        import pyarrow.parquet as pq
    except ImportError:
        raise RuntimeError("pyarrow required for parquet: pip install pyarrow")
    for row in pq.read_table(path).to_pylist():
        ln = _normalize(row, dim)
        if ln:
            yield ln


def read_arrow(path: str, dim: int) -> Iterator[str]:
    try:
        import pyarrow.ipc as ipc
    except ImportError:
        raise RuntimeError("pyarrow required for arrow: pip install pyarrow")
    with open(path, "rb") as f:
        reader = ipc.RecordBatchFileReader(f)
        for i in range(reader.num_record_batches):
            for row in reader.get_batch(i).to_pylist():
                ln = _normalize(row, dim)
                if ln:
                    yield ln


def read_imagefolder(path: str, dim: int) -> Iterator[str]:
    raise RuntimeError("هذه الصيغة لا تملك مُرمِّز ميزات بعد: imagefolder")


def read_soundfolder(path: str, dim: int) -> Iterator[str]:
    raise RuntimeError("هذه الصيغة لا تملك مُرمِّز ميزات بعد: soundfolder")


def read_text(path: str, dim: int) -> Iterator[str]:
    raise RuntimeError("هذه الصيغة لا تملك مُرمِّز ميزات بعد: text")


def _entropy(seq: bytes) -> float:
    import collections as _c
    c = _c.Counter(seq)
    n = len(c)
    return -sum((v / n) * math.log2(v / n) for v in c.values()) if n else 0.0


def read_webdataset(path: str, dim: int) -> Iterator[str]:
    raise RuntimeError("هذه الصيغة لا تملك مُرمِّز ميزات بعد: webdataset")


READERS = {
    "json": read_json,
    "jsonl": read_json,
    "csv": read_csv,
    "parquet": read_parquet,
    "optimized-parquet": read_parquet,
    "arrow": read_arrow,
    "imagefolder": read_imagefolder,
    "soundfolder": read_soundfolder,
    "webdataset": read_webdataset,
    "text": read_text,
}


def read_dataset(path: str, dim: int, fmt: Optional[str] = None) -> List[str]:
    if fmt is None:
        fmt = detect_format(path)
    reader = READERS.get(fmt)
    if reader is None:
        raise ValueError(f"unsupported dataset format: {fmt}")
    return list(reader(path, dim))


# ---------------------------------------------------------------------------
# Filter via ttb-filter --file (Rust does the actual filtering)
# ---------------------------------------------------------------------------
def run_filter(lines: List[str], out_path: Path, modality: str, dim: int,
               threads: int, report_path: Path) -> Dict[str, Any]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_in = Path(str(out_path) + ".raw.in")
    tmp_in.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp_out = Path(str(out_path) + ".tmp")
    cmd = [binary("ttb-filter"), "--file", str(tmp_in), "--modality", modality,
           "--dim", str(dim), "--threads", str(threads)]
    if report_path:
        cmd += ["--report", str(report_path)]
    with open(tmp_out, "wb") as outf:
        proc = subprocess.Popen(cmd, stdout=outf, stderr=subprocess.PIPE)
        err = proc.stderr.read().decode()
        rc = proc.wait()
    tmp_in.unlink(missing_ok=True)
    if rc != 0:
        tmp_out.unlink(missing_ok=True)
        raise RuntimeError(f"ttb-filter failed: {err.strip()}")
    os.replace(tmp_out, out_path)
    stats = json.loads(err.strip().splitlines()[-1]) if err.strip() else {}
    report_path.write_text(json.dumps(stats, indent=2))
    return stats


# ---------------------------------------------------------------------------
# Train via ttb-train (Rust does the actual training)
# ---------------------------------------------------------------------------
def auto_train(train_csv: Path, val_csv: Path, out_dir: Path, hw: HW.HardwareProfile,
               registry: Path, seed: int = 42, quantize: bool = False) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    args = [
        binary("ttb-train"),
        "--train", str(train_csv), "--val", str(val_csv), "--out", str(out_dir),
        "--mode", "axis", "--seed", str(seed),
        "--epochs", str(hw.auto_epochs()),
        "--lr", str(hw.auto_lr()), "--batch", str(hw.auto_batch()),
        "--keep", "0.5", "--coverage", "0.07", "--eval-every", "10",
        "--device", hw.device(), "--max-rss-mb", str(hw.max_rss_mb()),
        "--coupling-mode", "lowrank", "--anchor-lambda", "0.01",
        "--replay-ratio", "0.0",
        "--start-stacks", str(hw.auto_start_stacks()),
        "--grow-every", str(hw.auto_grow_every()),
        "--max-stacks", str(hw.auto_max_stacks()),
    ]
    if quantize:
        args.append("--quantize")
    log(f"Training: ttb-train ...")
    r = subprocess.run(args, capture_output=True, text=True)
    if r.returncode != 0:
        log(f"TRAIN STDERR: {r.stderr[-2000:]}")
        raise RuntimeError(f"ttb-train failed: {r.stderr.strip()}")
    summary = {}
    tel = out_dir / "telemetry.jsonl"
    if tel.exists():
        for line in tel.read_text().splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                if rec.get("type") == "summary":
                    summary = rec
            except json.JSONDecodeError:
                continue
    return summary


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def auto_pipeline(data_path: Optional[str] = None, out_dir: str = "runs/auto",
                  seed: int = 42, quantize: bool = False) -> Dict[str, Any]:
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    def write_failed_report(error_msg: str) -> Dict[str, Any]:
        report = {
            "timestamp": utc_iso(),
            "status": "failed",
            "error": error_msg,
            "output_dir": str(out),
        }
        (out / "auto_report.json").write_text(json.dumps(report, indent=2))
        log(f"Failed. Report: {out / 'auto_report.json'}")
        return report

    try:
        hw = HW.profile()
        log(f"Hardware: {json.dumps(hw.to_dict())}")
        log(f"Tier: {hw.tier} | RAM: {hw.ram_mb} MB | CPU: {hw.cpu_count} | GPU: {hw.has_gpu}")

        ensure_binaries()

        if data_path is None:
            for c in ["./data", "./datasets", "./dataset", "./data.csv", "./train.csv"]:
                if Path(c).exists():
                    data_path = c
                    break
        if data_path is None:
            raise ValueError("No dataset found. Pass --data <path> or place data in ./data")

        data_path = str(Path(data_path).resolve())
        fmt = detect_format(data_path)
        log(f"Detected dataset format: {fmt}")

        dim = DEFAULT_DIM
        modality = "photo" if fmt in ("imagefolder",) else "text"

        lines = read_dataset(data_path, dim, fmt=fmt)
        if not lines:
            raise ValueError("No valid rows read from dataset")

        split = max(1, int(len(lines) * 0.85))
        train_lines, val_lines = lines[:split], lines[split:]

        train_csv = out / "train.csv"
        val_csv = out / "val.csv"

        log(f"Filtering train: {len(train_lines)} rows")
        train_stats = run_filter(train_lines, train_csv, modality, dim, hw.threads(),
                                 out / "train_filter.json")
        log(f"Filtering val: {len(val_lines)} rows")
        val_stats = run_filter(val_lines, val_csv, modality, dim, hw.threads(),
                               out / "val_filter.json")

        registry = out / "checkpoints"
        summary = auto_train(train_csv, val_csv, out / "run", hw, registry, seed=seed)

        # Register the trained checkpoint as a bootstrap, then route-commit it.
        run_dir = str(out / "run")
        step = int(summary.get("steps", 0) or 0)
        val_loss = float(summary.get("final_val_loss", 0.0) or 0.0)
        extra = {"modality": modality, "source": data_path, "format": fmt}
        cap = 1024
        reg_out = run_bin("ttb-reg", [
            "register", str(registry), run_dir, modality, "none",
            step, val_loss, "", str(val_csv), str(train_csv),
            json.dumps(extra), seed, cap,
        ])
        reg_entry = json.loads(reg_out) if reg_out.strip() else {}
        cid = reg_entry.get("checkpoint_id")
        if cid:
            run_bin("ttb-reg", ["route-commit", str(registry), "auto", cid, "--allow-bootstrap"])

        report = {
            "timestamp": utc_iso(),
            "status": "success",
            "checkpoint_id": cid,
            "hardware": hw.to_dict(),
            "dataset": {"path": data_path, "format": fmt, "dim": dim, "modality": modality,
                        "total_rows": len(lines), "train_rows": len(train_lines),
                        "val_rows": len(val_lines)},
            "filter": {"train": train_stats, "val": val_stats},
            "train": summary,
            "output_dir": str(out),
        }
        (out / "auto_report.json").write_text(json.dumps(report, indent=2))
        log(f"Done. Report: {out / 'auto_report.json'}")
        return report
    except Exception as e:
        write_failed_report(str(e))
        raise


def main(argv=None):
    p = argparse.ArgumentParser(prog="auto_pipeline.py",
                                description="Fully automated training pipeline (frontend)")
    p.add_argument("--data", default=None, help="Path to dataset (auto-detected if omitted)")
    p.add_argument("--out", default="runs/auto", help="Output directory")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args(argv)
    try:
        auto_pipeline(a.data, a.out, a.seed)
    except Exception as e:
        log(f"ERROR: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()

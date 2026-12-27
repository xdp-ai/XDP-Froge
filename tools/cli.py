#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
cli.py — Python frontend (interface only).
All engine work is done by Rust binaries (ttb-train, ttb-st, ttb-filter, ttb-mem)
invoked via subprocess. This file contains zero training/filtering logic.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BIN = ROOT / "target" / "ttb_bin"
sys.path.insert(0, str(HERE))
from paths import binary_path  # noqa: E402
import ckpt as C  # noqa: E402
import hardware as HW  # noqa: E402
import memory as MEM  # noqa: E402
import dashboard as DASH  # noqa: E402

EXIT_REFUSED = 5


def die(msg, code=1):
    print(f"error: {msg}", file=sys.stderr)
    sys.exit(code)


def binary(name: str) -> str:
    return binary_path(name)


def run_bin(name, args):
    r = subprocess.run([binary(name), *map(str, args)], capture_output=True, text=True)
    if r.returncode != 0:
        sys.stderr.write(r.stderr)
        sys.exit(r.returncode)
    return r.stdout.strip()


def cmd_auto(a):
    import auto_pipeline as AP
    AP.auto_pipeline(a.data, a.out, a.seed)


def load_config(path: str | None) -> dict:
    if not path:
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def cli_ok(*args):
    rc, out, err = cli(*args)
    if rc != 0:
        die(f"{' '.join(map(str, args))} failed: {err.strip()}")
    return rc, out


def cli(*args):
    r = subprocess.run([sys.executable, __file__, *map(str, args)], capture_output=True, text=True)
    return r.returncode, r.stdout, r.stderr


# ---------------------------------------------------------------------------
# fetch: ingest a modality into train.csv / val.csv (pure orchestration)
# ---------------------------------------------------------------------------
def cmd_fetch(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    if a.image_dir:
        # image mode: stream paths through ttb-filter --images (stdin)
        exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
        pdir = Path(a.image_dir)
        paths = []
        if pdir.is_file():
            if pdir.suffix.lower() in exts:
                paths.append(str(pdir))
        elif pdir.is_dir():
            for f in pdir.rglob("*"):
                if f.is_file() and f.suffix.lower() in exts:
                    paths.append(str(f))
        if not paths:
            die(f"No image files found in {a.image_dir}")

        import random
        rng = random.Random(a.seed)
        rng.shuffle(paths)
        val_n = max(int(round(len(paths) * a.val_ratio)), 1)
        val_paths = paths[:val_n]
        train_paths = paths[val_n:]

        def stream_images(path_list, out_csv, report, label, contam=None):
            tmp = Path(f"{out_csv}.tmp")
            cmd = [binary("ttb-filter"), "--images", "--dim", str(a.dim),
                   "--threads", str(a.threads), "--y", str(a.y_val)]
            if contam:
                cmd += ["--contam", str(contam)]
            if report:
                cmd += ["--report", str(report)]
            with open(tmp, "wb") as outf:
                proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=outf,
                                        stderr=subprocess.PIPE)
                for pth in path_list:
                    try:
                        proc.stdin.write((pth + "\n").encode())
                    except BrokenPipeError:
                        break
                try:
                    proc.stdin.close()
                except BrokenPipeError:
                    pass
                err = proc.stderr.read().decode()
                rc = proc.wait()
            if rc != 0:
                tmp.unlink(missing_ok=True)
                die(f"ttb-filter --images ({label}) failed: {err.strip()}")
            os.replace(tmp, out_csv)
            return json.loads(err.strip().splitlines()[-1]) if err.strip() else {}

        val_report = stream_images(val_paths, out / "val.csv",
                                   out / "val_filter.json", "val")

        # Contamination keys from val.csv via ttb-filter --keys
        with open(out / "val.csv", "rb") as vf:
            kout = subprocess.run([binary("ttb-filter"), "--keys", "--dim", str(a.dim)],
                                  stdin=vf, capture_output=True, text=True)
        contam_file = out / "contam.keys"
        contam_file.write_text(kout.stdout)

        train_report = stream_images(train_paths, out / "train.csv",
                                     out / "train_filter.json", "train",
                                     contam=str(contam_file))
        meta = {
            "modality": "photo",
            "source": str(a.image_dir),
            "dim": a.dim,
            "seed": a.seed,
            "val_ratio": a.val_ratio,
            "total_images": len(paths),
            "train_images": len(train_paths),
            "val_images": len(val_paths),
            "train_path": str(out / "train.csv"),
            "val_path": str(out / "val.csv"),
            "train_filter": train_report,
            "val_filter": val_report,
        }
        (out / "meta.json").write_text(json.dumps(meta, indent=2))
        print(json.dumps(meta, indent=2))
        return

    # Non-image modalities: require an input file of meta|y,x rows
    if not a.input:
        die("--input is required for non-image fetch (file of meta|y,x rows)")
    in_path = Path(a.input)
    if not in_path.exists():
        die(f"input file not found: {in_path}")

    import random
    rng = random.Random(a.seed)
    lines = in_path.read_text(encoding="utf-8", errors="replace").splitlines()
    lines = [l for l in lines if l.strip()]
    rng.shuffle(lines)
    val_n = max(int(round(len(lines) * a.val_ratio)), 1)
    val_lines = lines[:val_n]
    train_lines = lines[val_n:]

    val_p = out / "val_raw.csv"
    train_p = out / "train_raw.csv"
    val_p.write_text("\n".join(val_lines) + "\n")
    train_p.write_text("\n".join(train_lines) + "\n")

    def filter_file(in_csv, out_csv, modality, contam=None, label="filter"):
        tmp = Path(f"{out_csv}.tmp")
        cmd = [binary("ttb-filter"), "--file", str(in_csv), "--modality", modality,
               "--dim", str(a.dim), "--threads", str(a.threads)]
        if contam:
            cmd += ["--contam", str(contam)]
        with open(tmp, "wb") as outf:
            proc = subprocess.Popen(cmd, stdout=outf, stderr=subprocess.PIPE)
            err = proc.stderr.read().decode()
            rc = proc.wait()
        if rc != 0:
            tmp.unlink(missing_ok=True)
            die(f"ttb-filter ({label}) failed: {err.strip()}")
        os.replace(tmp, out_csv)
        return json.loads(err.strip().splitlines()[-1]) if err.strip() else {}

    modality = a.modality or "text"
    val_report = filter_file(val_p, out / "val.csv", modality, label="val")

    # Contamination keys from val.csv
    with open(out / "val.csv", "rb") as vf:
        kout = subprocess.run([binary("ttb-filter"), "--keys", "--dim", str(a.dim)],
                              stdin=vf, capture_output=True, text=True)
    contam_file = out / "contam.keys"
    contam_file.write_text(kout.stdout)

    train_report = filter_file(train_p, out / "train.csv", modality,
                               contam=str(contam_file), label="train")

    meta = {
        "modality": modality,
        "source": str(in_path),
        "dim": a.dim,
        "seed": a.seed,
        "val_ratio": a.val_ratio,
        "total_rows": len(lines),
        "train_rows": len(train_lines),
        "val_rows": len(val_lines),
        "train_path": str(out / "train.csv"),
        "val_path": str(out / "val.csv"),
        "train_filter": train_report,
        "val_filter": val_report,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


# ---------------------------------------------------------------------------
# train: pure orchestration — call ttb-train, then register via ckpt.Registry
# ---------------------------------------------------------------------------
def cmd_train(a):
    reg = C.Registry(a.registry)
    parent, init = None, None
    if a.from_checkpoint:
        parent = reg.verified(reg.resolve(a.from_checkpoint))
        init = str(reg.path_of(parent, "safetensors_path"))

    replay = None
    if a.replay_ratio > 0:
        if parent is None:
            die("--replay-ratio needs --from-checkpoint (replay draws from the parent's memory)")
        replay = str(reg.path_of(parent, "memory_path") / "memory.exemplars.csv")

    args = [
        "--train", a.train, "--val", a.val, "--out", a.out, "--mode", a.mode,
        "--seed", str(a.seed), "--epochs", str(a.epochs), "--lr", str(a.lr),
        "--batch", str(a.batch), "--keep", str(a.keep), "--coverage", str(a.coverage),
        "--eval-every", str(a.eval_every), "--device", a.device,
        "--max-rss-mb", str(a.max_rss_mb), "--coupling-mode", a.coupling_mode,
        "--anchor-lambda", str(a.anchor_lambda), "--replay-ratio", str(a.replay_ratio),
        "--rollback-tol", str(a.rollback_tol), "--forgetting-guard", str(a.forgetting_guard),
        "--forget-depth", str(a.forget_depth),
        "--start-stacks", str(a.start_stacks), "--grow-every", str(a.grow_every),
        "--max-stacks", str(a.max_stacks),
    ]
    if init:
        args += ["--init", init]
    if replay:
        args += ["--replay", replay]
    if a.freeze_base:
        args.append("--freeze-base")
    if a.freeze_prior:
        args.append("--freeze-prior")
    if a.unfreeze_prior:
        args.append("--unfreeze-prior")

    summary_raw = run_bin("ttb-train", args)
    summary = json.loads(summary_raw) if summary_raw else {}
    result = {"summary": summary, "modality": a.modality or "text"}

    if not a.no_register:
        mod = a.modality or (parent["modality"] if parent else "text")
        entry = C.guard_and_register(reg, a, parent, a.out, mod, summary,
                                     a.train, a.val,
                                     frozen="w" if a.freeze_base else "",
                                     recall_csv=a.val)
        cid = entry["checkpoint_id"]
        run_bin("ttb-reg", ["set-latest", reg.root, cid])
        result["checkpoint"] = cid
        result["registered_parent"] = entry["parent_checkpoint"]
        result["registered"] = True
    print(json.dumps(result, indent=2))


# ---------------------------------------------------------------------------
# stack-next: expand via ttb-st, then train via ttb-train
# ---------------------------------------------------------------------------
def cmd_stack_next(a):
    reg = C.Registry(a.registry)
    parent = reg.verified(reg.resolve(a.from_checkpoint))
    mod = a.modality or parent["modality"]

    parent_model = reg.path_of(parent, "safetensors_path")
    run = Path(a.out)
    run.mkdir(parents=True, exist_ok=True)
    expanded = run / "expanded.safetensors"

    info_raw = run_bin("ttb-st", ["expand", str(parent_model), str(expanded),
                                  a.stacks, a.seed])
    info = json.loads(info_raw) if info_raw else {}

    # Identity check: run ttb-train with epochs=0 on parent val
    tmp_eval = Path(tempfile.mkdtemp(prefix="ttb_eval_"))
    try:
        ident_raw = run_bin("ttb-train", ["--train", str(reg.path_of(parent, "val_path")),
                                          "--val", str(reg.path_of(parent, "val_path")),
                                          "--out", str(tmp_eval), "--mode", "axis",
                                          "--seed", "0", "--epochs", "0", "--init", str(expanded)])
        ident = json.loads(ident_raw).get("final_val_loss") if ident_raw else None
    finally:
        shutil.rmtree(tmp_eval, ignore_errors=True)

    parent_val_loss = parent.get("val_loss")
    if ident is not None and parent_val_loss is not None \
            and abs(ident - float(parent_val_loss)) > 1e-5:
        raise C.Refused(f"identity check failed: expanded {ident} != parent {parent_val_loss}")

    args = [
        "--train", a.train, "--val", a.val, "--out", a.out, "--mode", a.mode,
        "--seed", str(a.seed), "--epochs", str(a.epochs), "--lr", str(a.lr),
        "--batch", str(a.batch), "--keep", str(a.keep), "--coverage", str(a.coverage),
        "--eval-every", str(a.eval_every), "--device", a.device,
        "--max-rss-mb", str(a.max_rss_mb), "--coupling-mode", a.coupling_mode,
        "--anchor-lambda", str(a.anchor_lambda), "--replay-ratio", str(a.replay_ratio),
        "--start-stacks", str(a.start_stacks), "--grow-every", str(a.grow_every),
        "--max-stacks", str(a.max_stacks),
        "--init", str(expanded),
    ]
    replay = None
    if a.replay_ratio > 0:
        replay = str(reg.path_of(parent, "memory_path") / "memory.exemplars.csv")
        args += ["--replay", replay]
    if a.freeze_prior and not a.unfreeze_prior:
        args.append("--freeze-prior")
    if a.unfreeze_prior:
        args.append("--unfreeze-prior")

    summary_raw = run_bin("ttb-train", args)
    summary = json.loads(summary_raw) if summary_raw else {}

    replay = None
    if a.replay_ratio > 0:
        replay = str(reg.path_of(parent, "memory_path") / "memory.exemplars.csv")
    # --replay is already added to args above when replay is set
    frozen = ",".join(["w"] + [f"stack_{i}" for i in range(parent["stack_count"])]) \
        if a.freeze_prior and not a.unfreeze_prior else ""
    entry = C.guard_and_register(reg, a, parent, str(run), mod, summary,
                                 a.train, a.val, frozen=frozen, recall_csv=a.val)
    cid = entry["checkpoint_id"]
    run_bin("ttb-reg", ["set-latest", str(reg.root), cid])
    print(json.dumps({
        "checkpoint": entry["checkpoint_id"],
        "parent": parent["checkpoint_id"],
        "stack_count": entry["stack_count"],
        "val_loss": entry["val_loss"],
        "parent_val_loss": parent_val_loss,
        "identity_val_loss": ident,
        "expand": info,
        "forgetting": entry.get("forgetting", []),
        "summary": summary,
    }, indent=2))


# ---------------------------------------------------------------------------
# expand-stack: identity-safe expansion without training (ttb-st only)
# ---------------------------------------------------------------------------
def cmd_expand_stack(a):
    reg = C.Registry(a.registry)
    if a.input:
        src = Path(a.input)
    else:
        parent = reg.verified(reg.resolve(a.from_checkpoint))
        src = reg.path_of(parent, "safetensors_path")
    if not src.exists():
        die(f"source model not found: {src}")
    out = run_bin("ttb-st", ["expand", str(src), a.output, a.stacks, a.seed])
    print(out)


# ---------------------------------------------------------------------------
# forgetting-check: report only. The check itself is Rust (ttb-reg forget-check).
# Python prints what the binary returns; it computes no loss and no delta.
# ---------------------------------------------------------------------------
def cmd_forgetting_check(a):
    print(run_bin("ttb-reg", ["forget-check", a.registry, a.checkpoint, str(a.depth),
                              str(a.forgetting_guard)]))


# ---------------------------------------------------------------------------
# memory-recall: ttb-mem query
# ---------------------------------------------------------------------------
def cmd_memory_recall(a):
    reg = C.Registry(a.registry)
    e = reg.verified(reg.resolve(a.checkpoint))
    mem = reg.path_of(e, "memory_path") / "memory.exemplars.csv"
    if not mem.exists():
        die(f"memory file not found: {mem}")
    # Index build and top-k query run in Rust (ttb-mem); MEM.recall aggregates the hit rate.
    result = MEM.recall(reg.path_of(e, "memory_path"), a.queries, a.k,
                        getattr(a, "modality", None) or e.get("modality", "text"))
    print(json.dumps(result))


# ---------------------------------------------------------------------------
# registry: read manifest.json (frontend read-only)
# ---------------------------------------------------------------------------
def cmd_routes(a):
    """Routing layer (Rust). Python only forwards arguments and prints the JSON result."""
    print(run_bin("ttb-reg", ["routes", a.registry]))


def cmd_stage_add(a):
    args = ["stage-add", a.registry, a.stage_id, a.modality, a.priority, a.weight]
    if a.rollback_tol is not None:
        args.append(a.rollback_tol)
    print(run_bin("ttb-reg", args))


def cmd_index_stage(a):
    """Filters a dataset (filter format 'meta|y,x') through ttb-filter, hashes it, and indexes it."""
    print(run_bin("ttb-reg", ["ingest", a.registry, a.stage_id, a.input, a.dim]))


def cmd_route(a):
    args = ["route", a.registry, a.modality, a.dim if a.dim is not None else "-"]
    print(run_bin("ttb-reg", args))


def cmd_route_commit(a):
    args = ["route-commit", a.registry, a.stage_id, a.candidate]
    if a.allow_bootstrap:
        args.append("--allow-bootstrap")
    print(run_bin("ttb-reg", args))


def _ttb_reg_passthrough(args):
    """Thin pass-through: runs ttb-reg, prints its JSON unchanged, keeps its exit code (5 = refused)."""
    r = subprocess.run([binary("ttb-reg"), *map(str, args)], capture_output=True, text=True)
    if r.stdout.strip():
        print(r.stdout.strip())
    if r.stderr.strip():
        sys.stderr.write(r.stderr)
    sys.exit(r.returncode)


# ---------------------------------------------------------------------------
# gpu-train-step: thin bridge  worker -> ttb-reg register -> route-commit-export
# Python moves files and passes arguments. Every decision (contract of the output, parent
# parity, gate, forgetting, export verification) is made by Rust or refused with exit 5.
# ---------------------------------------------------------------------------
V7_REQUIRED = ("model.safetensors", "model.axis.json", "telemetry.jsonl")
PEFT_MARKERS = ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin")


def _refuse(reason, extra=None):
    print(json.dumps({"decision": "refused", "reason": reason, **(extra or {})}, indent=2))
    sys.exit(5)


def _worker_ttb_cpu(a, parent_model, run):
    """Real CPU worker: the Rust trainer, initialised from the explicit parent (--init)."""
    raw = run_bin("ttb-train", ["--train", a.train, "--val", a.val, "--out", str(run),
                                "--mode", "axis", "--seed", str(a.seed), "--epochs", str(a.epochs),
                                "--init", str(parent_model)])
    last = [l for l in raw.splitlines() if l.strip()][-1] if raw.strip() else "{}"
    return json.loads(last)


def _worker_cmd(a, parent_model, run):
    """External worker command (e.g. a GPU worker). It must write the v7 file set into TTB_JOB_RUN."""
    import shlex
    env = dict(os.environ)
    env.setdefault("CUDA_VISIBLE_DEVICES", a.gpus)   # T4 x 2 by default on Kaggle
    env.update({"TTB_JOB_RUN": str(run), "TTB_INIT": str(parent_model),
                "TTB_TRAIN": a.train, "TTB_VAL": a.val, "TTB_SEED": str(a.seed)})
    r = subprocess.run(shlex.split(a.worker_cmd), env=env, capture_output=True, text=True)
    if r.returncode != 0:
        sys.stderr.write(r.stderr[-2000:])
        die(f"worker command failed (exit {r.returncode})", 1)
    last = [l for l in r.stdout.splitlines() if l.strip()]
    try:
        return json.loads(last[-1]) if last else {}
    except json.JSONDecodeError:
        return {}


def cmd_gpu_train_step(a):
    import shutil as _sh
    import time as _t
    if a.parent.strip().lower() == "latest":
        _refuse("'latest' is not accepted as a parent: pass an explicit checkpoint id")
    reg = C.Registry(a.registry)
    parent = reg.get(a.parent)                    # unknown id -> Refused (exit 5) via reg_call
    parent_model = reg.path_of(parent, "safetensors_path")
    if not Path(parent_model).exists():
        _refuse(f"parent model file missing: {parent_model}")

    # Validate the export location before any worker or registration runs (Rust decides).
    run_bin("ttb-reg", ["check-outside", a.registry, a.export_dir])

    job = Path(a.job_dir) / f"job-{int(_t.time())}-{os.getpid()}"
    if job.exists():
        die(f"job directory already exists: {job}", 1)
    run = job / "run"
    run.mkdir(parents=True)
    try:
        if a.worker == "ttb-cpu":
            summary = _worker_ttb_cpu(a, parent_model, run)
        else:
            if not a.worker_cmd:
                die("--worker command needs --worker-cmd", 1)
            summary = _worker_cmd(a, parent_model, run)

        # Contract of the worker output. Existence only: Rust checks the content on register.
        missing = [f for f in V7_REQUIRED if not (run / f).exists()]
        if missing:
            found = sorted(p.name for p in run.iterdir())
            peft = [m for m in PEFT_MARKERS if (run / m).exists()]
            note = ("PEFT/LoRA adapter output: a v7 checkpoint is an axis model (w, stack_*, coupling.*); "
                    "no conversion from LoRA is defined" if peft else "worker output lacks the v7 file set")
            _refuse(f"worker output is not a v7 checkpoint: missing {missing}; {note}",
                    {"found": found})

        try:
            entry = reg.register_child(run, a.modality, parent, int(summary.get("steps", 0) or 0),
                                       float(summary.get("final_val_loss", 0.0) or 0.0), "",
                                       Path(a.val), a.train, {}, a.seed, EXEMPLAR_CAP_FOR_BRIDGE,
                                       spill_dir=a.spill_dir, max_ram_mb=a.max_ram_mb)
        except C.Refused as e:
            _refuse(f"registration refused by Rust: {e}")
        cid = entry["checkpoint_id"]
        out = Path(a.export_dir) / a.stage_id / cid
        args = ["route-commit-export", a.registry, a.stage_id, cid, out,
                "--forget-depth", a.forget_depth, "--forgetting-guard", a.forgetting_guard]
        r = subprocess.run([binary("ttb-reg"), *map(str, args)], capture_output=True, text=True)
        if r.stdout.strip():
            print(r.stdout.strip())
        if r.stderr.strip():
            sys.stderr.write(r.stderr.strip() + "\n")
        sys.exit(r.returncode)
    finally:
        if not a.keep_job:
            _sh.rmtree(job, ignore_errors=True)


EXEMPLAR_CAP_FOR_BRIDGE = C.EXEMPLAR_CAP


def cmd_merge_plan(a):
    _ttb_reg_passthrough(["merge-plan", a.registry, a.stage_id])


def cmd_merge_export(a):
    _ttb_reg_passthrough(["merge-export", a.registry, a.stage_id, a.out])


def cmd_route_fallback(a):
    order = ",".join(a.order) if a.order else "none"
    print(run_bin("ttb-reg", ["route-fallback", a.registry, a.modality, order]))


def cmd_registry(a):
    reg = C.Registry(a.registry)
    m = reg.load()
    rows = []
    for e in m.get("checkpoints", []):
        verified = not reg.verify(e)
        rows.append({"id": e["checkpoint_id"], "modality": e.get("modality"),
                     "parent": e.get("parent_checkpoint"),
                     "stack_count": e.get("stack_count"),
                     "val_loss": e.get("val_loss"),
                     "frozen": e.get("frozen_layers"),
                     "verified": verified,
                     "latest": e["checkpoint_id"] == m.get("latest")})
    print(json.dumps({"latest": m.get("latest"), "checkpoints": rows}, indent=2))


# ---------------------------------------------------------------------------
# eval: validation loss (ttb-train epochs=0)
# ---------------------------------------------------------------------------
def cmd_eval(a):
    reg = C.Registry(a.registry)
    if a.checkpoint:
        e = reg.verified(reg.resolve(a.checkpoint))
        model = reg.path_of(e, "safetensors_path")
        val = a.val or str(reg.path_of(e, "val_path"))
    else:
        model = Path(a.model)
        val = a.val
    tmp = Path(tempfile.mkdtemp(prefix="ttb_eval_"))
    try:
        raw = run_bin("ttb-train", ["--train", str(val), "--val", str(val),
                                    "--out", str(tmp), "--mode", "axis",
                                    "--seed", "0", "--epochs", "0", "--init", str(model)])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    s = json.loads(raw) if raw else {}
    print(json.dumps({"model": str(model), "final_val_loss": s.get("final_val_loss")}, indent=2))


# ---------------------------------------------------------------------------
# inspect-safetensors: ttb-st inspect
# ---------------------------------------------------------------------------
def cmd_inspect(a):
    info = json.loads(run_bin("ttb-st", ["inspect", a.model]))
    print(json.dumps(info, indent=2))


# ---------------------------------------------------------------------------
# hardware-check: frontend-only probe (no Rust needed)
# ---------------------------------------------------------------------------
def meminfo():
    vals = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, v = line.split(":", 1)
            if k in ("MemTotal", "MemAvailable"):
                vals[k] = int(v.split()[0]) // 1024
    except OSError:
        pass
    return vals.get("MemTotal", 0), vals.get("MemAvailable", 0)


def cmd_hardware_check(a):
    import ctypes, platform
    total, avail = meminfo()
    probe = min(a.probe_mb, avail * 0.5) if avail else a.probe_mb
    probe_ok = True
    try:
        buf = bytearray(int(probe) * 2**20)
        for i in range(0, len(buf), 4096):
            buf[i] = 1
        del buf
    except MemoryError:
        probe_ok = False
    gpu = HW.detect_gpu()  # [{name, vram_mb}] or None; shared probe in hardware.py
    info = {
        "cpu_count": os.cpu_count(),
        "mem_total_mb": total,
        "mem_available_mb": avail,
        "alloc_probe_mb": probe,
        "alloc_probe_ok": probe_ok,
        "recommended_max_rss_mb": int(avail * 0.6),
        "gpu": gpu,
        "gpu_plan": "gpu-requested,cpu-fallback" if gpu else "cpu",
        "gpu_backend": "not compiled (std-only build), training runs on CPU",
        "binaries_built": all((BIN / b).exists() for b in
                              ("ttb-train", "ttb-st", "ttb-filter", "ttb-mem")),
        "platform": platform.system(),
    }
    print(json.dumps(info, indent=2))
    if not probe_ok or (avail and avail < a.min_mb):
        sys.exit(4)


# ---------------------------------------------------------------------------
# plot: frontend-only plotting (matplotlib)
# ---------------------------------------------------------------------------
def cmd_plot(a):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        die("matplotlib not installed; cannot plot")
    run = Path(a.run)
    tel = run / "telemetry.jsonl"
    if not tel.exists():
        die(f"no telemetry.jsonl in {run}")
    steps = []
    for line in tel.read_text().splitlines():
        if line.strip():
            try:
                steps.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    steps = [r for r in steps if r.get("type") == "step"]
    if not steps:
        die("no step records to plot")

    METRICS = [
        "loss", "val_loss", "rss_mb", "accepted_ratio", "coverage_ratio",
        "rejected_noise_ratio", "axis_drift", "stack_activation_ratio",
        "disk_writes_mb", "loss_drop_per_mb_sec",
    ]

    def draw(upto):
        fig, axes = plt.subplots(2, 5, figsize=(20, 8))
        for ax, key in zip(axes.flat, METRICS):
            pts = [(r["step"], r[key]) for r in upto if r.get(key) is not None]
            if pts:
                ax.plot(*zip(*pts))
            ax.set_title(key)
            ax.set_xlabel("step")
            ax.grid(alpha=0.3)
        fig.suptitle(f"{steps[0].get('mode','')} run: {run.name}")
        fig.tight_layout()
        return fig

    fig = draw(steps)
    fig.savefig(run / "summary.png", dpi=100)
    plt.close(fig)
    out = {"summary_png": str(run / "summary.png")}
    try:
        from PIL import Image
    except ImportError:
        out["gif"] = "skipped: pillow not installed"
    print(json.dumps(out, indent=2))


def cmd_dashboard(a):
    DASH.main([f"--in={a.inp}", f"--out={a.out}", f"--title={a.title}", f"--refresh={a.refresh}"])


# ---------------------------------------------------------------------------
# ablate: orchestrate multiple ttb-train runs
# ---------------------------------------------------------------------------
def cmd_ablate(a):
    import statistics
    seeds = [int(x) for x in a.seeds.split(",")]
    base = Path(a.out) / "ablation"
    base.mkdir(parents=True, exist_ok=True)
    per_seed = {}
    matched_all = []
    for sd in seeds:
        common = dict(seed=sd, epochs=a.epochs, lr=a.lr, batch=a.batch,
                      coverage=a.coverage, eval_every=a.eval_every, device=a.device,
                      init=a.init, coupling=a.coupling_mode,
                      start_stacks=a.start_stacks, grow_every=a.grow_every,
                      max_stacks=a.max_stacks)
        sub = base / f"seed{sd}"

        def mode_run(mode, keep):
            o = sub / mode
            args = ["--train", a.train, "--val", a.val, "--out", str(o), "--mode", mode,
                    "--seed", sd, "--epochs", a.epochs, "--lr", a.lr, "--batch", a.batch,
                    "--keep", keep, "--coverage", a.coverage, "--eval-every", a.eval_every,
                    "--device", a.device, "--max-rss-mb", a.max_rss_mb,
                    "--coupling-mode", a.coupling_mode, "--anchor-lambda", a.anchor_lambda,
                    "--replay-ratio", a.replay_ratio,
                    "--start-stacks", a.start_stacks, "--grow-every", a.grow_every,
                    "--max-stacks", a.max_stacks]
            if a.init:
                args += ["--init", a.init]
            raw = run_bin("ttb-train", args)
            return json.loads(raw) if raw else {}

        axis = mode_run("axis", a.keep)
        matched = axis.get("accepted_ratio", 0) + axis.get("coverage_ratio", 0)
        matched_all.append(matched)
        per_seed[sd] = {
            "baseline": mode_run("baseline", a.keep),
            "random": mode_run("random", matched),
            "loss": mode_run("loss", a.keep),
            "axis": axis,
        }
    comparison = {}
    for mname in ("baseline", "random", "loss", "axis"):
        vals = [per_seed[sd][mname].get("final_val_loss") for sd in seeds]
        base_vals = [per_seed[sd]["baseline"].get("final_val_loss") for sd in seeds]
        deltas = [(v - b) for v, b in zip(vals, base_vals) if v is not None and b is not None]
        comparison[mname] = {
            "final_val_loss_mean": statistics.mean(vals) if vals else None,
            "final_val_loss_std": statistics.pstdev(vals) if vals else None,
            "delta_vs_baseline_mean": statistics.mean(deltas) if deltas else None,
            "train_ratio_mean": statistics.mean(
                (per_seed[sd][mname].get("accepted_ratio", 0) +
                 per_seed[sd][mname].get("coverage_ratio", 0)) for sd in seeds),
        }
    report = {
        "seeds": seeds, "epochs": a.epochs,
        "matched_keep_ratio_mean": statistics.mean(matched_all) if matched_all else 0,
        "same_initial_weights": a.init or "zeros",
        "same_batch_order": "identical file order per seed",
        "comparison": comparison, "per_seed": per_seed,
        "note": "selection ratios differ per mode; compare deltas with std before concluding",
    }
    (base / "ablation_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({"report": str(base / "ablation_report.json"),
                      "comparison": comparison}, indent=2))


# ---------------------------------------------------------------------------
# smoke: end-to-end smoke test (orchestrates Rust binaries)
# ---------------------------------------------------------------------------
def cmd_smoke(a):
    root = Path(a.out).resolve()
    if not (BIN / "ttb-train").exists():
        subprocess.run(["bash", str(ROOT / "kaggle_build.sh")], check=True, cwd=ROOT,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    reg = str(root / "checkpoints")
    data = str(root / "data")
    checks, facts = {}, {}
    # Smoke test needs an --input file for non-image fetch
    root.mkdir(parents=True, exist_ok=True)  # the input file below lives here
    input_file = root / "smoke_input.txt"
    if not input_file.exists():
        # Generate a small synthetic input file for smoke testing
        import random
        rng = random.Random(a.seed)
        lines = []
        for i in range(a.n):
            x = ",".join(f"{rng.uniform(-1,1):.6f}" for _ in range(a.dim))
            y = f"{rng.uniform(-1,1):.6f}"
            lines.append(f"1.000000,2.000000,0.000000|{y},{x}")
        # Known-bad rows and duplicates, so the filter checks below have an exact expectation.
        # 6 rows violate the text entropy range (meta[1] must be in [1, 6]); 6 are malformed.
        bad_rows = [f"1.000000,9.000000,0.000000|0.1,{','.join(['0.2'] * a.dim)}"] * 6
        bad_rows += ["not-a-row"] * 6
        duplicate_rows = lines[:10]
        lines = lines + bad_rows + duplicate_rows
        input_file.write_text("\n".join(lines) + "\n")

    rc, out, _ = cli("--seed", a.seed, "fetch", "--input", str(input_file),
                     "--modality", "text", "--out", data, "--dim", a.dim)
    if rc != 0:
        print(json.dumps({"root": str(root), "checks": checks, "facts": facts,
                          "error": "fetch failed", "stderr": out}, indent=2))
        sys.exit(1)
    fetched = json.loads(out)
    # Bad rows are split randomly between train and val, so count across both filters.
    fr = [fetched["train_filter"].get("drop_reasons", {}), fetched["val_filter"].get("drop_reasons", {})]
    bad_dropped = sum(r.get("text_entropy", 0) + r.get("parse", 0) for r in fr)
    dup_dropped = sum(r.get("duplicate", 0) + r.get("contaminated", 0) for r in fr)
    checks["filter_drops_bad_rows"] = bad_dropped == 12
    checks["filter_dedups_duplicates"] = dup_dropped >= 1
    facts["filter_bad_dropped"] = bad_dropped
    facts["filter_dup_dropped"] = dup_dropped
    tf = fetched["train_filter"].get("drop_reasons", {})
    train, val = fetched["train_path"], fetched["val_path"]
    ev = ["--epochs", "3", "--eval-every", "5"]

    rc, out, _ = cli("--seed", a.seed, "train", "--modality", "text", "--train", train, "--val", val,
                     "--out", str(root / "ck_root"), *ev, "--registry", reg)
    root_ck = json.loads(out)["checkpoint"] if rc == 0 else None
    checks["root_registered"] = root_ck is not None

    rc, out, _ = cli("--seed", a.seed, "stack-next", "--from-checkpoint", "latest", "--stacks", "1",
                     "--train", train, "--val", val, "--out", str(root / "stack1"), *ev,
                     "--registry", reg, "--modality", "text", "--replay-ratio", "0.2",
                     "--coupling-mode", "lowrank", "--anchor-lambda", "0.01")
    s1 = json.loads(out) if rc == 0 else {}
    checks["stack1_identity"] = rc == 0 and abs(s1.get("identity_val_loss", 999) - s1.get("parent_val_loss", 999)) < 1e-5
    checks["stack1_chained"] = s1.get("parent") == root_ck and s1.get("stack_count") == 1
    if rc == 0:
        t = C.read_tensors(Path(reg) / s1["checkpoint"] / "model.safetensors")
        facts["stack1_gate"] = t["stack_0.gate"][0] if "stack_0.gate" in t else 0.0
        facts["stack1_coupling_norm"] = s1["summary"].get("coupling_norm", 0)
        facts["stack1_val_gain"] = s1.get("parent_val_loss", 0) - s1.get("val_loss", 0)
        checks["stack_gate_learns"] = abs(facts["stack1_gate"]) > 1e-4
        checks["lowrank_coupling_learns"] = facts["stack1_coupling_norm"] > 1e-6
        checks["stack_reduces_val_loss"] = facts["stack1_val_gain"] > 0

    rc, out, _ = cli("--seed", a.seed, "stack-next", "--from-checkpoint", "latest", "--stacks", "1",
                     "--train", train, "--val", val, "--out", str(root / "stack2"), "--epochs", "2",
                     "--eval-every", "5", "--registry", reg, "--modality", "text", "--coupling-mode", "sparse")
    s2 = json.loads(out) if rc == 0 else {}
    checks["stack2_chained"] = rc == 0 and s2.get("stack_count") == 2 and s2.get("parent") == s1.get("checkpoint")

    bad = root / "checkpoints_bad"
    shutil.rmtree(bad, ignore_errors=True)
    shutil.copytree(reg, bad)
    latest_model = bad / json.loads((bad / "manifest.json").read_text())["checkpoints"][-1]["safetensors_path"]
    raw = bytearray(latest_model.read_bytes())
    raw[-1] ^= 0xFF
    latest_model.write_bytes(bytes(raw))
    rc, _, _ = cli("--seed", a.seed, "stack-next", "--from-checkpoint", "latest", "--stacks", "1",
                   "--train", train, "--val", val, "--out", str(root / "stack_bad"), "--epochs", "1",
                   "--registry", str(bad), "--modality", "text")
    checks["tampered_checkpoint_refused"] = rc == EXIT_REFUSED

    before_n = len(json.loads((Path(reg) / "manifest.json").read_text())["checkpoints"])
    rc, _, _ = cli("--seed", a.seed, "stack-next", "--from-checkpoint", "latest", "--stacks", "1",
                   "--train", train, "--val", val, "--out", str(root / "stack_refused"), "--epochs", "1",
                   "--registry", reg, "--modality", "text", "--rollback-tol", "-0.5")
    after_n = len(json.loads((Path(reg) / "manifest.json").read_text())["checkpoints"])
    checks["regression_guard_refuses_uncommitted"] = rc == EXIT_REFUSED and before_n == after_n

    rc, out, _ = cli("forgetting-check", "--registry", reg)
    checks["forgetting_check_runs"] = rc == 0 and json.loads(out)["prior"] != []

    rc, out, _ = cli("memory-recall", "--registry", reg, "--queries", val, "--k", "5", "--modality", "text")
    recall = json.loads(out) if rc == 0 else {}
    checks["memory_recall_runs"] = rc == 0 and recall.get("hit_rate") is not None

    checks["plot_stack"] = cli("plot", str(root / "stack1"))[0] == 0
    rc, _, _ = cli("--seed", a.seed, "ablate", "--train", train, "--val", val, "--out", str(root / "abl"),
                   "--epochs", "2", "--seeds", "0,1,2", "--init", str(root / "ck_root" / "model.safetensors"))
    checks["ablation_multiseed_report"] = rc == 0 and (root / "abl" / "ablation" / "ablation_report.json").exists()

    registry_view = json.loads(cli("registry", "--registry", reg)[1])
    report = {"root": str(root), "checkpoints": registry_view["checkpoints"], "memory_recall": recall,
              "facts": facts, "mixed_drops": fetched["train_filter"].get("drop_reasons", {}),
              "train_drops": fetched["train_filter"].get("drop_reasons", {}), "checks": checks,
              "passed": all(checks.values())}
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        sys.exit(1)


# ---------------------------------------------------------------------------
# parser
# ---------------------------------------------------------------------------
def build_parser():
    p = argparse.ArgumentParser(prog="cli.py",
                                description="Train The Best: Python frontend (Rust backend)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--config", default=None, help="ملف إعدادات JSON يُحمل الخيارات منه")

    sub = p.add_subparsers(dest="cmd", required=True)

    def reg_arg(s):
        s.add_argument("--registry", "--memory-dir", dest="registry",
                       default=str(ROOT / "checkpoints"))
        # Memory build spill: sorted runs go to --spill-dir when the working set exceeds
        # --max-ram-mb (0 = derive from available RAM when --spill-dir is given).
        s.add_argument("--spill-dir", default=None,
                       help="SSD directory for external-sort spill files (removed after each build)")
        s.add_argument("--max-ram-mb", type=int, default=0,
                       help="RAM budget in MiB for memory builds (0 = unlimited, or auto with --spill-dir)")

    def train_args(s):
        s.add_argument("--train", default="data/train.csv")
        s.add_argument("--val", default="data/val.csv")
        s.add_argument("--out", default="runs/latest")
        s.add_argument("--mode", choices=["baseline", "random", "loss", "axis"], default="axis")
        s.add_argument("--epochs", type=int, default=1)
        s.add_argument("--lr", type=float, default=0.05)
        s.add_argument("--batch", type=int, default=64)
        s.add_argument("--keep", type=float, default=0.5)
        s.add_argument("--coverage", type=float, default=0.07)
        s.add_argument("--eval-every", type=int, default=10)
        s.add_argument("--device", choices=["auto", "cpu", "gpu"], default="auto")
        s.add_argument("--max-rss-mb", type=float, default=0)
        s.add_argument("--coupling-mode", choices=["sparse", "lowrank", "dense-small"],
                       default="dense-small")
        s.add_argument("--anchor-lambda", type=float, default=0.0)
        s.add_argument("--replay-ratio", type=float, default=0.0)
        s.add_argument("--rollback-tol", type=float, default=0.05)
        s.add_argument("--forgetting-guard", type=float, default=0.05)
        s.add_argument("--forget-depth", type=int, default=2)
        s.add_argument("--start-stacks", type=int, default=0)
        s.add_argument("--grow-every", type=int, default=0)
        s.add_argument("--max-stacks", type=int, default=64)
        s.add_argument("--interactive", action="store_true")

    f = sub.add_parser("fetch", help="ingest a modality into train.csv / val.csv")
    f.add_argument("--modality", choices=["text", "photo", "video", "3d", "audio", "mixed"])
    f.add_argument("--image-dir", help="directory of image files to filter")
    f.add_argument("--input", help="input file of meta|y,x rows (non-image fetch)")
    f.add_argument("--out", default="data")
    f.add_argument("--dim", type=int, default=16)
    f.add_argument("--threads", type=int, default=2)
    f.add_argument("--val-ratio", type=float, default=0.15)
    f.add_argument("--y-val", type=float, default=1.0)
    f.add_argument("--contam", help="contamination keys file")
    f.set_defaults(fn=cmd_fetch)

    t = sub.add_parser("train", help="train; registers a checkpoint unless --no-register")
    t.add_argument("--modality", choices=["text", "photo", "video", "3d", "audio", "mixed"])
    t.add_argument("--from-checkpoint", help="latest | checkpoint id")
    t.add_argument("--freeze-base", action="store_true")
    t.add_argument("--freeze-prior", action="store_true")
    t.add_argument("--unfreeze-prior", action="store_true")
    t.add_argument("--no-register", action="store_true")
    train_args(t)
    reg_arg(t)
    t.set_defaults(fn=cmd_train)

    sn = sub.add_parser("stack-next", aliases=["expand-stack-train"],
                        help="append a stack to latest and train it")
    sn.add_argument("--from-checkpoint", required=True,
                    help="explicit parent checkpoint id (required; 'latest' is never implied)")
    sn.add_argument("--modality", choices=["text", "photo", "video", "3d", "audio", "mixed"])
    sn.add_argument("--stacks", type=int, default=1)
    sn.add_argument("--freeze-prior", action=argparse.BooleanOptionalAction, default=True)
    sn.add_argument("--unfreeze-prior", action="store_true")
    train_args(sn)
    reg_arg(sn)
    sn.set_defaults(fn=cmd_stack_next)

    x = sub.add_parser("expand-stack", help="identity-safe expansion without training")
    x.add_argument("--from-b", type=float, default=7)
    x.add_argument("--to-b", type=float, default=10)
    x.add_argument("--stacks", type=int, default=4)
    x.add_argument("--input")
    x.add_argument("--from-checkpoint", default="latest")
    x.add_argument("--output", default="expanded.safetensors")
    x.add_argument("--dry-run", action="store_true")
    reg_arg(x)
    x.set_defaults(fn=cmd_expand_stack)

    fc = sub.add_parser("forgetting-check",
                        help="before/after loss on prior checkpoints' validation sets")
    fc.add_argument("--checkpoint", default="latest")
    fc.add_argument("--depth", type=int, default=2,
                    help="older checkpoints checked: the parent and its ancestors")
    fc.add_argument("--forgetting-guard", type=float, default=0.05,
                    help="largest allowed (after - before) validation-loss increase")
    reg_arg(fc)
    fc.set_defaults(fn=cmd_forgetting_check)

    mr = sub.add_parser("memory-recall", help="top-k recall against a checkpoint's memory")
    mr.add_argument("--checkpoint", default="latest")
    mr.add_argument("--queries", required=True)
    mr.add_argument("--k", type=int, default=5)
    mr.add_argument("--modality", choices=["text", "photo", "video", "3d", "audio", "mixed"])
    reg_arg(mr)
    mr.set_defaults(fn=cmd_memory_recall)

    rg = sub.add_parser("registry", help="list checkpoints")
    reg_arg(rg)
    rg.set_defaults(fn=cmd_registry)

    rt = sub.add_parser("routes", help="show the routing index (stages, fallback order)")
    reg_arg(rt)
    rt.set_defaults(fn=cmd_routes)

    sa = sub.add_parser("stage-add", help="register a data stage (text, vision, filtered dataset, ...)")
    reg_arg(sa)
    sa.add_argument("--stage-id", required=True)
    sa.add_argument("--modality", required=True, choices=["text", "photo", "video", "3d", "audio", "mixed"])
    sa.add_argument("--priority", type=int, default=0, help="higher is routed first")
    sa.add_argument("--weight", type=float, default=1.0, help="tie-break inside a priority")
    sa.add_argument("--rollback-tol", dest="rollback_tol", type=float, default=None,
                    help="relative regression allowed by the gate (default 0.05)")
    sa.set_defaults(fn=cmd_stage_add)

    ix = sub.add_parser("index-stage", help="filter a dataset with ttb-filter, hash it, and build its index")
    reg_arg(ix)
    ix.add_argument("--stage-id", required=True)
    ix.add_argument("--input", required=True, help="filter-format file: meta|y,x per line")
    ix.add_argument("--dim", type=int, required=True)
    ix.set_defaults(fn=cmd_index_stage)

    rr = sub.add_parser("route", help="pick the committed checkpoint for a modality (with fallback)")
    reg_arg(rr)
    rr.add_argument("--modality", required=True)
    rr.add_argument("--dim", type=int, default=None, help="reject stages with a different dimension")
    rr.set_defaults(fn=cmd_route)

    rc = sub.add_parser("route-commit", help="gated commit of a candidate checkpoint to a stage")
    reg_arg(rc)
    rc.add_argument("--stage-id", required=True)
    rc.add_argument("--candidate", required=True, help="checkpoint id, e.g. ck-0004-text")
    rc.add_argument("--allow-bootstrap", action="store_true", help="allow bootstrap commit when stage has no active checkpoint")
    rc.set_defaults(fn=cmd_route_commit)

    gt = sub.add_parser("gpu-train-step",
                        help="worker -> register -> route-commit -> export (explicit parent only)")
    reg_arg(gt)
    gt.add_argument("--stage-id", required=True)
    gt.add_argument("--parent", required=True, help="explicit parent checkpoint id (never 'latest')")
    gt.add_argument("--modality", required=True, choices=["text", "photo", "video", "3d", "audio", "mixed"])
    gt.add_argument("--train", required=True, help="filter-format train CSV (Rust output, y,x rows)")
    gt.add_argument("--val", required=True, help="filter-format validation CSV (Rust output, y,x rows)")
    gt.add_argument("--epochs", type=int, default=3)
    gt.add_argument("--worker", choices=["ttb-cpu", "command"], default="ttb-cpu")
    gt.add_argument("--worker-cmd", default=None, help="external worker command (with --worker command)")
    gt.add_argument("--gpus", default="0,1", help="CUDA_VISIBLE_DEVICES for external workers")
    gt.add_argument("--job-dir", default=os.environ.get("TTB_JOB_DIR",
                    "/kaggle/temp/ttb-jobs" if Path("/kaggle/temp").exists() else str(ROOT / "runs" / "jobs")))
    gt.add_argument("--export-dir", default=os.environ.get("TTB_EXPORT_DIR",
                    "/kaggle/working/ttb/exports" if Path("/kaggle/working").exists() else str(ROOT / "exports")),
                    help="must be outside the registry")
    gt.add_argument("--keep-job", action="store_true", help="keep the scratch job directory")
    gt.add_argument("--forget-depth", default="2")
    gt.add_argument("--forgetting-guard", default="0.05")
    gt.set_defaults(fn=cmd_gpu_train_step)

    mp = sub.add_parser("merge-plan", help="verify a stage's active checkpoint and lineage; print the merge plan")
    reg_arg(mp)
    mp.add_argument("--stage-id", required=True)
    mp.set_defaults(fn=cmd_merge_plan)

    me = sub.add_parser("merge-export", help="write a verified, self-contained export outside the registry")
    reg_arg(me)
    me.add_argument("--stage-id", required=True)
    me.add_argument("--out", required=True, help="output directory, must be outside the registry")
    me.set_defaults(fn=cmd_merge_export)

    rf = sub.add_parser("route-fallback", help="set the fallback order for a modality")
    reg_arg(rf)
    rf.add_argument("--modality", required=True)
    rf.add_argument("--order", nargs="*", default=[], help="fallback stage modalities; empty clears it")
    rf.set_defaults(fn=cmd_route_fallback)

    e = sub.add_parser("eval", help="validation loss of a model or checkpoint")
    e.add_argument("--model")
    e.add_argument("--checkpoint")
    e.add_argument("--val")
    e.add_argument("--train", default="data/train.csv")
    reg_arg(e)
    e.set_defaults(fn=cmd_eval)

    i = sub.add_parser("inspect-safetensors", help="header + sidecar summary")
    i.add_argument("model")
    i.set_defaults(fn=cmd_inspect)

    h = sub.add_parser("hardware-check", help="RAM headroom and allocation probe")
    h.add_argument("--probe-mb", type=float, default=64)
    h.add_argument("--min-mb", type=float, default=512)
    h.set_defaults(fn=cmd_hardware_check)

    pl = sub.add_parser("plot", help="summary.png and training_progress.gif")
    pl.add_argument("run")
    pl.add_argument("--frames", type=int, default=20)
    pl.set_defaults(fn=cmd_plot)

    db = sub.add_parser("dashboard", help="لوحة مراقبة HTML من telemetry.jsonl")
    db.add_argument("--in", dest="inp", default="runs/telemetry.jsonl", help="ملف الإدخال")
    db.add_argument("--out", default="runs/dashboard.html", help="ملف HTML المخرج")
    db.add_argument("--title", default="لوحة مراقبة MyModel", help="عنوان اللوحة")
    db.set_defaults(fn=cmd_dashboard)

    ab = sub.add_parser("ablate", help="fair ablation with ablation_report.json")
    train_args(ab)
    ab.add_argument("--init")
    ab.add_argument("--seeds", default="0", help="comma-separated seeds, e.g. 0,1,2")
    ab.set_defaults(fn=cmd_ablate)

    sm = sub.add_parser("smoke", help="end-to-end offline smoke test")
    sm.add_argument("--out", default="runs/smoke")
    sm.add_argument("--n", type=int, default=4000)
    sm.add_argument("--dim", type=int, default=8)
    sm.set_defaults(fn=cmd_smoke)

    au = sub.add_parser("auto", help="تشغيل الخط الأوتوماتيكي الكامل (auto_pipeline.py)")
    au.add_argument("--data", default=None, help="مسار الداتاسيت (يُكتشف تلقائياً إذا حُذف)")
    au.add_argument("--out", default="runs/auto", help="مجلد المخرجات")
    au.add_argument("--seed", type=int, default=42)
    au.set_defaults(fn=cmd_auto)

    return p


def main(argv=None):
    parser = build_parser()
    if argv is None:
        argv = sys.argv[1:]
    # Peek for --config to load config file defaults
    peek, _ = parser.parse_known_args(argv)
    cfg = load_config(getattr(peek, "config", None))
    if cfg:
        # Apply config values as defaults on main parser
        main_dests = {action.dest for action in parser._actions if action.dest != "help"}
        parser.set_defaults(**{k: v for k, v in cfg.items() if k in main_dests})
        # Apply config values as defaults on all subparsers
        for action in parser._actions:
            if isinstance(action, argparse._SubParsersAction):
                for subparser in action.choices.values():
                    sub_dests = {act.dest for act in subparser._actions if act.dest != "help"}
                    subparser.set_defaults(**{k: v for k, v in cfg.items() if k in sub_dests})
    a = parser.parse_args(argv)
    try:
        if getattr(a, "spill_dir", None) and not getattr(a, "max_ram_mb", 0):
            a.max_ram_mb = HW.spill_budget_mb()
        a.fn(a)
    except C.Refused as e:
        print(f"refused: {e}", file=sys.stderr)
        sys.exit(EXIT_REFUSED)
    except BrokenPipeError:
        sys.exit(0)


if __name__ == "__main__":
    main()

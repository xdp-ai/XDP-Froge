#!/usr/bin/env python3
"""brain_runner: hardware-aware orchestrator for the whole pipeline. Model-agnostic.

  python3 pipeline/brain_runner.py --model <url|org/repo> --data <path> [--publish-repo R --publish]
  python3 pipeline/brain_runner.py --model <url|org/repo> --data <path> --dry-run
"""
import argparse, json, os, shutil, subprocess, sys, threading, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(HERE / "backends")]
import auto_expand, auto_tune, data_prep, hf_input, make_profile, registry_meta  # noqa: E402


def load_secrets_file():
    p = ROOT / ".secrets.env"
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def parse_nvidia_smi(text, warn=None):
    """Parse `--query-gpu=name,memory.total,memory.free,compute_cap --format=csv,noheader,nounits`.
    Rows with unusable memory fields (MIG slices, [N/A], containers) are skipped; a non-numeric
    compute capability becomes 0 (unknown) with a warning instead of a silent guess."""
    gpus = []
    for line in (l for l in text.splitlines() if l.strip()):
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 3:
            if warn: warn(f"skipped unparsable nvidia-smi row: {line!r}")
            continue
        total, free = _num(parts[1]), _num(parts[2])
        if total is None or free is None:
            if warn: warn(f"skipped GPU row without memory figures: {parts[0]!r}")
            continue
        cc_raw = parts[3] if len(parts) > 3 else ""
        cc_val = _num(cc_raw)
        if cc_val is None:
            if warn and cc_raw: warn(f"non-numeric compute capability {cc_raw!r}: treated as unknown (0)")
            cc = 0
        else:
            cc = int(cc_val)
        gpus.append({"index": len(gpus), "name": parts[0], "total_gb": round(total / 1024, 2),
                     "free_gb": round(free / 1024, 2), "cc": cc})
    return gpus


def _nvidia_smi(warn=None):
    if not shutil.which("nvidia-smi"):
        return []
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free,compute_cap",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return parse_nvidia_smi(out, warn)


def live_free_gb(index=0):
    """Re-query free VRAM now (not the cached start-of-run value)."""
    try:
        import torch
        if torch.cuda.is_available():
            return round(torch.cuda.mem_get_info(index)[0] / 1e9, 2)
    except ImportError:
        pass
    gpus = _nvidia_smi()
    return gpus[index]["free_gb"] if len(gpus) > index else 0.0


def generation_room_ok(free_gb, layers, hidden, model_gb, max_new=512, kv_heads_ratio=1.0):
    """KV-cache estimate: 2 (K,V) * layers * hidden * tokens * 2 bytes * kv_heads_ratio."""
    kv_gb = 2 * layers * hidden * max_new * 2 * kv_heads_ratio / 1e9
    need = model_gb + kv_gb + 0.5
    return {"ok": free_gb >= need, "free_gb": free_gb, "need_gb": round(need, 3), "kv_gb": round(kv_gb, 3)}


def profile_hardware(warn=None):
    info = {"gpus": [], "cpu_cores": os.cpu_count() or 1, "ram_gb": None, "disk_free_gb": None, "source": "none"}
    try:
        import torch
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                p = torch.cuda.get_device_properties(i)
                free, total = torch.cuda.mem_get_info(i)
                info["gpus"].append({"index": i, "name": p.name, "total_gb": round(total / 1e9, 2),
                                     "free_gb": round(free / 1e9, 2), "cc": p.major})
            info["source"] = "torch"
    except ImportError:
        pass
    if not info["gpus"]:
        info["gpus"] = _nvidia_smi(warn)
        info["source"] = "nvidia-smi" if info["gpus"] else info["source"]
    try:
        import psutil
        info["ram_gb"] = round(psutil.virtual_memory().available / 1e9, 2)
    except ImportError:
        try:
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemAvailable:"):
                    info["ram_gb"] = round(int(line.split()[1]) / 1e6, 2)
        except OSError:
            pass
    info["disk_free_gb"] = round(shutil.disk_usage(ROOT).free / 1e9, 2)
    return info


def _has(module):
    try:
        __import__(module)
        return True
    except ImportError:
        return False


def choose_plan(hw, arch, tokens, overrides=None, has_bnb=False, has_sdpa=True):
    overrides = overrides or {}
    gpu = hw["gpus"][0] if hw["gpus"] else None
    if gpu:
        dtype, free, device = ("bf16" if gpu["cc"] >= 8 else "fp16"), gpu["free_gb"], "cuda"
    else:
        dtype, free, device = "fp32", 0.0, "cpu"
    tight = gpu is not None and free < 12
    optimizer = "paged_adamw_8bit" if (device == "cuda" and has_bnb and tight) else "adamw_torch"
    lora_r = 8 if tight else 16
    seq = auto_tune.choose_seq_len(free, 1024)
    accum = auto_tune.choose_grad_accum(seq)
    steps = auto_tune.choose_steps(tokens, seq, accum)
    model_gb = 2 * 12 * arch["layers"] * arch["hidden"] ** 2 / 1e9
    plan = {"device": device, "dtype": dtype, "attn_impl": "sdpa" if has_sdpa else "eager",
            "optimizer": optimizer, "max_seq_len": seq, "grad_accum": accum, "steps": steps,
            "lora_r": lora_r, "sequential_eval": device == "cpu" or free < 2.5 * model_gb,
            "model_gb_fp16": round(model_gb, 3)}
    applied = {k: v for k, v in overrides.items() if v is not None}
    plan.update(applied)
    if "lora_alpha" not in applied:
        plan["lora_alpha"] = 2 * plan["lora_r"]
    plan["overrides"] = sorted(applied)
    return plan


def vram_snapshot():
    hw = profile_hardware()
    return [{"name": g["name"], "free_gb": g["free_gb"], "total_gb": g["total_gb"]} for g in hw["gpus"]]


class Log:
    def __init__(self, run_dir):
        self.t0 = time.time()
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.tele = self.run_dir / "telemetry.jsonl"
        self.tty = sys.stdout.isatty()
        try:
            from rich.console import Console
            self.console = Console()
        except ImportError:
            self.console = None

    def _c(self, code, s):
        return f"\x1b[{code}m{s}\x1b[0m" if self.tty else s

    def _print(self, s):
        (self.console.print if self.console else print)(s)

    def event(self, kind, **data):
        with open(self.tele, "a", encoding="utf-8") as f:
            f.write(json.dumps({"t": round(time.time() - self.t0, 2), "kind": kind, **data}, ensure_ascii=False) + "\n")

    def stage(self, name):
        self._print(self._c("1;36", f"\n== {name}  [{time.time() - self.t0:7.1f}s elapsed]"))
        self.event("stage", name=name)

    def info(self, msg):
        self._print(f"   {msg}")
        self.event("info", msg=msg)

    def ok(self, msg):
        self._print(self._c("32", f"   OK  {msg}"))
        self.event("ok", msg=msg)

    def warn(self, msg):
        self._print(self._c("33", f"   WARN {msg}"))
        self.event("warn", msg=msg)

    def snapshot(self, label):
        snap = vram_snapshot()
        self.info(f"{label}: VRAM " + (", ".join(f"{g['name']} {g['free_gb']}/{g['total_gb']} GB free" for g in snap) or "no GPU"))
        self.event("snapshot", label=label, gpus=snap)


def watch_progress(tele_path, total, log, stop):
    last = 0
    start = time.time()
    while not stop.is_set():
        time.sleep(5)
        if not tele_path.exists():
            continue
        lines = [l for l in tele_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if not lines:
            continue
        rec = json.loads(lines[-1])
        step = rec.get("step", 0)
        if step and step != last:
            last = step
            eta = (time.time() - start) / step * (total - step)
            filled = int(30 * step / max(1, total))
            bar = "#" * filled + "-" * (30 - filled)
            log.info(f"[{bar}] {step}/{total} loss={rec.get('loss', 0):.4f} lr={rec.get('lr', 0):.2e} eta={eta/60:.1f} min")


def run(model_input, data_path, publish_enabled=False, publish_repo="", dry_run=False, overrides=None, run_root=None):
    load_secrets_file()
    run_dir = Path(run_root or ROOT / "runs" / "brain" / time.strftime("%Y%m%d-%H%M%S"))
    log = Log(run_dir)
    report = {"model_input": model_input, "data": str(data_path), "dry_run": dry_run, "fallbacks": [],
              "errors": []}

    log.stage("1/10 hardware")
    hw = profile_hardware(warn=log.warn)
    report["hardware"] = hw
    log.info(f"GPUs: {len(hw['gpus'])} | RAM free: {hw['ram_gb']} GB | CPU cores: {hw['cpu_cores']} | disk free: {hw['disk_free_gb']} GB")
    for g in hw["gpus"]:
        log.info(f"  gpu{g['index']}: {g['name']} cc={g['cc']} free {g['free_gb']}/{g['total_gb']} GB")
    if not hw["gpus"]:
        log.warn("no CUDA GPU: training will run on CPU and be very slow")

    log.stage("2/10 model input")
    repo = hf_input.parse_repo(model_input)
    log.ok(f"repo id: {repo}")
    if not Path(data_path).exists():
        raise FileNotFoundError(f"data not found: {data_path}")

    log.stage("3/10 architecture and tokens")
    tok_token = os.environ.get("HF_TOKEN") or None
    base_dir = None
    if dry_run:
        try:
            from huggingface_hub import hf_hub_download
            cfg = json.loads(Path(hf_hub_download(repo, "config.json", token=tok_token)).read_text(encoding="utf-8"))
        except Exception as e:
            log.warn(f"dry-run could not read config ({type(e).__name__}); using a generic 24x896 layout")
            cfg = {"num_hidden_layers": 24, "hidden_size": 896}
        tokens, method = data_prep.count_tokens(data_path)
    else:
        from huggingface_hub import snapshot_download
        base_dir = Path(snapshot_download(repo_id=repo, local_dir=str(ROOT / "models" / repo.split("/")[-1].lower() / "base"),
                                          token=tok_token))
        cfg = json.loads((base_dir / "config.json").read_text(encoding="utf-8"))
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(base_dir))
        tokens, method = data_prep.count_tokens(data_path, tokenizer)
    layers_before = cfg["num_hidden_layers"]
    arch = {"layers": layers_before, "hidden": cfg["hidden_size"]}
    log.ok(f"layers (before expansion): {layers_before} | hidden: {arch['hidden']} | tokens: {tokens:,} ({method})")

    log.stage("4/10 plan (auto-selected)")
    has_bnb, has_sdpa = _has("bitsandbytes"), True
    plan = choose_plan(hw, arch, tokens, overrides, has_bnb, has_sdpa)
    report["plan"] = plan
    for k, v in plan.items():
        log.info(f"{k:>15}: {v}")
    if dry_run:
        log.ok("dry run: no weights downloaded, no training")
        log.event("report", **report)
        (run_dir / "run_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        return report

    log.stage("5/10 profile and data split")
    prof = make_profile.build_profile(repo, plan["dtype"], plan["attn_impl"], publish_repo,
                                      max_seq_len=plan["max_seq_len"], grad_accum=plan["grad_accum"],
                                      lora_r=plan["lora_r"], lora_alpha=plan["lora_alpha"],
                                      optimizer=plan["optimizer"], lr=1e-4)
    prof_path = make_profile.write_profile(prof, ROOT / "configs" / "models" / "active.json")
    log.ok(f"profile written: {prof_path}")
    name = prof["model_name"]
    train_path, val_path = data_path, None
    if not str(data_path).endswith(".bin"):
        train_path, val_path = data_prep.split_jsonl(data_path, run_dir / "data", val_fraction=0.02)
    log.ok(f"train: {train_path} | val: {val_path or 'none'}")

    log.stage("6/10 auto token-budget expansion")
    import expand_model, model_io, model_profile
    try:
        expand_model.check_supported(model_io.all_tensors(base_dir), cfg)
        layout_ok = True
    except expand_model.UnsupportedLayout as e:
        layout_ok = False
        log.warn(f"layout not expandable: {e}")
    free_gb = hw["gpus"][0]["free_gb"] if hw["gpus"] else 0.0
    decision = auto_expand.decide(tokens, layers_before, arch["hidden"], free_gb, layout_ok)
    log.info(f"decision: +{decision['add']} layer(s) | {decision['reason']}")
    log.info(f"inputs: {decision['inputs']}")
    train_base = base_dir
    if decision["add"] > 0:
        exp = expand_model.expand(base_dir, run_dir / f"expanded_{decision['add']}", add=decision["add"])
        train_base = Path(exp["out"])
        log.ok(f"expanded {exp['layers_before']} -> {exp['layers_after']} layers")

    log.stage("7/10 train")
    log.snapshot("before training")
    from backends.hf_peft_backend import HFPeftBackend
    targets = model_profile.resolve_lora_targets(prof, model_io.all_tensors(base_dir))
    log.info(f"lora targets: {targets}")
    adapter_dir = run_dir / "adapter"
    stop = threading.Event()
    watcher = threading.Thread(target=watch_progress, args=(adapter_dir / "telemetry.jsonl", plan["steps"], log, stop), daemon=True)
    watcher.start()
    t_train = time.time()
    try:
        HFPeftBackend(prof).train(str(train_base), train_path, str(adapter_dir), plan["steps"], val_path=val_path,
                                  extra_summary={"auto_expand": decision, "tokens": tokens, "plan": plan})
    finally:
        stop.set()
        watcher.join(timeout=10)
    log.ok(f"training finished in {(time.time() - t_train) / 60:.1f} min")
    log.snapshot("after training")

    log.stage("8/10 merge, sha256, lineage")
    merged = run_dir / "merged"
    HFPeftBackend(prof).merge(str(train_base), str(adapter_dir), str(merged))
    report["merge"] = {"written": True, "structural_check": "layers equal, finite weights (backend)",
                       "numeric_check": "run scripts/verify_merge on a GPU host for the full comparison"}
    layers_after = model_io.read_config(merged)["num_hidden_layers"]
    lineage = registry_meta.build_lineage(prof, merged, layers_before, [str(adapter_dir)], None, False,
                                          f"{name}-add{decision['add']}")
    lineage["auto_expand"] = decision
    log.ok(f"merged: layers {layers_before} -> {layers_after} | sha256 files: {len(lineage['sha256'])}")

    log.stage("9/10 acceptance gate")
    accepted, reason = False, "no general-text set at data/general.jsonl (forgetting cannot be measured)"
    general = ROOT / "data" / "general.jsonl"
    latest = ROOT / "runs" / "latest.json"
    room = generation_room_ok(live_free_gb(), layers_before, arch["hidden"], plan["model_gb_fp16"], 512)
    log.info(f"live VRAM before evaluation: {room}")
    if not room["ok"] and plan["device"] == "cuda":
        reason = f"insufficient VRAM for 512-token evaluation: {room}"
        report["fallbacks"].append("evaluation skipped: insufficient live VRAM")
        log.warn(reason)
    elif general.exists() and val_path:
        task = run_dir / "eval_task.jsonl"
        rows = [data_prep.normalize_record(r) for r in data_prep.read_rows(val_path)]
        task.write_text("".join(json.dumps({"text": v if k == "text" else "\n".join(m["content"] for m in v)},
                                           ensure_ascii=False) + "\n" for k, v in rows), encoding="utf-8")
        ev = run_dir / "eval.json"
        for mp, label in ((base_dir, "base"), (merged, "after")):
            subprocess.run(["python3", str(HERE / "eval_baseline.py"), "--model", str(mp), "--label", label,
                            "--task", str(task), "--general", str(general), "--out", str(ev)], check=True)
        cmd = ["python3", str(HERE / "promote.py"), "--eval", str(ev), "--candidate", str(merged),
               "--latest", str(latest), "--max-forgetting", "0.02", "--min-task-gain", "0.01", "--rollback-tol", "0.10"]
        if not latest.exists():
            cmd.append("--allow-bootstrap")
        gate = subprocess.run(cmd)
        accepted, reason = gate.returncode == 0, f"gate exit {gate.returncode}"
        report["eval"] = json.loads(ev.read_text(encoding="utf-8"))
    lineage["accepted"] = accepted
    registry_meta.validate_lineage(lineage, prof)
    registry_meta.write_lineage(merged, lineage)
    if accepted:
        registry_meta.update_latest(latest, lineage)
        log.ok("latest.json updated (accepted)")
    else:
        log.warn(f"latest.json unchanged: {reason}")
    report["gate"] = {"accepted": accepted, "reason": reason}
    report["auto_expand"] = decision
    report["layers"] = {"before": layers_before, "after": layers_after}
    report["lineage"] = lineage

    log.stage("10/10 publish (explicit only)")
    if publish_enabled and publish_repo and accepted:
        from huggingface_hub import HfApi
        api = HfApi(token=tok_token)
        api.create_repo(publish_repo, repo_type="model", private=True, exist_ok=True)
        api.upload_folder(folder_path=str(merged), repo_id=publish_repo, repo_type="model",
                          commit_message="verdict: accepted by acceptance gate")
        log.ok(f"pushed (private) to {publish_repo}")
        report["published"] = publish_repo
    else:
        log.info("not pushed: needs publish enabled, a repo, and an accepted gate")

    report["hardware_snapshot"] = hw
    report["plan"] = plan
    summary = {"model": repo, "layers_before": layers_before, "layers_after": layers_after,
               "added_layers": decision["add"], "tokens": tokens, "steps": plan["steps"],
               "dtype": plan["dtype"], "optimizer": plan["optimizer"], "accepted": accepted,
               "elapsed_min": round((time.time() - log.t0) / 60, 1)}
    report["summary"] = summary
    (run_dir / "run_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    log.event("report", **summary)
    log._print("\n" + "\n".join(f"{k:>16}: {v}" for k, v in summary.items()))
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description="MyModel brain: hardware-aware end-to-end runner")
    ap.add_argument("--model", required=True, help="Hugging Face model URL or org/repo id")
    ap.add_argument("--data", required=True, help=".jsonl rows or a token shard (.bin)")
    ap.add_argument("--publish-repo", default="")
    ap.add_argument("--publish", action="store_true", help="push only after an accepted gate")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--set", action="append", default=[], help="override KEY=VALUE (repeatable)")
    a = ap.parse_args(argv)
    overrides = {}
    for kv in a.set:
        k, v = kv.split("=", 1)
        overrides[k] = int(v) if v.isdigit() else (float(v) if v.replace(".", "", 1).isdigit() else v)
    run(a.model, a.data, a.publish, a.publish_repo, a.dry_run, overrides)


if __name__ == "__main__":
    main()


def prepare_datasets(datasets, out_path):
    """Merge one file, a folder of .jsonl files, or a list of either into one deduplicated jsonl.
    Invalid rows are skipped and counted; nothing is guessed."""
    import hashlib
    paths = [datasets] if isinstance(datasets, (str, Path)) else list(datasets)
    files = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            files += sorted(p.rglob("*.jsonl"))
        elif p.is_file():
            files.append(p)
        else:
            raise FileNotFoundError(f"dataset not found: {p}")
    if not files:
        raise FileNotFoundError("no .jsonl files found in the given datasets")
    seen, kept, skipped = set(), [], 0
    for f in files:
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                data_prep.normalize_record(row)
            except (json.JSONDecodeError, ValueError):
                skipped += 1
                continue
            digest = hashlib.sha256(line.encode("utf-8")).hexdigest()
            if digest in seen:
                continue
            seen.add(digest)
            kept.append(line)
    if not kept:
        raise ValueError(f"no valid rows in {len(files)} file(s); {skipped} skipped")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(kept) + "\n", encoding="utf-8")
    return {"path": str(out), "files": len(files), "rows": len(kept), "skipped": skipped}


def brainrunner(hf_repo_input, hf_repo_output=None, datasets=None, publish_always=False, **kwargs):
    """One call: train, merge, verify, gate, and optionally publish.

    hf_repo_input   Hugging Face URL or org/repo of the base model (any causal LM on the Hub)
    hf_repo_output  org/repo to publish to. Publishing happens only after an accepted gate,
                    unless publish_always=True.
    datasets        a .jsonl file, a folder of .jsonl files, or a list of either
    kwargs          overrides, e.g. overrides={"lora_r": 8}, dry_run=True, run_root=...
    """
    if datasets is None:
        raise ValueError("datasets is required: a .jsonl file, a folder, or a list")
    load_secrets_file()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    run_root = Path(kwargs.pop("run_root", None) or ROOT / "runs" / "brain" / stamp)
    merged = prepare_datasets(datasets, run_root / "data" / "merged.jsonl")
    if publish_always:
        raise NotImplementedError("publish_always is not implemented: publishing is gated; leave it False")
    publish = bool(hf_repo_output)
    report = run(hf_repo_input, merged["path"], publish_enabled=publish,
                 publish_repo=hf_repo_output or "", run_root=run_root, **kwargs)
    report["datasets"] = merged
    report["publish_policy"] = "always" if publish_always else "only after accepted gate"
    (run_root / "run_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return report


BrainRunner = brainrunner

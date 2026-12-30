"""Minimal training loop writing `telemetry.jsonl` compatible with `dashboard/`."""

import hashlib
import json
import math
import os
import shutil
import time
from collections import defaultdict
from pathlib import Path
from typing import Optional
from .optim import CosineScheduler
from .system_log import system_log


def train_loop(
    model,
    batches,
    steps=None,
    out_dir: str = "runs/auto",
    peak_lr: float = 1e-4,
    min_lr: float = 1e-5,
    warmup_steps: int = 10,
    log_every: int = 1,
    save_every: int = 50,
):
    if not steps or steps <= 0:
        steps = len(batches)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tele_path = out / "telemetry.jsonl"
    sched = CosineScheduler(peak_lr, min_lr, warmup_steps, steps)
    model.init_adamw(lr=peak_lr)
    t0 = time.time()
    losses = []
    total_tokens = 0
    last_ckpt = None

    with open(tele_path, "a", encoding="utf-8") as f:
        for step in range(steps):
            step_t0 = time.time()
            input_ids, targets = batches[step % len(batches)]
            step_tokens = int(input_ids.shape[0] * input_ids.shape[1])
            lr = sched.lr_at(step)
            loss = model.train_step(input_ids, targets, lr)
            losses.append(loss)

            now = time.time()
            step_dt = max(now - step_t0, 1e-6)
            elapsed = max(now - t0, 1e-6)
            total_tokens += step_tokens
            tok_s = step_tokens / step_dt
            avg_tok_s = total_tokens / elapsed
            eta_s = (steps - (step + 1)) * (elapsed / (step + 1))
            ppl = math.exp(min(loss, 20.0)) if math.isfinite(loss) else float("inf")

            rec = {
                "step": step + 1,
                "total_steps": steps,
                "loss": round(loss, 6),
                "ppl": round(ppl, 4) if math.isfinite(ppl) else None,
                "lr": lr,
                "tokens": total_tokens,
                "tok_s": round(tok_s, 1),
                "avg_tok_s": round(avg_tok_s, 1),
                "step_ms": round(step_dt * 1000.0, 1),
                "elapsed_s": round(elapsed, 3),
                "eta_s": round(eta_s, 1),
                "model_type": model.model_type,
            }
            f.write(json.dumps(rec) + "\n")

            if (step + 1) % max(1, log_every) == 0 or step == 0 or (step + 1) == steps:
                print(
                    f"step {step + 1}/{steps} | loss={loss:.4f} | ppl={ppl:.2f} | "
                    f"lr={lr:.2e} | tok/s={tok_s:.1f} (avg {avg_tok_s:.1f}) | "
                    f"ms={step_dt * 1000.0:.1f} | eta={eta_s:.0f}s"
                )

            if save_every > 0 and ((step + 1) % save_every == 0 or (step + 1) == steps):
                ckpt_dir = out / f"checkpoint-{step + 1}"
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                model.save_safetensors(str(ckpt_dir / "model.safetensors"))
                if last_ckpt is not None and last_ckpt != ckpt_dir and last_ckpt.exists():
                    shutil.rmtree(last_ckpt, ignore_errors=True)
                    print(f"[DELETED] {last_ckpt}")
                last_ckpt = ckpt_dir
                print(f"[SAVED] {ckpt_dir}")

    return {"steps": steps, "losses": losses, "total_tokens": total_tokens, "telemetry": str(tele_path)}


def train(
    model_dir: str,
    data_path: str,
    out_dir: str = "runs/auto",
    steps=None,
    seq_len: Optional[int] = None,
    lr: float = 1e-4,
    min_lr: float = 1e-5,
    warmup_ratio: float = 0.03,
    weight_decay: float = 0.01,
    lora_r: int = 8,
    lora_alpha: float = 16.0,
    lora_dropout: float = 0.0,
    lora_targets=None,
    save_every: int = 50,
    log_every: int = 1,
    target_tokens_per_step: int = 4096,
    grad_accum: Optional[int] = None,
    val_data_path: Optional[str] = None,
    grpo_data_path: Optional[str] = None,
    gradient_checkpointing: bool = False,
    flash_attention: bool = False,
    gradient_clip: Optional[float] = None,
    label_smoothing: float = 0.0,
    swa: bool = False,
    fp8: bool = False,
    world_size: int = 1,
    curriculum: bool = False,
    kv_cache_quant: bool = False,
    qlora: bool = False,
    strict: bool = False,
) -> str:
    """Run the 100% pure-Rust automated training loop (`mymodel._C.train_rust`)."""
    from . import _backend as _C
    from .cluster import auto_seq_len_for_vram, auto_grad_accum_for_vram, detect_gpus

    if not (0.0 <= lora_dropout < 1.0):
        raise ValueError(f"lora_dropout must be in [0, 1), got {lora_dropout}")
    if gradient_checkpointing and lora_dropout > 0.0:
        raise ValueError(
            "lora_dropout cannot be combined with gradient_checkpointing: "
            "recomputation would draw a different dropout mask and corrupt gradients. "
            "Set lora_dropout=0.0 or disable gradient_checkpointing."
        )

    unimplemented = [
        name for enabled, name in [
            (flash_attention, "flash_attention"),
            (fp8, "fp8"),
            (kv_cache_quant, "kv_cache_quant"),
            (qlora, "qlora"),
            (curriculum, "curriculum"),
        ] if enabled
    ]
    if unimplemented:
        msg = f"Unimplemented option(s) requested: {', '.join(unimplemented)}"
        if strict:
            raise NotImplementedError(msg + " (pass strict=False to ignore and warn only)")
        system_log(msg + " — ignoring (strict=False)", "WARNING")

    # Auto-compute seq_len from VRAM if not specified
    if seq_len is None:
        gpus = detect_gpus()
        if gpus:
            min_free = min(g["free_vram_mb"] for g in gpus)
            seq_len = auto_seq_len_for_vram(min_free)
        else:
            seq_len = 128

    # Auto-compute grad_accum from VRAM if not specified
    if grad_accum is None or grad_accum <= 0:
        gpus = detect_gpus()
        if gpus:
            min_free = min(g["free_vram_mb"] for g in gpus)
            grad_accum = auto_grad_accum_for_vram(min_free, seq_len)
        else:
            grad_accum = 1

    import threading

    stop_tail = threading.Event()
    tele_file = Path(out_dir) / "telemetry.jsonl"

    def _tail_telemetry() -> None:
        pos = 0
        if tele_file.is_file():
            try:
                pos = tele_file.stat().st_size
            except OSError:
                pos = 0
        while not stop_tail.is_set():
            if tele_file.is_file():
                try:
                    with tele_file.open("r", encoding="utf-8") as tf:
                        tf.seek(pos)
                        for line in tf:
                            line = line.strip()
                            if not line:
                                continue
                            try:
                                r = json.loads(line)
                                print(
                                    f"[XDP] step {r.get('step')}/{r.get('total_steps')} | "
                                    f"loss={r.get('loss', 0):.4f} | ema={r.get('ema_loss', 0):.4f} | "
                                    f"ppl={r.get('ppl', 0):.2f} | lr={r.get('lr', 0):.2e} | "
                                    f"tok/s={r.get('tok_s', 0):.1f} | eta={r.get('eta_s', 0):.0f}s",
                                    flush=True,
                                )
                            except json.JSONDecodeError:
                                pass
                        pos = tf.tell()
                except OSError:
                    pass
            stop_tail.wait(1.0)

    tail_thread = threading.Thread(target=_tail_telemetry, daemon=True)
    tail_thread.start()
    try:
        telemetry = _C.train_rust(
            str(model_dir),
            str(data_path),
            str(out_dir),
            steps,
            seq_len,
            lr,
            min_lr,
            warmup_ratio,
            weight_decay,
            lora_r,
            lora_alpha,
            lora_dropout,
            list(lora_targets) if lora_targets is not None else None,
            save_every,
            log_every,
            target_tokens_per_step,
            grad_accum,
            str(val_data_path) if val_data_path is not None else None,
            gradient_checkpointing,
            flash_attention,
            gradient_clip,
            label_smoothing,
            swa,
            fp8,
            world_size,
            kv_cache_quant,
            qlora,
            curriculum,
        )
    finally:
        stop_tail.set()
        tail_thread.join(timeout=2.0)
    if swa:
        _swa_average(out_dir, keep_last=5)
    run_grpo(
        model_dir=model_dir,
        out_dir=out_dir,
        data_path=grpo_data_path,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
    )
    return telemetry


def _swa_average(out_dir: str, keep_last: int = 5) -> None:
    """Stochastic Weight Averaging: average the last N checkpoints into `swa/adapter.safetensors`."""
    try:
        from safetensors import safe_open
        from safetensors.numpy import save_file
        import numpy as np
    except Exception:
        system_log("SWA skipped: safetensors/numpy library not available", "WARNING")
        return

    root = Path(out_dir)
    ckpts = sorted(
        [p for p in root.glob("checkpoint-*") if (p / "adapter.safetensors").is_file()],
        key=lambda p: int(p.name.split("-", 1)[1]),
    )
    if not ckpts:
        system_log("SWA skipped: no checkpoints found", "WARNING")
        return
    selected = ckpts[-keep_last:]
    system_log(f"SWA averaging {len(selected)} checkpoints: {[p.name for p in selected]}")

    tensors: dict[str, list] = defaultdict(list)
    for ckpt in selected:
        with safe_open(str(ckpt / "adapter.safetensors"), framework="np") as f:
            for key in f.keys():
                tensors[key].append(f.get_tensor(key))

    averaged: dict[str, np.ndarray] = {}
    for key, vals in tensors.items():
        stacked = np.stack(vals, axis=0)
        averaged[key] = np.mean(stacked, axis=0)

    if len(selected) < 2:
        system_log("SWA skipped: need at least 2 checkpoints", "WARNING")
        return
    best_dir = root / "swa"  # never overwrite the validation-selected best/
    best_dir.mkdir(parents=True, exist_ok=True)
    save_file(averaged, str(best_dir / "adapter.safetensors"), metadata={"format": "np"})
    (best_dir / "trainer_state.json").write_text(
        json.dumps(
            {
                "swa": True,
                "swa_checkpoints": [p.name for p in selected],
                "swa_count": len(selected),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    system_log(f"SWA saved -> {best_dir / 'adapter.safetensors'}")


def _read_jsonl(path: Path):
    rows = []
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if isinstance(row, str):
                row = {"prompt": row}
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object or string")
            rows.append(row)
    return rows


def _grpo_examples(data_path):
    if data_path is not None:
        path = Path(data_path)
        if not path.is_file():
            system_log(f"GRPO skipped: dataset not found: {path}", "WARNING")
            return []
        rows = _read_jsonl(path)
    else:
        path = Path("data/grpo.jsonl")
        prompts_path = Path("data/prompts.jsonl")
        rewards_path = Path("data/rewards.jsonl")
        if path.is_file():
            rows = _read_jsonl(path)
        elif prompts_path.is_file() and rewards_path.is_file():
            prompts = _read_jsonl(prompts_path)
            rewards = _read_jsonl(rewards_path)
            if len(prompts) != len(rewards):
                raise ValueError("data/prompts.jsonl and data/rewards.jsonl must have equal rows")
            rows = [
                {
                    "prompt": prompt.get("prompt") if isinstance(prompt, dict) else prompt,
                    "expected": (
                        reward.get("expected", reward.get("reward", reward.get("prompt")))
                        if isinstance(reward, dict)
                        else reward
                    ),
                }
                for prompt, reward in zip(prompts, rewards)
            ]
        else:
            system_log(
                "GRPO skipped: provide data/grpo.jsonl or both data/prompts.jsonl and data/rewards.jsonl"
            )
            return []
    examples = []
    for index, row in enumerate(rows, 1):
        prompt = row.get("prompt")
        expected = row.get("expected")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"GRPO example {index} requires a non-empty string 'prompt'")
        if not isinstance(expected, str):
            raise ValueError(f"GRPO example {index} requires a string 'expected'")
        examples.append((prompt, expected))
    return examples


def _latest_adapter(out_dir: Path):
    best = out_dir / "best" / "adapter.safetensors"
    if best.is_file():
        return best
    checkpoints = []
    if out_dir.is_dir():
        for path in out_dir.iterdir():
            if path.is_dir() and path.name.startswith("checkpoint-"):
                try:
                    step = int(path.name.split("-", 1)[1])
                except ValueError:
                    continue
                adapter = path / "adapter.safetensors"
                if adapter.is_file():
                    checkpoints.append((step, adapter))
    return max(checkpoints, default=(0, None), key=lambda item: item[0])[1]


def _source_fingerprint(root: Path) -> str:
    """Hash the supervised adapters that a GRPO run is derived from."""
    digest = hashlib.sha256()
    paths = [root / "best" / "adapter.safetensors"]
    checkpoints = []
    for path in root.glob("checkpoint-*"):
        suffix = path.name.split("-", 1)[1]
        if suffix.isdigit() and (path / "adapter.safetensors").is_file():
            checkpoints.append((int(suffix), path / "adapter.safetensors"))
    if checkpoints:
        paths.append(max(checkpoints)[1])
    for path in paths:
        if path.is_file():
            digest.update(path.read_bytes())
    return digest.hexdigest()


def _archive_stale_grpo(root: Path, fingerprint: str) -> None:
    """Move GRPO results aside when the supervised adapter has changed."""
    grpo_root = root / "grpo"
    if not grpo_root.is_dir():
        return
    states = list(grpo_root.glob("checkpoints/checkpoint-*/trainer_state.json"))
    if states:
        latest = max(states, key=lambda p: int(p.parent.name.split("-", 1)[1]))
        state = json.loads(latest.read_text(encoding="utf-8"))
        if state.get("source_fingerprint") == fingerprint:
            return
    archived = root / f"grpo.stale-{time.time_ns()}"
    os.replace(grpo_root, archived)
    system_log(f"supervised adapter changed; old GRPO results moved to {archived}", "WARNING")


def _save_best_grpo(model, best_dir: Path, state: dict) -> None:
    best_dir.mkdir(parents=True, exist_ok=True)
    best_tmp = best_dir / f".adapter-{os.getpid()}.tmp"
    model.save_lora_safetensors(str(best_tmp))
    os.replace(best_tmp, best_dir / "adapter.safetensors")
    (best_dir / "trainer_state.json").write_text(
        json.dumps(state, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _save_grpo_checkpoint(model, checkpoint_root, step, state):
    checkpoint = checkpoint_root / f"checkpoint-{step}"
    staging = checkpoint_root / f".checkpoint-{step}.tmp-{os.getpid()}-{time.time_ns()}"
    backup = checkpoint_root / f".checkpoint-{step}.backup-{os.getpid()}"
    staging.mkdir(parents=True, exist_ok=False)
    try:
        model.save_lora_safetensors(str(staging / "adapter.safetensors"))
        model.save_optimizer_state(str(staging / "optimizer.safetensors"))
        state["scaler"] = json.loads(model.scaler_state_json())
        (staging / "trainer_state.json").write_text(
            json.dumps(state, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        if backup.exists():
            shutil.rmtree(backup)
        if checkpoint.exists():
            os.replace(checkpoint, backup)
        try:
            os.replace(staging, checkpoint)
        except OSError:
            if backup.exists():
                os.replace(backup, checkpoint)
            raise
        if backup.exists():
            shutil.rmtree(backup)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def run_grpo(
    model_dir: str,
    out_dir: str,
    data_path: str = None,
    lora_r: int = 8,
    lora_alpha: float = 16.0,
    group_size: int = 4,
    max_prompts: int = 8,
    grpo_steps: int = 10,
    max_new_tokens: int = 64,
    learning_rate: float = 1e-5,
    kl_beta: float = 0.02,
):
    """Run one sampled, reward-normalized GRPO update when prompt/reward data exists."""
    root = Path(out_dir)
    fingerprint = _source_fingerprint(root)
    _archive_stale_grpo(root, fingerprint)
    examples = _grpo_examples(data_path)
    if not examples:
        system_log("GRPO skipped: no prompt/reward examples were found", "WARNING")
        return None
    if group_size < 2:
        raise ValueError("GRPO group_size must be at least 2")
    if grpo_steps < 1:
        raise ValueError("grpo_steps must be at least 1")

    from transformers import AutoTokenizer
    from .cluster import detect_gpus
    from .models import AutoModel
    from .rl import compute_advantages, score_response

    grpo_root = root / "grpo"
    checkpoint_root = grpo_root / "checkpoints"
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    gpu_count = len(detect_gpus())
    device = "cuda" if gpu_count else "cpu"
    dtype = "f16" if gpu_count else "f32"
    model = AutoModel.from_pretrained(str(model_dir), dtype=dtype, device=device)
    targets = ["q_proj", "k_proj", "v_proj", "o_proj"]
    model.inject_lora(targets, r=lora_r, alpha=lora_alpha)

    checkpoints = []
    for path in checkpoint_root.iterdir():
        if path.is_dir() and path.name.startswith("checkpoint-"):
            try:
                step = int(path.name.split("-", 1)[1])
            except ValueError:
                continue
            if (path / "adapter.safetensors").is_file():
                checkpoints.append((step, path))
    if checkpoints:
        step, checkpoint = max(checkpoints, key=lambda item: item[0])
        model.load_lora_safetensors(str(checkpoint / "adapter.safetensors"))
    else:
        adapter = _latest_adapter(root)
        if adapter is None:
            raise FileNotFoundError(f"no trained LoRA adapter found under {root}")
        model.load_lora_safetensors(str(adapter))
        step = 0
        checkpoint = None

    model.init_adamw(lr=learning_rate)
    best_reward = float("-inf")
    if checkpoint is not None:
        state_path = checkpoint / "trainer_state.json"
        optimizer_path = checkpoint / "optimizer.safetensors"
        scaler_path = checkpoint / "scaler.json"
        if state_path.is_file() and optimizer_path.is_file():
            state = json.loads(state_path.read_text(encoding="utf-8"))
            if state.get("step") != step:
                raise ValueError(f"invalid GRPO trainer state in {checkpoint}")
            model.load_optimizer_state(str(optimizer_path))
            if "scaler" in state:
                model.load_scaler_state_json(json.dumps(state["scaler"]))
            elif scaler_path.is_file():
                model.load_scaler_state(str(scaler_path))
            best_reward = state.get("best_reward", best_reward)
        else:
            step = 0
            system_log(
                f"GRPO checkpoint {checkpoint} lacks optimizer state; resuming weights with a fresh optimizer",
                "WARNING",
            )

    if step >= grpo_steps:
        system_log(f"GRPO already completed {step} update(s)")
        return checkpoint

    prompts = []
    completions = []
    advantages = []
    rewards = []
    eos_id = tokenizer.eos_token_id
    # Rotate through the whole dataset instead of reusing the first rows.
    batch = [
        examples[(step * max_prompts + i) % len(examples)]
        for i in range(min(max_prompts, len(examples)))
    ]
    for example_index, (prompt, expected) in enumerate(batch):
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=True)
        if not prompt_ids:
            raise ValueError(f"tokenizer produced an empty prompt for example {example_index + 1}")
        group_completions = []
        group_rewards = []
        for sample_index in range(group_size):
            generated = model.generate_ids_sampled(
                prompt_ids,
                max_new_tokens=max_new_tokens,
                eos_token_id=eos_id,
                temperature=0.8,
                top_p=0.9,
                seed=(step + 1) * 1_000_003 + example_index * group_size + sample_index + 1,
            )
            completion = generated[len(prompt_ids) :]
            if not completion:
                continue
            text = tokenizer.decode(completion, skip_special_tokens=True)
            score = score_response(text, expected)["total_reward"]
            group_completions.append(completion)
            group_rewards.append(score)
        if not group_completions:
            continue
        group_advantages = compute_advantages(group_rewards)
        for completion, advantage, reward in zip(
            group_completions, group_advantages, group_rewards
        ):
            prompts.append(prompt_ids)
            completions.append(completion)
            advantages.append(advantage)
            rewards.append(reward)

    if not completions:
        raise RuntimeError("GRPO generated no non-empty completions")
    average_reward = sum(rewards) / len(rewards)
    # Save the best adapter before updating: these are the weights that earned the reward.
    if average_reward > best_reward:
        _save_best_grpo(
            model,
            grpo_root / "best",
            {"step": step, "average_reward": average_reward, "source_fingerprint": fingerprint},
        )
    loss = model.grpo_step(prompts, completions, advantages, learning_rate, kl_beta)
    step += 1
    state = {
        "step": step,
        "total_steps": grpo_steps,
        "learning_rate": learning_rate,
        "kl_beta": kl_beta,
        "group_size": group_size,
        "max_prompts": max_prompts,
        "loss": loss,
        "average_reward": average_reward,
        "best_reward": max(best_reward, average_reward),
        "source_fingerprint": fingerprint,
    }
    saved_checkpoint = _save_grpo_checkpoint(model, checkpoint_root, step, state)
    system_log(
        f"GRPO step {step}: examples={len(completions)}, reward={average_reward:.4f}, loss={loss:.4f}"
    )
    if step < grpo_steps:
        del model
        return run_grpo(
            model_dir=model_dir,
            out_dir=out_dir,
            data_path=data_path,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            group_size=group_size,
            max_prompts=max_prompts,
            grpo_steps=grpo_steps,
            max_new_tokens=max_new_tokens,
            learning_rate=learning_rate,
            kl_beta=kl_beta,
        )
    return saved_checkpoint

"""Minimal training loop writing `telemetry.jsonl` compatible with `dashboard/`."""

import json
import math
import shutil
import time
from pathlib import Path
from .optim import CosineScheduler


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
    seq_len: int = 512,
    lr: float = 1e-4,
    min_lr: float = 1e-5,
    warmup_ratio: float = 0.03,
    weight_decay: float = 0.01,
    lora_r: int = 8,
    lora_alpha: float = 16.0,
    lora_targets=None,
    save_every: int = 50,
    log_every: int = 1,
    target_tokens_per_step: int = 4096,
) -> str:
    """Run the 100% pure-Rust automated training loop (`mymodel._C.train_rust`)."""
    from . import _backend as _C

    return _C.train_rust(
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
        list(lora_targets) if lora_targets is not None else None,
        save_every,
        log_every,
        target_tokens_per_step,
    )

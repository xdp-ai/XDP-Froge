import json, random, shutil, time
from pathlib import Path
from backends.base import ModelBackend
import data_prep
import model_io
import model_profile

TORCH_DTYPE = {"fp16": "float16", "bf16": "bfloat16", "fp32": "float32"}


def _log(path, rec):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


class HFPeftBackend(ModelBackend):
    def _device(self):
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"

    def prepare(self, model_dir):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tdt = getattr(torch, TORCH_DTYPE[self.profile["dtype"]])
        impl = "sdpa" if self.profile["attn_impl"] == "xformers" else self.profile["attn_impl"]
        tok = AutoTokenizer.from_pretrained(model_dir)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        try:
            model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=tdt, attn_implementation=impl)
        except (ValueError, ImportError):
            model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=tdt, attn_implementation="eager")
        model.config.use_cache = False
        if self.profile.get("gradient_checkpointing", True):
            model.gradient_checkpointing_enable()
            model.enable_input_require_grads()
        return tok, model.to(self._device())

    def _optimizer(self, params):
        import torch
        lr = self.profile.get("lr", 1e-4)
        if self._device() == "cuda" and self.profile.get("optimizer") == "paged_adamw_8bit":
            try:
                import bitsandbytes as bnb
                return bnb.optim.PagedAdamW8bit(params, lr=lr)
            except Exception:
                pass
        return torch.optim.AdamW(params, lr=lr)

    def _encode(self, tok, kind, val):
        seq = self.profile["max_seq_len"]
        if kind == "text":
            ids = tok(val, add_special_tokens=False).input_ids[:seq]
            return ids, list(ids)
        full_text = tok.apply_chat_template(val, tokenize=False)
        ids = tok(full_text, add_special_tokens=False).input_ids[:seq]
        last_asst = max(i for i, m in enumerate(val) if m["role"] == "assistant")
        prefix_text = tok.apply_chat_template(val[:last_asst], add_generation_prompt=True, tokenize=False)
        cut = len(tok(prefix_text, add_special_tokens=False).input_ids)
        labels = [-100] * min(cut, len(ids)) + ids[cut:]
        return ids, labels[:len(ids)]

    def _examples(self, tok, data_path):
        out, pad = [], tok.pad_token_id
        p = Path(data_path)
        if p.suffix == ".bin":
            import array
            ids = array.array("I")
            ids.frombytes(p.read_bytes())
            seq = self.profile["max_seq_len"]
            for i in range(len(ids) // seq):
                w = list(ids[i * seq:(i + 1) * seq])
                out.append((w, w))
        else:
            for row in data_prep.read_rows(p):
                kind, val = data_prep.normalize_record(row)
                out.append(self._encode(tok, kind, val))
        if not out:
            raise ValueError(f"no training examples in {data_path}")
        return out, pad

    def train(self, model_dir, data_path, out_dir, steps, val_path=None, extra_summary=None):
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import get_cosine_schedule_with_warmup
        t0 = time.time()
        tok, base = self.prepare(model_dir)
        layers_before = base.config.num_hidden_layers
        targets = model_profile.resolve_lora_targets(self.profile, model_io.all_tensors(model_dir))
        model = get_peft_model(base, LoraConfig(
            r=self.profile["lora_r"], lora_alpha=self.profile["lora_alpha"], target_modules=targets,
            task_type="CAUSAL_LM", use_rslora=bool(self.profile.get("use_rslora", False))))
        examples, pad = self._examples(tok, data_path)
        seq = self.profile["max_seq_len"]
        dev = self._device()
        use_scaler = self.profile["dtype"] == "fp16" and dev == "cuda"
        accum = max(1, int(self.profile.get("grad_accum", 1)))
        params = [p for p in model.parameters() if p.requires_grad]
        opt = self._optimizer(params)
        warm = max(1, int(round(steps * float(self.profile.get("warmup_ratio", 0.03)))))
        sched = get_cosine_schedule_with_warmup(opt, warm, steps)
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        tele = out / "telemetry.jsonl"
        rng = random.Random(0)
        model.train()
        losses, nonfinite = [], 0
        for s in range(steps):
            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _ in range(accum):
                ids, labels = rng.choice(examples)
                x = torch.tensor([ids + [pad] * (seq - len(ids))], device=dev)
                y = torch.tensor([labels + [-100] * (seq - len(labels))], device=dev)
                with torch.autocast(device_type=dev, dtype=torch.float16, enabled=use_scaler):
                    loss = model(input_ids=x, labels=y).loss / accum
                if not torch.isfinite(loss):
                    nonfinite += 1
                    continue
                scaler.scale(loss).backward()
                step_loss += float(loss.item())
            scaler.unscale_(opt)
            gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(step_loss)
            _log(tele, {"type": "hf_step", "step": s + 1, "loss": step_loss, "lr": opt.param_groups[0]["lr"],
                        "grad_norm": gn, "nonfinite": nonfinite > 0, "dtype": self.profile["dtype"],
                        "model_type": base.config.model_type, "num_layers": layers_before})
        model.save_pretrained(out)
        tok.save_pretrained(out)
        summary = {"steps": steps, "grad_accum": accum, "seq_len": seq, "dtype": self.profile["dtype"],
                   "optimizer": type(opt).__name__, "scaler": use_scaler, "targets": targets,
                   "model_type": base.config.model_type, "layers_before": layers_before,
                   "final_loss": losses[-1] if losses else None,
                   "mean_loss": sum(losses) / max(1, len(losses)), "nonfinite_microbatches": nonfinite,
                   "seconds": round(time.time() - t0, 1), **(extra_summary or {})}
        (out / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return str(out)

    def merge(self, base_dir, adapter_dir, out_dir):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tdt = getattr(torch, TORCH_DTYPE[self.profile["dtype"]])
        base = AutoModelForCausalLM.from_pretrained(base_dir, dtype=tdt)
        layers = base.config.num_hidden_layers
        merged = PeftModel.from_pretrained(base, adapter_dir).merge_and_unload()
        if not all(torch.isfinite(p).all() for p in merged.parameters()):
            raise ValueError("merged model contains non-finite weights")
        if merged.config.num_hidden_layers != layers:
            raise ValueError("layer count changed during merge")
        merged.save_pretrained(out_dir, safe_serialization=True)
        AutoTokenizer.from_pretrained(base_dir).save_pretrained(out_dir)
        return out_dir

    def export(self, merged_dir, out_dir):
        shutil.copytree(merged_dir, out_dir, dirs_exist_ok=True)
        return out_dir

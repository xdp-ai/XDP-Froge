import json
from pathlib import Path

DEFAULTS = {"backend": "hf_peft", "lora_targets": "auto", "lora_r": 16, "lora_alpha": 32, "max_seq_len": 256,
            "chat_template": "auto", "gradient_checkpointing": True, "optimizer": "paged_adamw_8bit",
            "lr": 1e-4, "warmup_ratio": 0.03, "scheduler": "cosine", "grad_accum": 1, "use_rslora": False}


def build_profile(repo_id, dtype, attn_impl, publish_repo="", **overrides):
    name = repo_id.split("/")[-1].lower().replace("_", "-")
    p = {"model_name": name, "base_repo": repo_id, "publish_repo": publish_repo, "dtype": dtype,
         "attn_impl": attn_impl, **DEFAULTS, **{k: v for k, v in overrides.items() if v is not None}}
    return p


def write_profile(profile, path="configs/models/active.json"):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(profile, indent=2), encoding="utf-8")
    return path

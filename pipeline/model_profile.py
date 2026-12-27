import json
from pathlib import Path
import model_io

DTYPES = {"fp16", "bf16", "fp32"}
ATTN = {"sdpa", "xformers", "eager"}
BACKENDS = {"hf_peft"}
REQUIRED = ["model_name", "base_repo", "dtype", "attn_impl", "lora_targets",
            "lora_r", "lora_alpha", "max_seq_len", "chat_template", "backend"]
LINEAR_NAMES = {"q_proj", "k_proj", "v_proj", "o_proj", "qkv_proj", "out_proj", "gate_proj", "up_proj",
                "down_proj", "gate_up_proj", "fc1", "fc2", "c_fc", "c_proj", "dense"}


def load_profile(path):
    p = json.loads(Path(path).read_text(encoding="utf-8"))
    missing = [k for k in REQUIRED if k not in p]
    if missing:
        raise ValueError(f"{path}: missing fields {missing}")
    if p["dtype"] not in DTYPES:
        raise ValueError(f"{path}: dtype must be one of {sorted(DTYPES)}")
    if p["attn_impl"] not in ATTN:
        raise ValueError(f"{path}: attn_impl must be one of {sorted(ATTN)}")
    if p["backend"] not in BACKENDS:
        raise ValueError(f"{path}: backend must be one of {sorted(BACKENDS)}")
    if p["chat_template"] != "auto":
        raise ValueError(f"{path}: chat_template must be 'auto'")
    if not (isinstance(p["max_seq_len"], int) and p["max_seq_len"] > 0):
        raise ValueError(f"{path}: max_seq_len must be a positive integer")
    if p["lora_targets"] != "auto" and not (isinstance(p["lora_targets"], list) and p["lora_targets"]):
        raise ValueError(f"{path}: lora_targets must be 'auto' or a non-empty list")
    return p


def describe(model_dir):
    cfg = model_io.read_config(model_dir)
    tensors = model_io.all_tensors(model_dir)
    idx = sorted({int(m.group(1)) for k in tensors if (m := model_io.LAYER_RX.search(k))})
    if cfg.get("num_hidden_layers") != len(idx):
        raise ValueError(f"config says {cfg.get('num_hidden_layers')} layers, weights have {len(idx)}")
    return {"model_type": cfg.get("model_type"), "layers": len(idx), "hidden": cfg.get("hidden_size")}


def resolve_lora_targets(profile, tensors):
    if profile["lora_targets"] != "auto":
        return list(profile["lora_targets"])
    found = set()
    for k in tensors:
        if not k.endswith(".weight") or not model_io.LAYER_RX.search(k):
            continue
        last = k[: -len(".weight")].rsplit(".", 1)[-1]
        if last in LINEAR_NAMES:
            found.add(last)
    if not found:
        raise ValueError("lora_targets auto: no linear layers found inside transformer blocks")
    return sorted(found)

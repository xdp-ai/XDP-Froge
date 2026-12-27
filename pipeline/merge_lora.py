import argparse, json, math, re, shutil
from pathlib import Path
import model_io

ADAPTER_RX = re.compile(r"^(?:base_model\.model\.)?(.+)\.lora_([AB])\.weight$")
DENSE = {"F16", "BF16", "F32"}


class MergeError(ValueError):
    pass


def lora_scale(alpha, r, use_rslora=False):
    return alpha / math.sqrt(r) if use_rslora else alpha / r


def read_adapter_config(adapter_file):
    cfg = Path(adapter_file).parent / "adapter_config.json"
    return json.loads(cfg.read_text(encoding="utf-8")) if cfg.exists() else {}


def plan_merge(base_meta, adapter_meta, alpha, r, use_rslora=False, config_layers=None):
    pairs = {}
    for k in adapter_meta:
        m = ADAPTER_RX.match(k)
        if m:
            pairs.setdefault(m.group(1) + ".weight", {})[m.group(2)] = k
    if not pairs:
        raise MergeError("adapter has no lora_A/lora_B tensors")
    missing, bad = [], []
    for k in adapter_meta:
        if ADAPTER_RX.match(k) and adapter_meta[k]["dtype"] not in DENSE:
            raise MergeError(f"adapter tensor {k} has dtype {adapter_meta[k]['dtype']}: expected a dense float dtype")
    for b, p in pairs.items():
        if b not in base_meta or set(p) != {"A", "B"}:
            missing.append(b)
            continue
        W, A, B = base_meta[b], adapter_meta[p["A"]], adapter_meta[p["B"]]
        if W["dtype"] not in DENSE:
            raise MergeError(f"{b} is {W['dtype']}: quantized bases must use PEFT merge_and_unload")
        if len(W["shape"]) != 2:
            bad.append(f"{b}: base shape {W['shape']} is not 2-D")
            continue
        out_f, in_f = W["shape"]
        if A["shape"] != [r, in_f] or B["shape"] != [out_f, r]:
            bad.append(f"{b}: A{A['shape']} B{B['shape']} do not match W{W['shape']} with r={r}")
    if missing or bad:
        raise MergeError(f"missing={missing[:5]} shape_errors={bad[:5]}")
    if config_layers is not None:
        layers = {int(m.group(1)) for k in pairs if (m := model_io.LAYER_RX.search("." + k))}
        if layers and len(layers) != config_layers:
            raise MergeError(f"adapter covers {len(layers)} layers, config declares {config_layers}")
    return {"targets": len(pairs), "scale": lora_scale(alpha, r, use_rslora), "pairs": pairs}


def merge_dir(base_dir, adapter_file, out_dir, alpha, r, use_rslora=None):
    import torch
    from safetensors.torch import load_file, save_file
    if not Path(adapter_file).exists():
        raise MergeError(f"adapter not found: {adapter_file}")
    base_dir, out_dir = Path(base_dir), Path(out_dir)
    if use_rslora is None:
        use_rslora = bool(read_adapter_config(adapter_file).get("use_rslora", False))
    base_meta = model_io.all_tensors(base_dir)
    adapter_meta = model_io.read_header(adapter_file)[0]
    layers = model_io.read_config(base_dir).get("num_hidden_layers")
    plan = plan_merge(base_meta, adapter_meta, alpha, r, use_rslora, layers)
    adapter = load_file(adapter_file)
    out_dir.mkdir(parents=True, exist_ok=True)
    touched = 0
    for shard in model_io.weight_files(base_dir):
        tensors = load_file(shard)
        with torch.no_grad():
            for b, p in plan["pairs"].items():
                if b not in tensors:
                    continue
                W = tensors[b]
                new = W.float() + plan["scale"] * (adapter[p["B"]].float() @ adapter[p["A"]].float())
                if not torch.isfinite(new).all():
                    raise MergeError(f"non-finite values after merging {b}")
                tensors[b] = new.to(W.dtype)
                touched += 1
        save_file(tensors, out_dir / shard.name, metadata={"format": "pt"})
    if touched != plan["targets"]:
        raise MergeError(f"merged {touched} of {plan['targets']} targets")
    for p in base_dir.iterdir():
        if p.is_file() and p.suffix != ".safetensors":
            shutil.copy(p, out_dir / p.name)
    return {"merged": touched, "scale": plan["scale"], "rslora": use_rslora, "out": str(out_dir)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lora-alpha", type=float, required=True)
    ap.add_argument("--lora-r", type=int, required=True)
    a = ap.parse_args(argv)
    print(json.dumps(merge_dir(a.base_dir, a.adapter, a.out, a.lora_alpha, a.lora_r), indent=2))


if __name__ == "__main__":
    main()

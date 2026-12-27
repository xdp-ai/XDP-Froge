import json, re, struct
from pathlib import Path

LAYER_RX = re.compile(r"\.layers\.(\d+)\.")


def read_config(model_dir):
    return json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))


def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    hdr.pop("__metadata__", None)
    return hdr, 8 + n


def weight_files(model_dir):
    d = Path(model_dir)
    if (d / "model.safetensors").exists():
        return [d / "model.safetensors"]
    idx = d / "model.safetensors.index.json"
    if idx.exists():
        return [d / f for f in sorted(set(json.loads(idx.read_text(encoding="utf-8"))["weight_map"].values()))]
    raise FileNotFoundError(f"no safetensors weights in {d}")


def all_tensors(model_dir):
    out = {}
    for f in weight_files(model_dir):
        hdr, base = read_header(f)
        for k, meta in hdr.items():
            out[k] = {**meta, "file": str(f), "base": base}
    return out

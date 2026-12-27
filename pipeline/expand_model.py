import json, re, shutil, struct
from pathlib import Path
import argparse
import model_io

OUT_PROJ = {"o_proj", "out_proj", "down_proj", "c_proj", "dense", "fc2"}
QUANT_MARK = ("qweight", "qzeros", "g_idx", "zero_points", "weight_scale")
MOE_MARK = (".experts.", "block_sparse_moe")
MLA_MARK = ("q_a_proj", "kv_a_proj_with_mqa")


class UnsupportedLayout(ValueError):
    pass


def _is_out_proj(key):
    parts = key.split(".")
    return len(parts) >= 2 and parts[-2] in OUT_PROJ


def check_supported(tensors, cfg):
    if cfg.get("quantization_config"):
        raise UnsupportedLayout("config has quantization_config: expand a dense checkpoint only")
    for k, m in tensors.items():
        if m["dtype"] in ("U8", "I8", "I4") or any(q in k for q in QUANT_MARK):
            raise UnsupportedLayout(f"quantized tensor {k}: layer duplication would corrupt it")
        if any(x in k for x in MOE_MARK) or re.search(r"\.mlp\.gate\.weight$", k):
            raise UnsupportedLayout(f"mixture-of-experts layout ({k}): layer duplication is invalid")
        if any(x in k for x in MLA_MARK):
            raise UnsupportedLayout(f"multi-head latent attention ({k}) is not supported")


def _read(file, base, meta):
    s, e = meta["data_offsets"]
    with open(file, "rb") as f:
        f.seek(base + s)
        return f.read(e - s)


def expand(model_dir, out_dir, add=1, dry_run=False):
    d, out = Path(model_dir), Path(out_dir)
    cfg = model_io.read_config(d)
    files = model_io.weight_files(d)
    sharded = (d / "model.safetensors.index.json").exists()
    tensors = model_io.all_tensors(d)
    check_supported(tensors, cfg)
    idx = sorted({int(m.group(1)) for k in tensors if (m := model_io.LAYER_RX.search(k))})
    last_idx = idx[-1]
    last = [k for k in tensors if f".layers.{last_idx}." in k]
    plan = {"model_type": cfg.get("model_type"), "sharded": sharded, "layers_before": len(idx),
            "layers_after": len(idx) + add, "new_tensors": len(last) * add,
            "zeroed_per_new_layer": sum(_is_out_proj(k) for k in last),
            "tied_embeddings": bool(cfg.get("tie_word_embeddings")),
            "lm_head_present": "lm_head.weight" in tensors}
    if dry_run:
        return plan

    new_entries = []
    for i in range(last_idx + 1, last_idx + 1 + add):
        for k in last:
            m = tensors[k]
            nk = k.replace(f".layers.{last_idx}.", f".layers.{i}.", 1)
            size = m["data_offsets"][1] - m["data_offsets"][0]
            data = bytes(size) if _is_out_proj(k) else _read(m["file"], m["base"], m)
            new_entries.append((nk, m["dtype"], m["shape"], data))

    out.mkdir(parents=True, exist_ok=True)
    if not sharded:
        entries = [(k, m["dtype"], m["shape"], _read(m["file"], m["base"], m)) for k, m in tensors.items()]
        entries += new_entries
        hdr, off, chunks = {}, 0, []
        for k, dt, shape, data in entries:
            hdr[k] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + len(data)]}
            chunks.append(data)
            off += len(data)
        h = json.dumps(hdr).encode("utf-8")
        h += b" " * ((8 - len(h) % 8) % 8)
        with open(out / "model.safetensors", "wb") as f:
            f.write(struct.pack("<Q", len(h)) + h)
            for c in chunks:
                f.write(c)
    else:
        for f in files:
            shutil.copy(f, out / f.name)
        new_name = "model-expanded.safetensors"
        hdr, off, chunks = {}, 0, []
        for k, dt, shape, data in new_entries:
            hdr[k] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + len(data)]}
            chunks.append(data)
            off += len(data)
        h = json.dumps(hdr).encode("utf-8")
        h += b" " * ((8 - len(h) % 8) % 8)
        with open(out / new_name, "wb") as f:
            f.write(struct.pack("<Q", len(h)) + h)
            for c in chunks:
                f.write(c)
        index = json.loads((d / "model.safetensors.index.json").read_text(encoding="utf-8"))
        for k in hdr:
            index["weight_map"][k] = new_name
        index.setdefault("metadata", {})["total_size"] = index.get("metadata", {}).get("total_size", 0) + off
        (out / "model.safetensors.index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")

    cfg["num_hidden_layers"] = len(idx) + add
    if isinstance(cfg.get("layer_types"), list):
        cfg["layer_types"] = cfg["layer_types"] + [cfg["layer_types"][-1]] * add
    (out / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    for p in d.iterdir():
        if p.is_file() and p.suffix != ".safetensors" and p.name not in ("config.json", "model.safetensors.index.json"):
            shutil.copy(p, out / p.name)
    return {**plan, "out": str(out)}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Add zero-init layers (identity-preserving), any family")
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--add-layers", type=int, default=1)
    a = ap.parse_args(argv)
    print(json.dumps(expand(a.base, a.out, a.add_layers), indent=2))


if __name__ == "__main__":
    main()

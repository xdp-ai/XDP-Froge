import datetime as dt, hashlib, json, os
from pathlib import Path
import model_io

REQUIRED = ["model_name", "model_type", "base_repo", "layers_before", "layers_after", "adapters_merged",
            "sha256", "parent_stage", "accepted", "created_at"]


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def build_lineage(profile, merged_dir, layers_before, adapters, parent_stage, accepted, stage):
    merged = Path(merged_dir)
    cfg = model_io.read_config(merged)
    shards = sorted(merged.glob("model*.safetensors"))
    digest = {p.name: sha256_file(p) for p in shards}
    return {
        "stage": stage, "model_name": profile["model_name"], "model_type": cfg.get("model_type"),
        "base_repo": profile["base_repo"], "path": str(merged), "layers_before": layers_before,
        "layers_after": cfg.get("num_hidden_layers"), "adapters_merged": adapters,
        "sha256": digest, "parent_stage": parent_stage, "accepted": bool(accepted),
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    }


def validate_lineage(lineage, profile):
    missing = [k for k in REQUIRED if k not in lineage]
    if missing:
        raise ValueError(f"lineage missing fields: {missing}")
    if lineage["model_name"] != profile["model_name"]:
        raise ValueError(f"stage drift: lineage model {lineage['model_name']} != profile {profile['model_name']}")
    if lineage["base_repo"] != profile["base_repo"]:
        raise ValueError(f"stage drift: lineage base {lineage['base_repo']} != profile {profile['base_repo']}")
    return True


def write_lineage(merged_dir, lineage):
    p = Path(merged_dir) / "lineage.json"
    p.write_text(json.dumps(lineage, ensure_ascii=False, indent=2), encoding="utf-8")
    return p


def update_latest(latest_path, lineage):
    if lineage.get("accepted") is not True:
        raise RuntimeError("refusing to update latest: acceptance gate did not pass")
    p = Path(latest_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"current": {"model": lineage["path"], "stage": lineage["stage"],
                                           "sha256": lineage["sha256"]}}, indent=2), encoding="utf-8")
    os.replace(tmp, p)

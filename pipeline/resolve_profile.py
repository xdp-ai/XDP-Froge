import argparse, shlex, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import model_profile

DTYPE_ENGINE = {"fp16": "f16", "bf16": "bf16", "fp32": "f32"}


def exports(path):
    prof = model_profile.load_profile(path)
    if not prof["base_repo"] or "REPLACE" in prof["base_repo"] or "/" not in prof["base_repo"]:
        raise SystemExit(f"{path}: base_repo must be a real org/repo id")
    targets = "auto" if prof["lora_targets"] == "auto" else ",".join(prof["lora_targets"])
    return {"MODEL_NAME": prof["model_name"], "BASE_REPO": prof["base_repo"],
            "PUBLISH_REPO": prof.get("publish_repo", ""), "HF_REPO": prof.get("publish_repo", ""),
            "DTYPE": DTYPE_ENGINE[prof["dtype"]], "ATTN_IMPL": prof["attn_impl"],
            "LORA_TARGETS": targets, "LORA_R": prof["lora_r"], "LORA_ALPHA": prof["lora_alpha"],
            "SEQ_LEN": prof["max_seq_len"], "LR": prof.get("lr", 1e-4),
            "GRAD_ACCUM": prof.get("grad_accum", 1), "RESUME_FROM": prof.get("resume_from", "")}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("profile")
    ap.add_argument("--dry-run", action="store_true", help="validate and print only; no weights are read")
    a = ap.parse_args(argv)
    for k, v in exports(a.profile).items():
        print(f"export {k}={shlex.quote(str(v))}")


if __name__ == "__main__":
    main()

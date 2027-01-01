"""High-level helper functions for XDP-Forge: GGUF export, HF Hub upload, and telemetry plotting."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional


def export_gguf(
    model_dir: str,
    out_path: str = "runs/model.gguf",
    quantization: str = "f16",
    convert_script: Optional[str] = None,
) -> Path:
    """Convert a merged Hugging Face model directory to GGUF format.

    Uses `convert_hf_to_gguf.py` from `llama.cpp` (pass `convert_script` or put it on PATH / `./llama.cpp`).
    """
    src = Path(model_dir)
    if not src.is_dir():
        raise FileNotFoundError(f"Merged model directory not found: {src}")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    candidates = []
    if convert_script:
        candidates.append(Path(convert_script))
    which_script = shutil.which("convert_hf_to_gguf.py")
    if which_script:
        candidates.append(Path(which_script))
    candidates.extend([
        Path("llama.cpp/convert_hf_to_gguf.py"),
        Path("/content/llama.cpp/convert_hf_to_gguf.py"),
    ])

    script = next((c for c in candidates if c.is_file()), None)
    if script is None:
        raise FileNotFoundError(
            "llama.cpp `convert_hf_to_gguf.py` not found. Clone llama.cpp first:\n"
            "  git clone https://github.com/ggerganov/llama.cpp\n"
            "Then pass convert_script='llama.cpp/convert_hf_to_gguf.py'."
        )

    cmd = [
        sys.executable,
        str(script),
        str(src),
        "--outfile",
        str(out),
        "--outtype",
        quantization,
    ]
    subprocess.run(cmd, check=True)
    return out


def push_to_hub(
    model_dir: str,
    repo_id: str,
    token: Optional[str] = None,
    private: bool = False,
    commit_message: str = "Upload model trained with XDP-Forge",
) -> str:
    """Upload a merged model or LoRA adapter directory to Hugging Face Hub."""
    src = Path(model_dir)
    if not src.is_dir():
        raise FileNotFoundError(f"Directory not found: {src}")

    hf_token = token or os.environ.get("HF_TOKEN")
    if not hf_token:
        raise RuntimeError(
            "HF_TOKEN is required to push to Hugging Face Hub. "
            "Pass token='hf_...' or set os.environ['HF_TOKEN']."
        )

    from huggingface_hub import HfApi

    api = HfApi(token=hf_token)
    api.create_repo(repo_id=repo_id, private=private, exist_ok=True)
    api.upload_folder(
        folder_path=str(src),
        repo_id=repo_id,
        commit_message=commit_message,
    )
    return f"https://huggingface.co/{repo_id}"


def plot_telemetry(
    telemetry_path: str,
    out_png: Optional[str] = None,
) -> Path:
    """Plot `loss`, `ema_loss`, `ppl`, and `tok/s` from a `telemetry.jsonl` file."""
    path = Path(telemetry_path)
    if not path.is_file():
        raise FileNotFoundError(f"Telemetry file not found: {path}")

    steps, losses, ema_losses, ppls, toks = [], [], [], [], []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            steps.append(r.get("step", len(steps) + 1))
            losses.append(r.get("loss"))
            ema_losses.append(r.get("ema_loss"))
            ppls.append(r.get("ppl"))
            toks.append(r.get("tok_s"))

    if not steps:
        raise ValueError(f"No telemetry records found in {path}")

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(steps, losses, alpha=0.4, label="loss")
    axes[0].plot(steps, ema_losses, linewidth=2, label="ema_loss")
    axes[0].set_title("Training Loss")
    axes[0].set_xlabel("Step")
    axes[0].legend()

    axes[1].plot(steps, ppls, color="tab:orange")
    axes[1].set_title("Perplexity (PPL)")
    axes[1].set_xlabel("Step")

    axes[2].plot(steps, toks, color="tab:green")
    axes[2].set_title("Throughput (tok/s)")
    axes[2].set_xlabel("Step")

    fig.tight_layout()
    out = Path(out_png) if out_png else path.with_name("telemetry.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def export_ollama_modelfile(
    gguf_path: str | Path,
    out_path: str | Path | None = None,
    system_prompt: str | None = None,
    temperature: float = 0.7,
) -> Path:
    """Write a ready-to-use Ollama `Modelfile` pointing to `gguf_path`."""
    gguf = Path(gguf_path).resolve()
    out = Path(out_path) if out_path else gguf.parent / "Modelfile"
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"FROM {gguf}",
        f"PARAMETER temperature {temperature}",
    ]
    if system_prompt:
        escaped = system_prompt.replace('"""', '\\"\\"\\"')
        lines.append(f'SYSTEM """{escaped}"""')
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out

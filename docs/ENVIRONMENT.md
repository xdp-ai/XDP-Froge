# Environment — XDP-Forge / MyModel

## Local machine (this workstation)

| Fact | Value |
|------|-------|
| OS | Windows 11 (win32) |
| Python | 3.12.10 |
| Rust toolchain | rustc 1.100.1 (20ddd0171 2026-11-25), cargo 1.100.1 |
| CUDA toolkit (`nvcc`) | **Not installed** — not found on PATH |
| NVIDIA driver (`nvidia-smi`) | **Not installed** — not found on PATH |
| GPU | None detected locally (CPU-only environment) |
| VRAM | N/A (no GPU) |
| bf16 support | N/A (no GPU) |
| torch | 2.16.0 (CPU wheel; `torch.cuda.is_available()` = False) |
| Virtual environment | `.venv/` (created 2026-12-29) |
| Pinned dependencies | `requirements.lock` (80 packages, `pip freeze`) |

## Install commands — local (Windows, CPU-only)

```powershell
# 1. Create isolated venv
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Upgrade pip
python -m pip install --upgrade pip

# 3. Install pinned dependencies
pip install -r requirements.lock

# 4. Build Rust backend (CPU wheel, no CUDA)
#    Auto-builds on first `import mymodel` or `python main.py`
python main.py doctor
```

## Install commands — Kaggle

Kaggle kernels provide NVIDIA T4 GPUs (16 GB VRAM, compute capability 7.5). No native bf16 on T4 (SM 7.5); use f16.

```bash
# In a Kaggle notebook cell
!pip install -r requirements.lock

# Rust backend auto-builds on first import (maturin, CUDA backend if available)
python main.py doctor --smoke

# Train (T4: fp16, gradient checkpointing recommended)
python main.py train --model <HF_REPO> --datasets <DATASET> --gradient-checkpointing
```

Environment variables detected automatically:
- `KAGGLE_KERNEL_RUN_TYPE` — set when running on Kaggle
- `/kaggle` working directory present

## Install commands — Google Colab

Colab provides NVIDIA T4 or L4 GPUs. T4 (SM 7.5) → f16; L4 (Ada Lovelace, SM 8.9) → bf16 + Flash Attention eligible.

```python
# In a Colab cell
!pip install -r requirements.lock

# Mount Google Drive for data/model persistence
from google.colab import drive
drive.mount('/content/drive')

%cd /content/drive/MyDrive/MyModel
python main.py doctor --smoke
python main.py train --model <HF_REPO> --datasets <DATASET>
```

Environment variables detected automatically:
- `COLAB_GPU` — set to "1" when a GPU is allocated
- `/content` working directory present

## Install commands — Lightning Studio

Lightning Studio provides GPU instances (varies by template, typically T4/A100).

```bash
# In a Lightning Studio terminal
pip install -r requirements.lock
python main.py doctor --smoke
python main.py train --model <HF_REPO> --datasets <DATASET>
```

Environment variables detected automatically:
- `LIGHTNING_STUDIO` — set when running on Lightning AI
- Check `/root` or `$HOME` for workspace

## Cloud GPU auto-detection (`xdp doctor --smoke`)

The `--smoke` flag runs a tensor matmul on the detected device:

- **Local (no GPU):** runs on CPU, exits 0 if CPU matmul succeeds.
- **Cloud (GPU detected via env var or `/kaggle`/`/content` path):** moves tensor to `cuda:0`, runs matmul, reports GFLOPs and VRAM usage.

Detection logic:
1. If `COLAB_GPU == "1"` → treat as GPU environment, attempt `cuda:0`
2. If `/kaggle` directory exists → treat as GPU environment, attempt `cuda:0`
3. If `LIGHTNING_STUDIO` set → treat as GPU environment, attempt `cuda:0`
4. Otherwise → CPU only

## Verified commands

```powershell
# Local CPU smoke test
.\.venv\Scripts\Activate.ps1
python main.py doctor --smoke
# Expected: exit 0, "smoke: CPU matmul OK"

# Full doctor (no smoke)
python main.py doctor
```

## Notes

- CUDA is **mandatory for training** per the README warning. CPU mode supports smoke tests and tiny runs only.
- The Rust backend builds via `maturin` on first import; Windows requires Visual Studio C++ Build Tools for the CUDA build.
- `bf16` is selected automatically on Ampere+ GPUs (SM ≥ 8.0); `f16` on older cards (T4, SM 7.5).
- Pinned versions are in `requirements.lock`. Do not drift from these without recording the change.
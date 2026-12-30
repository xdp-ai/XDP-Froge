"""Automatic build helper for the MyModel Rust/CUDA native extension."""

import importlib
import os
import shutil
import subprocess
import sys
from pathlib import Path
from . import reports


def _detect_compute_cap() -> str:
    env_cc = os.environ.get("CUDA_COMPUTE_CAP")
    if env_cc:
        return env_cc
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        if out:
            first = out.splitlines()[0].strip().replace(".", "")
            if first.isdigit():
                return first
    except Exception:
        pass
    return "75"


def _find_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _try_import():
    for name in ("._backend", "._C"):
        try:
            return importlib.import_module(name, package="mymodel")
        except ImportError:
            continue
    return None


def ensure_backend():
    """Return the compiled Rust extension, auto-building it if missing."""
    mod = _try_import()
    if mod is not None:
        return mod

    root = _find_project_root()
    py_backend = root / "rust" / "crates" / "py_backend"
    on_gdrive = str(root).startswith("/content/drive")
    target_dir = Path(os.environ.get("CARGO_TARGET_DIR", "/tmp/xdp_target" if on_gdrive else str(root / "target")))
    wheel_dir = Path("/tmp/xdp_wheels") if on_gdrive else target_dir / "wheels"
    has_cuda = shutil.which("nvcc") is not None

    mode = "CUDA, RUST" if has_cuda else "CPU, RUST"
    reports.info("autobuild", f"AUTO BUILD {mode} FILES ...")

    if not shutil.which("cargo"):
        reports.error(
            "autobuild",
            "`cargo` not found",
            hint="Install Rust first: https://rustup.rs",
        )
        raise RuntimeError(
            "[XDP-SYSTEM] - `cargo` not found. Install Rust first: https://rustup.rs"
        )

    wheel_dir.mkdir(parents=True, exist_ok=True)
    for old in wheel_dir.glob("*.whl"):
        old.unlink()

    env = os.environ.copy()
    env.setdefault("PYO3_USE_ABI3_FORWARD_COMPATIBILITY", "1")
    env.setdefault("CARGO_BUILD_JOBS", str(os.cpu_count() or 2))
    env.setdefault("CARGO_PROFILE_RELEASE_LTO", "false")
    if on_gdrive:
        env.setdefault("CARGO_TARGET_DIR", str(target_dir))

    cmd = [
        sys.executable,
        "-m",
        "maturin",
        "build",
        "--release",
        "--auditwheel",
        "skip",
        "--out",
        str(wheel_dir),
    ]
    if has_cuda:
        env["CUDA_COMPUTE_CAP"] = _detect_compute_cap()
        cmd += ["--features", "cuda"]
        print(f"Detected CUDA (SM {env['CUDA_COMPUTE_CAP']})", flush=True)

    build_log = root / "build.log"
    try:
        with build_log.open("a", encoding="utf-8") as log_file:
            subprocess.run(
                cmd,
                cwd=py_backend,
                env=env,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                check=True,
            )
    except subprocess.CalledProcessError as exc:
        reports.warn(
            "autobuild",
            f"Rust backend build failed (exit {exc.returncode}); falling back to pure-Python mode. "
            f"Torch-based tools (doctor --smoke, tokenizer tests, etc.) will still work. "
            f"Build output: {build_log}",
        )
        return None

    # Copy the direct shared library into python/mymodel/_backend.so (links to system CUDA libs).
    so_src = target_dir / "release" / "libmymodel_rs.so"
    so_dst = Path(__file__).resolve().parent / "_backend.so"
    if so_src.exists():
        shutil.copy2(so_src, so_dst)
    else:
        wheels = sorted(wheel_dir.glob("*.whl"))
        if wheels:
            with build_log.open("a", encoding="utf-8") as log_file:
                subprocess.run(
                    [sys.executable, "-m", "pip", "install", "-q", "--force-reinstall", str(wheels[-1])],
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    check=True,
                )

    mod = _try_import()
    if mod is None:
        reports.warn(
            "autobuild",
            "Build finished but native module could not be imported; falling back to pure-Python mode.",
        )
        return None

    reports.info("autobuild", f"AUTO BUILD COMPLETE ({mode})")
    return mod

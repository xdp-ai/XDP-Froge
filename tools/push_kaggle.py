#!/usr/bin/env python3
"""من جذر المشروع:  python push_kaggle.py pydll1/اسم-الـnotebook"""
import json, os, re, shutil, sys, tempfile, time
from pathlib import Path

import os
DATASET = os.environ.get("KAGGLE_DATASET", "")
FILES = ["Cargo.toml", "Cargo.lock", "kaggle_build.sh", "main.ipynb", "requirements.txt",
         ".gitignore"]
DIRS = ["crates", "python", "schemas", "docs", "configs"]
SECRET = re.compile(r"hf_[A-Za-z0-9]{30,}|KGAT_[0-9a-f]{20,}")

if len(sys.argv) != 2 or "/" not in sys.argv[1]:
    raise SystemExit(__doc__)
kernel = sys.argv[1]

from kaggle.api.kaggle_api_extended import KaggleApi

def check_secrets(folder):
    bad = [str(p.relative_to(folder)) for p in folder.rglob("*")
           if p.is_file() and SECRET.search(p.read_text(encoding="utf-8", errors="ignore"))]
    if bad:
        raise SystemExit("توقف: يوجد توكن مكتوب داخل: " + ", ".join(bad))

api = KaggleApi()
api.authenticate()

with tempfile.TemporaryDirectory() as tmp:
    stage, nb = Path(tmp) / "dataset", Path(tmp) / "kernel"
    stage.mkdir()
    nb.mkdir()
    for f in FILES:
        if Path(f).is_file():
            shutil.copy2(f, stage / f)
    for d in DIRS:
        if Path(d).is_dir():
            shutil.copytree(d, stage / d, ignore=shutil.ignore_patterns(
                "__pycache__", "*.pyc", "*.bak", "target"))
    check_secrets(stage)

    # إعدادات الـ notebook الحالية من Kaggle (حتى لا تضيع)
    # GetKernel can return 403 even when logged in (wrong slug, or no read permission on it).
    # Pushing does not need it, so fall back to local metadata for the same kernel id.
    try:
        api.kernels_pull(kernel, path=str(nb), metadata=True, quiet=True)
        meta = json.loads((nb / "kernel-metadata.json").read_text(encoding="utf-8"))
    except Exception as e:
        print(f"[WARN] kernels_pull failed ({e}); using local metadata for {kernel}")
        meta = {
            "id": kernel,
            "title": kernel.split("/", 1)[1].replace("-", " ").title()[:50],
            "code_file": "main.ipynb",
            "language": "python",
            "kernel_type": "notebook",
            "is_private": True,
            "enable_gpu": True,
            "enable_tpu": False,
            "enable_internet": True,
            "dataset_sources": [],
            "competition_sources": [],
            "kernel_sources": [],
            "model_sources": [],
        }
    shutil.copy2("main.ipynb", nb / meta["code_file"])
    if DATASET not in meta.setdefault("dataset_sources", []):
        meta["dataset_sources"].append(DATASET)
    (nb / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    check_secrets(nb)

    (stage / "dataset-metadata.json").write_text(json.dumps(
        {"title": "MyModel Train-the-Best", "id": DATASET, "licenses": [{"name": "CC0-1.0"}]}),
        encoding="utf-8")
    res = api.dataset_create_version(
        folder=str(stage), version_notes="update", dir_mode="zip",
        delete_old_versions=False, quiet=False)
    if getattr(res, "error", None):
        raise SystemExit(f"فشل رفع الـ dataset: {res.error}")
    print("تم رفع الـ dataset، أنتظر المعالجة...")

    for _ in range(30):
        time.sleep(20)
        status = str(api.dataset_status(DATASET)).lower()
        print("status:", status)
        if "ready" in status:
            break
    else:
        raise SystemExit("الـ dataset لم تجهز بعد، لم أرفع الـ notebook")

    res = api.kernels_push(str(nb))
    if getattr(res, "error", None):
        raise SystemExit(f"فشل رفع الـ notebook: {res.error}")
    print("تم رفع الـ notebook:", getattr(res, "url", kernel))
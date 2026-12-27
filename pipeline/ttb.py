#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ttb.py — نقطة الدخول الموحّدة لمشروع MyModel (Train The Best).
تربط كل المكوّنات ببعضها: CLI، لوحة المراقبة، الأنابيب التلقائية، والفحوص.
الواجهة الأمامية فقط (Python); كل المحرك يعمل عبر ثنائيات Rust في target/ttb_bin.

أمثلة الاستخدام:
    python pipeline/ttb.py --help
    python pipeline/ttb.py cli --help
    python pipeline/ttb.py dashboard --in runs/telemetry.jsonl --out runs/dashboard.html --refresh 30000
    python pipeline/ttb.py auto --data ./data --out runs/auto --seed 42
    python pipeline/ttb.py smoke --out runs/smoke
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from paths import binary_path  # noqa: E402


def _cmd_cli(args):
    """تحويل الأوامر إلى tools/cli.py."""
    import cli as C  # noqa: E402
    return C.main(args)


def _cmd_dashboard(args):
    """تشغيل لوحة المراقبة من telemetry.jsonl."""
    import dashboard as D  # noqa: E402
    argv = [
        f"--in={args.inp}",
        f"--out={args.out}",
        f"--title={args.title}",
        f"--refresh={args.refresh}",
    ]
    return D.main(argv)


def _cmd_auto(args):
    """تشغيل الأنابيب التلقائية الكاملة."""
    import auto_pipeline as AP  # noqa: E402
    return AP.main(args)


def _cmd_smoke(args):
    """تشغيل اختبار الدخان من خلال cli."""
    import cli as C  # noqa: E402
    # استدعاء أمر smoke مباشرة عبرisiin C.main مع الوسائط المناسبة
    argv = ["smoke", "--out", args.out, "--n", str(args.n), "--dim", str(args.dim), "--seed", str(args.seed)]
    return C.main(argv)


def _cmd_routes(args):
    """عرض جدول التوجيه من خلال Rust."""
    import subprocess
    r = subprocess.run([binary_path("ttb-reg"), "routes", args.registry], capture_output=True, text=True)
    if r.stdout.strip():
        print(r.stdout.strip())
    if r.stderr.strip():
        sys.stderr.write(r.stderr)
    sys.exit(r.returncode)


def _cmd_registry(args):
    """عرض السجل من خلال cli."""
    import cli as C  # noqa: E402
    argv = ["registry", "--registry", args.registry]
    return C.main(argv)


def _cmd_repair_latest(args):
    """إصلاح مؤشر latest في السجل."""
    import subprocess
    cmd = [binary_path("ttb-reg"), "repair-latest", args.registry]
    if args.report_only:
        cmd.append("--report-only")
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.stdout.strip():
        print(r.stdout.strip())
    if r.stderr.strip():
        sys.stderr.write(r.stderr)
    sys.exit(r.returncode)


def _cmd_qwen_train(args):
    """تشغيل نواة التدريب Qwen2.5-0.5B على GPU في Rust (`ttb-train qwen-train`)."""
    import subprocess
    cmd = [binary_path("ttb-train"), "qwen-train"] + list(args.qwen_args)
    r = subprocess.run(cmd)
    sys.exit(r.returncode)


def _cmd_qwen_merge(args):
    """دمج `lora_adapter.safetensors` داخل أوزان `Qwen2.5-0.5B` الأساسية."""
    import subprocess
    cmd = [
        sys.executable,
        str(HERE / "merge_lora.py"),
        "--base-dir", args.base_dir,
        "--adapter", args.adapter,
        "--out", args.out,
        "--lora-alpha", str(args.lora_alpha),
        "--lora-r", str(args.lora_r),
    ]
    r = subprocess.run(cmd)
    sys.exit(r.returncode)


def build_parser():
    p = argparse.ArgumentParser(
        prog="ttb.py",
        description="MyModel — Train The Best (وحدة تشغيل موحّدة لكل المكوّنات)",
    )
    p.add_argument("--registry", default=str(ROOT / "checkpoints"), help="مسار سجل نقاط التفتيش")

    sub = p.add_subparsers(dest="cmd", required=True)

    # --- cli: تمرير كل أوامر cli.py كما هي ---
    cli_p = sub.add_parser("cli", help="تمرير الأوامر إلى tools/cli.py (واجهة Rust)")
    cli_p.add_argument("cli_args", nargs=argparse.REMAINDER, help="وسائط تُمرّر كما هي إلى cli.py")
    cli_p.set_defaults(fn=lambda a: _cmd_cli(a.cli_args))

    # --- dashboard ---
    db = sub.add_parser("dashboard", help="لوحة مراقبة HTML تفاعلية من telemetry.jsonl")
    db.add_argument("--in", dest="inp", default="runs/telemetry.jsonl", help="ملف 텔레متري الدخول")
    db.add_argument("--out", default="runs/dashboard.html", help="ملف HTML المخرج")
    db.add_argument("--title", default="لوحة مراقبة MyModel", help="عنوان اللوحة")
    db.add_argument("--refresh", type=int, default=0, help="تحديث تلقائي كل X ميللي ثانية (0 لإيقاف)")
    db.set_defaults(fn=_cmd_dashboard)

    # --- auto ---
    au = sub.add_parser("auto", help="تشغيل الأنابيب التلقائية الكاملة (auto_pipeline.py)")
    au.add_argument("--data", default=None, help="مسار الداتاسيت (يُكتشف تلقائياً إذا حُذف)")
    au.add_argument("--out", default="runs/auto", help="مجلد المخرجات")
    au.add_argument("--seed", type=int, default=42)
    au.set_defaults(fn=_cmd_auto)

    # --- qwen-train ---
    qt = sub.add_parser("qwen-train", help="تدريب Qwen2.5-0.5B (LoRA FP16) عبر Rust ttb-train")
    qt.add_argument("qwen_args", nargs=argparse.REMAINDER, help="وسائط تُمرر إلى ttb-train qwen-train")
    qt.set_defaults(fn=_cmd_qwen_train)

    # --- qwen-merge ---
    qm = sub.add_parser("qwen-merge", help="دمج lora_adapter.safetensors في model.safetensors")
    qm.add_argument("--base-dir", required=True)
    qm.add_argument("--adapter", required=True)
    qm.add_argument("--out", required=True)
    qm.add_argument("--lora-alpha", type=float, default=32.0)
    qm.add_argument("--lora-r", type=int, default=16)
    qm.set_defaults(fn=_cmd_qwen_merge)

    # --- smoke ---
    sm = sub.add_parser("smoke", help="اختبار دخان شامل من النهاية إلى النهاية")
    sm.add_argument("--out", default="runs/smoke", help="مجلد المخرجات")
    sm.add_argument("--n", type=int, default=4000, help="عدد الصفوف الاصطناعية")
    sm.add_argument("--dim", type=int, default=8, help="البُعد")
    sm.add_argument("--seed", type=int, default=42)
    sm.set_defaults(fn=_cmd_smoke)

    # --- routes ---
    rt = sub.add_parser("routes", help="عرض جدول التوجيه (stages + fallback)")
    rt.set_defaults(fn=_cmd_routes)

    # --- registry ---
    rg = sub.add_parser("registry", help="عرض نقاط التفتيش المسجّلة")
    rg.set_defaults(fn=_cmd_registry)

    # --- repair-latest ---
    rl = sub.add_parser("repair-latest", help="إصلاح مؤشر latest ليشير إلى آخر نقطة آمنة")
    rl.add_argument("--report-only", action="store_true", help="تقرير فقط دون تعديل")
    rl.set_defaults(fn=_cmd_repair_latest)

    return p


def main(argv=None):
    parser = build_parser()
    if argv is None:
        argv = sys.argv[1:]
    a = parser.parse_args(argv)
    if a.cmd is None:
        parser.print_help()
        sys.exit(1)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main() or 0)

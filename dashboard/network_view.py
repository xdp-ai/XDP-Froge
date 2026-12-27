#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
dashboard/network_view.py <model.safetensors> [--k 14] [--max-layers 6] [--stacks 0] [--out network.html]

Writes network.html with the SAME real-weight renderer used by dashboard/dashboard.py
(glowing neurons, curved edges = actual weights, stacked layers outlined).
Reads safetensors with numpy only (no torch).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dashboard as D  # noqa: E402

PAGE = """<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>شبكة MyModel — أوزان حقيقية</title>
<style>
  body{margin:0;background:#05060d;color:#e2e8f0;font:14px/1.6 system-ui,"Segoe UI",Tahoma,sans-serif;padding:14px}
  .graph{overflow-x:auto;border:1px solid rgba(148,163,184,.15);border-radius:16px;
         background:#05060d}
  .graph svg{display:block}
  .netmeta{color:#94a3b8;font-size:12px;margin:8px 2px 0}
</style>
</head>
<body>
@@BODY@@
</body>
</html>
"""


def main(argv=None):
    p = argparse.ArgumentParser(description="شبكة MyModel من أوزان حقيقية")
    p.add_argument("checkpoint", help="model.safetensors (الأساسي)")
    p.add_argument("--k", type=int, default=14, help="عدد العصبونات المعروضة لكل عمود")
    p.add_argument("--max-layers", type=int, default=6, help="أقصى عدد طبقات معروضة")
    p.add_argument("--stacks", type=int, default=0, help="عدد الطبقات المكدّسة")
    p.add_argument("--adapter", default=None, help="lora_adapter.safetensors (BrainFilter values)")
    p.add_argument("--out", default="network.html")
    a = p.parse_args(argv)

    try:
        net = D.load_network(a.checkpoint, k=a.k, max_layers=a.max_layers, stacks=a.stacks,
                             adapter=a.adapter)
    except Exception as e:
        print(f"[NETWORK] تعذّر قراءة {a.checkpoint}: {e}", file=sys.stderr)
        sys.exit(1)

    body = D.network_section(net)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(PAGE.replace("@@BODY@@", body), encoding="utf-8")
    print(f"تم: {out} ({net['L']} طبقات، المعروض {sum(len(r) for r in net['runs'])})")


if __name__ == "__main__":
    main()

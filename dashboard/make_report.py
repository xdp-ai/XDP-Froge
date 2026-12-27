#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""make_report.py: builds the training report automatically.

Steps (no hard-coded values):
  1) renders the base page with pipeline/ttb.py dashboard (telemetry -> html),
  2) replaces charts, KPIs, last-records table and header chips with the real telemetry,
  3) draws the network from the REAL weights of the checkpoint: one row per layer,
     segments = norms of q,k,v,o,gate,up,down. The checkpoint is chosen automatically:
     the promoted model if one exists, otherwise the base being trained.

  python3 dashboard/make_report.py --telemetry runs/active/train/telemetry.jsonl \
      --out runs/report/dashboard.html [--checkpoint PATH] [--title T]
"""
from __future__ import annotations

import argparse, datetime, json, math, os, re, struct, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODULES = [("self_attn.q_proj", "q"), ("self_attn.k_proj", "k"), ("self_attn.v_proj", "v"),
           ("self_attn.o_proj", "o"), ("mlp.gate_proj", "gate"), ("mlp.up_proj", "up"), ("mlp.down_proj", "down")]


def auto_checkpoint(base: str | None) -> Path | None:
    """Promoted model first (runs/latest.json), then the base model being trained."""
    latest = ROOT / "runs" / "latest.json"
    if latest.exists():
        try:
            cur = json.loads(latest.read_text(encoding="utf-8")).get("current", {}).get("model")
            if cur and (ROOT / cur / "model.safetensors").exists():
                return ROOT / cur / "model.safetensors"
        except (ValueError, AttributeError):
            pass
    if base and (ROOT / base / "model.safetensors").exists():
        return ROOT / base / "model.safetensors"
    return None


def load_steps(path: Path):
    rows = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("type") == "qwen_step":
            rows.append(r)
    return rows


def finite(v):
    return isinstance(v, (int, float)) and math.isfinite(v)


def charts_json(rows):
    spec = [("c_train_loss", "الخسارة التدريبية (Train Loss)", "#38bdf8", "loss", "train_loss"),
            ("c_val_loss", "الخسارة على مجموعة التحقق (Val Loss)", "#fb923c", "loss", "val_loss"),
            ("c_lr", "معدل التعلم (Learning Rate)", "#a78bfa", "lr", "lr"),
            ("c_tok_per_s", "الإنتاجية (tok/s)", "#34d399", "tok/s", "tok_per_s"),
            ("c_loss_scale", "مقياس الخسارة (Loss Scale)", "#f472b6", "scale", "loss_scale")]
    out = []
    for cid, title, color, unit, key in spec:
        pts = [{"x": r["step"], "y": r[key]} for r in rows if finite(r.get(key)) and "step" in r]
        out.append({"id": cid, "title": title, "color": color, "unit": unit, "points": pts})
    return out


def kpis_html(rows):
    last = rows[-1]
    prev = rows[-2] if len(rows) > 1 else None
    vals = [r["train_loss"] for r in rows if finite(r.get("train_loss"))]
    best_train = min(vals) if vals else float("nan")

    def delta(key):
        if prev is None or not finite(prev.get(key)) or not finite(last.get(key)):
            return '<span class="d flat">—</span>'
        d = last[key] - prev[key]
        cls = "good" if d < 0 else ("bad" if d > 0 else "flat")
        arrow = "▼" if d < 0 else ("▲" if d > 0 else "•")
        return f'<span class="d {cls}">{arrow} {d:+.4f}</span>'

    skipped = sum(1 for r in rows if r.get("skipped"))
    cards = [
        ("var(--c1)", "الخطوة الحالية", f'{last["step"]}', f'من {len(rows)} سجلاً', ""),
        ("var(--c1)", "Train Loss", f'{last["train_loss"]:.4f}', f'أفضل: {best_train:.4f}', delta("train_loss")),
        ("var(--c2)", "Val Loss", f'{last["val_loss"]:.4f}', "على مجموعة التحقق", delta("val_loss")),
        ("var(--lora)", "Learning Rate", f'{last["lr"]:.2e}', "جدول cosine", ""),
        ("var(--ok)", "Throughput", f'{last["tok_per_s"]:.0f}', "tok/s", ""),
        ("var(--c2)", "Loss Scale", f'{last["loss_scale"]:,.0f}', "Dynamic", ""),
        ("var(--ok)", "خطوات متخطاة", str(skipped), "لا توجد خطوات متخطاة" if skipped == 0 else "راجع السجل", ""),
        ("var(--frz)", "الجهاز / النوع", f'{last.get("device","?")} · {last.get("dtype","?")}',
         f'عدد الطبقات {last.get("num_layers","?")}', ""),
    ]
    body = "".join(
        f'<div class="kpi" style="--acc:{acc}"><div class="l"><span>{lab}</span>{d}</div>'
        f'<div class="v">{v}</div><div class="s">{s}</div></div>' for acc, lab, v, s, d in cards)
    return f'<section class="kpis">{body}</section>'


def table_html(rows):
    trs = []
    for r in list(reversed(rows))[:12]:
        status = "skip" if r.get("skipped") else "ok"
        cls = ' class="skip"' if r.get("skipped") else ""
        trs.append(f"<tr{cls}><td class='num'>{r['step']}</td><td class='num'>{r['train_loss']:.5f}</td>"
                   f"<td class='num'>{r['val_loss']:.5f}</td><td class='num'>{r['lr']:.2e}</td>"
                   f"<td class='num'>{r['loss_scale']:,.0f}</td><td>{status}</td></tr>")
    return "<tbody>" + "".join(trs) + "</tbody>"


def read_norms(path: Path):
    """Frobenius norm of each projection weight, per layer, read from the safetensors file."""
    import numpy as np
    norms = {}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        base = 8 + n
        for name, meta in header.items():
            if name == "__metadata__" or not name.endswith(".weight"):
                continue
            m = re.search(r"layers\.(\d+)\.(.+)\.weight$", name)
            if not m:
                continue
            short = dict(MODULES).get(m.group(2))
            if short is None:
                continue
            s, e = meta["data_offsets"]
            f.seek(base + s)
            buf = f.read(e - s)
            dt = meta["dtype"]
            if dt == "F32":
                x = np.frombuffer(buf, "<f4")
            elif dt == "F16":
                x = np.frombuffer(buf, "<f2").astype(np.float32)
            elif dt == "BF16":
                x = (np.frombuffer(buf, "<u2").astype(np.uint32) << 16).view(np.float32)
            else:
                continue
            norms[(int(m.group(1)), short)] = float(np.sqrt(np.sum(x.astype(np.float64) ** 2)))
    return norms


def network_svg(norms: dict) -> str:
    if not norms:
        return '<div class="empty">لم يُعثر على أوزان للرسم</div>'
    layers = sorted({l for l, _ in norms})
    order = [s for _, s in MODULES]
    gmax = max(norms.values()) or 1.0
    row_h, left, bar_w, gap = 22, 70, 46, 6
    width = left + len(order) * (bar_w + gap) + 20
    height = row_h * len(layers) + 40
    parts = [f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" aria-label="layer norms">']
    for j, s in enumerate(order):
        x = left + j * (bar_w + gap)
        parts.append(f'<text x="{x + bar_w/2}" y="14" font-size="11" text-anchor="middle" fill="#8ea2c0">{s}</text>')
    for i, l in enumerate(layers):
        y = 24 + i * row_h
        parts.append(f'<text x="{left - 8}" y="{y + 14}" font-size="11" text-anchor="end" fill="#8ea2c0">L{l}</text>')
        for j, s in enumerate(order):
            v = norms.get((l, s), 0.0)
            t = min(1.0, v / gmax)
            r = int(59 + (34 - 59) * t); g = int(7 + (211 - 7) * t); b = int(100 + (238 - 100) * t)
            x = left + j * (bar_w + gap)
            parts.append(f'<rect x="{x}" y="{y}" width="{bar_w}" height="{row_h - 4}" rx="4" '
                         f'fill="rgb({r},{g},{b})"><title>L{l} {s}: {v:.3f}</title></rect>')
    parts.append("</svg>")
    return "".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--telemetry", required=True)
    ap.add_argument("--out", default="runs/report/dashboard.html")
    ap.add_argument("--checkpoint", default=None, help="default: automatic (promoted model, else base)")
    ap.add_argument("--base", default=os.environ.get("BASE", "models/active/base"))
    ap.add_argument("--title", default="MyModel XDP")
    a = ap.parse_args()

    tel = Path(a.telemetry)
    rows = load_steps(tel)
    if not rows:
        sys.exit(f"no qwen_step records in {tel}")
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)

    # 1) base page from the project's own dashboard tool
    subprocess.run([sys.executable, str(ROOT / "pipeline/ttb.py"), "dashboard", "--in", str(tel),
                    "--out", str(out), "--title", a.title], check=True)
    html = out.read_text(encoding="utf-8")

    # 2) real data everywhere
    html = re.sub(r"const CHARTS = .*?;\nfunction fixAxes",
                  lambda m: "const CHARTS = " + json.dumps(charts_json(rows), ensure_ascii=False) + ";\nfunction fixAxes",
                  html, count=1, flags=re.S)
    html = re.sub(r'<section class="kpis">.*?</section>', lambda m: kpis_html(rows), html, count=1, flags=re.S)
    html = re.sub(r"<tbody>.*?</tbody>", lambda m: table_html(rows), html, count=1, flags=re.S)
    last = rows[-1]
    chips = {"الخطوة": str(last["step"]), "الطبقات": str(last.get("num_layers", "?")),
             "LoRA r": str(last.get("lora_r", "?")), "الجهاز": str(last.get("device", "?"))}
    for k, v in chips.items():
        html = re.sub(rf"({re.escape(k)} <b>)[^<]*(</b>)", lambda m, v=v: m.group(1) + v + m.group(2), html, count=1)
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    html = re.sub(r"محدَّث: [^<]*", "محدَّث: " + now, html, count=1)

    # 3) network from the real checkpoint (auto-selected)
    ck = Path(a.checkpoint) if a.checkpoint else auto_checkpoint(a.base)
    if ck and ck.exists():
        norms = read_norms(ck)
        svg = network_svg(norms)
        note = f'<div class="empty" style="text-align:right">المصدر: {ck}</div>'
        html = re.sub(r'<div class="empty">.*?</div>', lambda m: svg + note, html, count=1, flags=re.S)
        print(f"network from {ck} ({len(set(l for l, _ in norms))} layers)")
    else:
        print("WARN: no checkpoint found; network section left empty")

    out.write_text(html, encoding="utf-8")
    print("report:", out)


if __name__ == "__main__":
    main()

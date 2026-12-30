#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
لوحة مراقبة تدريب MyModel (صفحة HTML واحدة مستقلة).

تقرأ telemetry.jsonl وتولّد صفحة تحوي:
  * بطاقات مؤشرات رئيسية مع آخر قيمة صالحة ومؤشر التغيّر
  * تنبيهات عند تخطي خطوات أو ظهور NaN
  * رسوم بيانية تفاعلية (Chart.js)
  * مخطط عُقد الشبكة (تدفّق LoRA / الطبقات المجمّدة) مع لوحة فحص عند النقر
  * جدول آخر السجلات
  * وضع داكن/فاتح وتحديث تلقائي اختياري

يفهم السجلات: `type: "qwen_step"` (ttb-train qwen-train)، و`type: "step"`، والأسطر القديمة
التي لا تحمل type ولكن فيها `step` و`train_loss`. القيم NaN/Infinity تُعامل كقيم مفقودة.
"""

import argparse
import html
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

CHART_JS_URL = "https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"

# Model geometry used to draw the graph. Qwen2.5-0.5B values, and the 10M spec for other runs.
QWEN_SPEC = dict(name="Qwen2.5-0.5B", hidden=896, inter=4864, vocab=151936, kv=128)
SPEC_10M = dict(name="ttb-10m", hidden=256, inter=1024, vocab=8192, kv=256)

METRICS = [
    ("train_loss", "الخسارة التدريبية (Train Loss)", "#38bdf8", "loss"),
    ("val_loss", "الخسارة على مجموعة التحقق (Val Loss)", "#fb923c", "loss"),
    ("lr", "معدل التعلم (Learning Rate)", "#a78bfa", "lr"),
    ("tok_per_s", "الإنتاجية (tok/s)", "#34d399", "tok/s"),
    ("loss_scale", "مقياس الخسارة (Loss Scale, FP16)", "#f472b6", "scale"),
]


# ---------------------------------------------------------------- data

def _const_none(_):
    return None


def _clean(v):
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_clean(x) for x in v]
    return v


def _normalize(row):
    """Maps every supported record shape onto train_loss/val_loss/step keys."""
    kind = row.get("type")
    is_step = kind in ("step", "qwen_step", "lm_step") or ("step" in row and ("train_loss" in row or "loss" in row))
    if not is_step:
        return None
    out = dict(row)
    if out.get("train_loss") is None and out.get("loss") is not None:
        out["train_loss"] = out["loss"]
    if out.get("loss") is None and out.get("train_loss") is not None:
        out["loss"] = out["train_loss"]
    out["skipped"] = bool(out.get("skipped") or out.get("rollback"))
    return out


def read_telemetry(path):
    """Reads telemetry.jsonl. Malformed or partial lines are skipped; NaN/Infinity become None."""
    p = Path(path)
    if not p.exists():
        return []
    rows = []
    for line in p.read_text(encoding="utf-8-sig", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line, parse_constant=_const_none)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            n = _normalize(_clean(obj))
            if n is not None:
                rows.append(n)
    return rows


def last_valid(rows, key):
    for r in reversed(rows):
        v = r.get(key)
        if isinstance(v, (int, float)) and math.isfinite(v):
            return v, r.get("step")
    return None, None


def prev_valid(rows, key):
    seen = False
    for r in reversed(rows):
        v = r.get(key)
        if not (isinstance(v, (int, float)) and math.isfinite(v)):
            continue
        if seen:
            return v
        seen = True
    return None


def model_spec(rows):
    last = rows[-1] if rows else {}
    m = str(last.get("model", "")).lower()
    return QWEN_SPEC if "qwen" in m else SPEC_10M


# ---------------------------------------------------------------- styles

CSS = """
:root{--bg:#0b1020;--panel:#121a2e;--panel2:#18223b;--bd:#26324f;--fg:#e6edf7;--mut:#8ea2c0;
--c1:#38bdf8;--c2:#fb923c;--ok:#34d399;--warn:#fbbf24;--err:#f87171;--lora:#a78bfa;--frz:#64748b}
body.light{--bg:#f4f7fb;--panel:#ffffff;--panel2:#eef3fa;--bd:#d7e0ee;--fg:#0f172a;--mut:#5b6b85}
*{box-sizing:border-box}
html{scroll-behavior:smooth}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.6 "Segoe UI",Tahoma,system-ui,sans-serif;direction:rtl}
a{color:var(--c1)}
.top{position:sticky;top:0;z-index:20;display:flex;justify-content:space-between;align-items:center;gap:12px;
 padding:10px 22px;background:color-mix(in srgb,var(--bg) 85%,transparent);backdrop-filter:blur(10px);border-bottom:1px solid var(--bd)}
.brand{display:flex;align-items:center;gap:10px;font-weight:700;font-size:16px}
.logo{width:34px;height:34px;border-radius:10px;display:grid;place-items:center;color:#fff;font-weight:800;
 background:linear-gradient(135deg,#0ea5e9,#8b5cf6);box-shadow:0 6px 18px rgba(14,165,233,.3)}
.live{width:8px;height:8px;border-radius:50%;background:var(--ok);box-shadow:0 0 0 0 var(--ok);animation:ping 2s infinite}
@keyframes ping{0%{box-shadow:0 0 0 0 rgba(52,211,153,.6)}70%{box-shadow:0 0 0 8px rgba(52,211,153,0)}100%{box-shadow:0 0 0 0 rgba(52,211,153,0)}}
.btns{display:flex;gap:8px;flex-wrap:wrap}
.btn{background:var(--panel);color:var(--fg);border:1px solid var(--bd);border-radius:999px;padding:6px 14px;font-size:12.5px;cursor:pointer}
.btn:hover{border-color:var(--c1)}
.wrap{max-width:1400px;margin:0 auto;padding:22px}
.hero{display:flex;justify-content:space-between;align-items:flex-end;flex-wrap:wrap;gap:14px;margin-bottom:18px}
.hero h1{margin:0 0 4px;font-size:24px;letter-spacing:-.01em}
.hero p{margin:0;color:var(--mut);font-size:13px}
.chips{display:flex;gap:8px;flex-wrap:wrap}
.chip{background:var(--panel);border:1px solid var(--bd);border-radius:999px;padding:5px 12px;font-size:12.5px;color:var(--mut)}
.chip b{color:var(--fg);font-family:ui-monospace,Consolas,monospace;direction:ltr;display:inline-block}
.notice{display:none;margin-bottom:16px;padding:12px 16px;border-radius:12px;font-size:13px;
 background:rgba(251,191,36,.10);border:1px solid rgba(251,191,36,.35);color:var(--warn)}
.notice.show{display:block}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin-bottom:18px}
.kpi{position:relative;background:var(--panel);border:1px solid var(--bd);border-radius:16px;padding:16px 16px 14px;overflow:hidden}
.kpi::after{content:"";position:absolute;inset:auto 0 0 0;height:3px;background:var(--acc,var(--c1));opacity:.9}
.kpi .l{color:var(--mut);font-size:12px;display:flex;justify-content:space-between;align-items:center;gap:6px}
.kpi .v{font:700 24px/1.25 ui-monospace,Consolas,monospace;direction:ltr;text-align:right;margin-top:8px;letter-spacing:-.02em}
.kpi .s{font-size:11.5px;color:var(--mut);min-height:17px;margin-top:2px}
.d{font:600 11px/1 ui-monospace,Consolas,monospace;padding:4px 7px;border-radius:7px;direction:ltr;white-space:nowrap}
.d.good{background:rgba(52,211,153,.14);color:var(--ok)}.d.bad{background:rgba(248,113,113,.14);color:var(--err)}.d.flat{background:rgba(142,162,192,.12);color:var(--mut)}
.panel{background:var(--panel);border:1px solid var(--bd);border-radius:18px;padding:18px;margin-bottom:18px}
.ph{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;margin-bottom:12px}
.ph h2{margin:0;font-size:16px}
.ph small{color:var(--mut);font-size:12px}
.charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:16px}
.cbox{background:var(--panel2);border:1px solid var(--bd);border-radius:14px;padding:12px;height:270px;position:relative}
.cbox h3{margin:0 0 6px;font-size:13px;color:var(--mut);font-weight:600}
.cbox .cv{position:absolute;inset:40px 12px 12px 12px}
.empty{color:var(--mut);text-align:center;padding:36px 12px;font-size:13px}
/* graph */
.graph{overflow-x:auto;border:1px solid var(--bd);border-radius:14px;background:radial-gradient(900px 300px at 50% 0%,rgba(56,189,248,.07),transparent 70%),var(--panel2);padding:10px}
.legend{display:flex;gap:14px;flex-wrap:wrap;font-size:12px;color:var(--mut)}
.legend i{display:inline-block;width:18px;height:3px;border-radius:2px;vertical-align:middle;margin-inline-end:6px}
.flow{stroke-dasharray:6 6;animation:march 1.2s linear infinite}
@keyframes march{to{stroke-dashoffset:-12}}
.node{cursor:pointer;transition:transform .15s}
.node:hover .body{stroke-width:2.6}
.node:focus{outline:none}.node:focus .body{stroke-width:2.6}
.node.sel .body{stroke-width:3}
.inspector{margin-top:12px;display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:10px}
.ins{background:var(--panel2);border:1px solid var(--bd);border-radius:12px;padding:10px 12px}
.ins .k{color:var(--mut);font-size:11.5px}
.ins .vv{font-family:ui-monospace,Consolas,monospace;direction:ltr;text-align:left;font-size:13px;word-break:break-all}
.tag{display:inline-block;padding:2px 9px;border-radius:999px;font-size:11.5px;font-weight:700}
details{margin-top:12px}
summary{cursor:pointer;color:var(--c1);font-weight:600}
.tw{overflow-x:auto;margin-top:8px}
table{width:100%;border-collapse:collapse;font-size:12.5px}
th,td{border-bottom:1px solid var(--bd);padding:8px 10px;text-align:right;white-space:nowrap}
th{color:var(--mut);font-weight:600;background:var(--panel2);position:sticky;top:0}
td.num{font-family:ui-monospace,Consolas,monospace;direction:ltr;text-align:left}
tr.skip td{background:rgba(251,191,36,.08)}
.foot{color:var(--mut);font-size:12px;text-align:center;padding:14px 0 6px}
@media (max-width:720px){.charts{grid-template-columns:1fr}.top{flex-direction:column;align-items:stretch}}
"""

NODE_COLORS = {
    "lora": "#a78bfa",     # trainable LoRA path on top of a frozen base
    "frozen": "#64748b",   # frozen base weights
    "trainable": "#38bdf8",
    "tied": "#34d399",
}


# ---------------------------------------------------------------- real network (weights from checkpoint)

def _select(scores, k):
    """Indices of the k highest-scoring neurons, returned in ascending index order."""
    k = min(k, len(scores))
    idx = np.argsort(-scores)[:k]
    return np.sort(idx)


def _hex_mix(a, b, t):
    ca = [int(a[i:i + 2], 16) for i in (1, 3, 5)]
    cb = [int(b[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(ca, cb))


def _open_safetensors(path):
    """Open a safetensors file with torch if available (supports bfloat16), else numpy."""
    from safetensors import safe_open
    try:
        import torch  # noqa: F401
        return safe_open(str(path), framework="pt", device="cpu"), True
    except ImportError:
        return safe_open(str(path), framework="np"), False


def _tensor_f32(f, name, is_torch):
    t = f.get_tensor(name)
    if is_torch:
        return t.detach().float().cpu().numpy()
    return t.astype(np.float32)


def load_brain(path):
    """Measured BrainFilterStack values from the trained LoRA adapter (keys: stack{i}.*)."""
    out = {}
    cm, is_torch = _open_safetensors(path)
    with cm as f:
        for key in f.keys():
            head = key.split(".")[0]
            if not (head.startswith("stack") and head[5:].isdigit()):
                continue
            i = int(head[5:])
            if i in out:
                continue
            forget = _tensor_f32(f, f"stack{i}.forget", is_torch)
            up = _tensor_f32(f, f"stack{i}.up.weight", is_torch)
            down = _tensor_f32(f, f"stack{i}.down.weight", is_torch)
            gate = 1.0 / (1.0 + np.exp(-forget))
            out[i] = {
                "gate_mean": float(gate.mean()),
                "up_norm": float(np.linalg.norm(up)),
                "down_norm": float(np.linalg.norm(down)),
                "bottleneck": int(down.shape[0]),
                "hidden": int(down.shape[1]),
            }
    return out


def load_network(ckpt, k=14, max_layers=6, stacks=0, adapter=None):
    """Reads REAL weights from a base safetensors checkpoint (Qwen-style `layers.N.mlp.*`).

    Returns a dict with the selected layers, per-layer neuron scores, the sampled weight blocks,
    and, for stacked layers, whether o_proj / down_proj are exactly zero (identity-safe check).
    """
    cm, is_torch = _open_safetensors(ckpt)
    with cm as f:
        keys = set(f.keys())
        probe = next((x for x in keys if x.endswith("layers.0.mlp.up_proj.weight")), None)
        if probe is None:
            raise ValueError("no layers.0.mlp.up_proj.weight in checkpoint")
        prefix = probe[: probe.index("layers.0.")]
        L = 0
        while f"{prefix}layers.{L}.mlp.up_proj.weight" in keys:
            L += 1
        S = max(0, min(int(stacks or 0), L))
        base = L - S

        budget = max(max_layers, 1)
        if L <= budget:
            shown = list(range(L))
        else:
            n_base = max(budget - S, 1)
            shown = list(range(min(n_base, base))) + list(range(base, L))
        runs, cur = [], []
        for i in shown:
            if cur and i != cur[-1] + 1:
                runs.append(cur)
                cur = []
            cur.append(i)
        if cur:
            runs.append(cur)

        def get(i, name):
            return _tensor_f32(f, f"{prefix}layers.{i}.{name}", is_torch)

        layers = {}
        for i in shown:
            up = get(i, "mlp.up_proj.weight")      # [inter, hidden]
            down = get(i, "mlp.down_proj.weight")  # [hidden, inter]
            entry = {"up": up, "down": down,
                     "res_score": np.linalg.norm(up, axis=0),            # residual dims read by this layer
                     "mlp_score": np.linalg.norm(up, axis=1) * np.linalg.norm(down, axis=0)}
            # The base model is never restructured: BrainFilter blocks come only from the adapter.
            entry["identity_safe"] = None
            entry["stacked"] = False
            entry["kv_dim"] = int(get(i, "self_attn.k_proj.weight").shape[0])
            entry["inter"] = int(up.shape[0])
            entry["hidden"] = int(up.shape[1])
            layers[i] = entry
        out_scores = {i: np.linalg.norm(layers[i]["down"], axis=1) for i in shown}

    brain = {}
    if adapter and Path(adapter).exists():
        brain = load_brain(adapter)
    return {"L": L, "stacks": S, "base": base, "runs": runs, "layers": layers,
            "out_scores": out_scores, "k": k, "ckpt": Path(ckpt).name,
            "brain": brain, "adapter": Path(adapter).name if brain else None}


def _hsl(h, s, l, a=1.0):
    """HSL -> hex. Plain hex colours render the same in browsers and in SVG converters."""
    import colorsys
    r, g, b = colorsys.hls_to_rgb((h % 360) / 360.0, l / 100.0, s / 100.0)
    return "#{:02x}{:02x}{:02x}".format(round(r * 255), round(g * 255), round(b * 255))


def _block_card(x, y, w, h, title, lines, accent, title_color="#f8fafc"):
    """One explained block: title on top, short monospace lines below (all values real)."""
    out = [f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="12" '
           f'fill="#0b1020" fill-opacity=".92" stroke="{accent}" stroke-width="1.4"/>',
           f'<rect x="{x + 10:.1f}" y="{y + 7:.1f}" width="{w - 20:.1f}" height="2.5" rx="1.5" fill="{accent}"/>',
           f'<text x="{x + 12:.1f}" y="{y + 24:.1f}" fill="{title_color}" font-size="12" font-weight="700" '
           f'font-family="sans-serif">{html.escape(title)}</text>']
    for j, line in enumerate(lines):
        out.append(f'<text x="{x + 12:.1f}" y="{y + 42 + j * 15:.1f}" fill="#cbd5e1" font-size="10.5" '
                   f'font-family="monospace">{html.escape(line)}</text>')
    return "".join(out)


def render_network_svg(net, height=640):
    """Real-weight network with explained blocks.

    Top row: each decoder layer as a card (input hidden, attention, MLP, residual output).
    Middle: the real selected neurons, edges = actual weights (strongest 18%).
    Bottom row: BrainFilterStack blocks, with values measured from the LoRA adapter.
    """
    k = net["k"]
    cols, edges = [], []
    for run in net["runs"]:
        prev_col, prev_mlp_sel = None, None
        for i in run:
            ly = net["layers"][i]
            res_sel = _select(ly["res_score"], k)
            cols.append({"label": f"residual {i}", "nodes": list(zip(res_sel, ly["res_score"][res_sel])),
                         "stacked": ly["stacked"], "layer": i, "kind": "res"})
            r_idx = len(cols) - 1
            if prev_col is not None:
                edges.append((prev_col, r_idx, net["layers"][i - 1]["down"][np.ix_(res_sel, prev_mlp_sel)]))
            mlp_sel = _select(ly["mlp_score"], k)
            cols.append({"label": f"MLP {i}", "nodes": list(zip(mlp_sel, ly["mlp_score"][mlp_sel])),
                         "stacked": ly["stacked"], "layer": i, "kind": "mlp"})
            m_idx = len(cols) - 1
            edges.append((r_idx, m_idx, ly["up"][np.ix_(mlp_sel, res_sel)]))
            prev_col, prev_mlp_sel = m_idx, mlp_sel
        last = run[-1]
        o_sel = _select(net["out_scores"][last], k)
        cols.append({"label": "output" if last == net["L"] - 1 else f"after {last}",
                     "nodes": list(zip(o_sel, net["out_scores"][last][o_sel])), "stacked": False,
                     "layer": last, "kind": "out",
                     "gap_after": last < net["L"] - 1 and (last + 1) not in [j for r in net["runs"] for j in r]})
        edges.append((prev_col, len(cols) - 1, net["layers"][last]["down"][np.ix_(o_sel, mlp_sel)]))

    # --- geometry -------------------------------------------------------------
    step = 170.0
    gap_extra = 70.0
    pad_x = 96.0
    gaps = sum(1 for c in cols if c.get("gap_after"))
    xs, x = [], pad_x
    for c in cols:
        xs.append(x)
        x += step + (gap_extra if c.get("gap_after") else 0)
    width = int(max(900, xs[-1] + pad_x))

    top_card_y, top_card_h = 10, 150
    col_label_y = 178
    neuron_top = 196
    neuron_bottom = height - 178
    brain_y = height - 150
    brain_h = 136

    n_cols = len(cols)
    hue = lambda idx: 285 - 110 * (idx / max(n_cols - 1, 1))
    gmax = max((float(np.abs(W).max()) for _, _, W in edges if W.size), default=1.0) or 1.0
    adapter_name = net.get("adapter")
    brain = net.get("brain") or {}

    out = []
    defs = [
        '<radialGradient id="bg" cx="50%" cy="45%" r="80%"><stop offset="0" stop-color="#14183a"/>'
        '<stop offset="1" stop-color="#05060d"/></radialGradient>',
        '<filter id="soft" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur stdDeviation="2" result="b"/>'
        '<feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>',
        '<filter id="halo" x="-100%" y="-100%" width="300%" height="300%"><feGaussianBlur stdDeviation="5" result="b"/>'
        '<feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>',
    ]
    for idx in range(n_cols):
        h = hue(idx)
        defs.append(
            f'<radialGradient id="n{idx}" cx="35%" cy="35%" r="70%">'
            f'<stop offset="0" stop-color="{_hsl(h, 100, 92)}"/>'
            f'<stop offset=".45" stop-color="{_hsl(h, 95, 66)}"/>'
            f'<stop offset="1" stop-color="{_hsl(h, 90, 38)}"/></radialGradient>')
    out.append(f'<rect width="{width}" height="{height}" fill="url(#bg)"/>')

    # --- top row: one explained card per decoder layer -------------------------
    res_idx = {c["layer"]: i for i, c in enumerate(cols) if c["kind"] == "res"}
    mlp_idx = {c["layer"]: i for i, c in enumerate(cols) if c["kind"] == "mlp"}
    out_idx = [i for i, c in enumerate(cols) if c["kind"] == "out"]
    for run in net["runs"]:
        for i in run:
            ly = net["layers"][i]
            xa, xb = xs[res_idx[i]], xs[mlp_idx[i]]
            cx0, cw = xa - 70, (xb - xa) + 140
            title = f"Layer {i}" + ("  ★ stacked" if ly["stacked"] else "")
            lines = [
                f"in   residual  h={ly['hidden']}",
                f"attn Q,O {ly['hidden']}  K,V {ly['kv_dim']}",
                f"mlp  SwiGLU {ly['hidden']}->{ly['inter']}->{ly['hidden']}",
                "out  x + attn + mlp",
            ]
            acc = "#fbbf24" if ly["stacked"] else "#7c3aed"
            out.append(_block_card(cx0, top_card_y, cw, top_card_h, title, lines, acc,
                                   "#fde68a" if ly["stacked"] else "#f8fafc"))
    for oi in out_idx:
        ox = xs[oi]
        out.append(_block_card(ox - 62, top_card_y, 124, top_card_h, "Output",
                               ["hidden -> norm", "-> lm_head", "(tied emb.)"], "#34d399"))

    # --- column labels and neuron counts ---------------------------------------
    for idx, c in enumerate(cols):
        lab = "#fbbf24" if c["stacked"] else "#94a3b8"
        out.append(f'<text x="{xs[idx]:.1f}" y="{col_label_y}" text-anchor="middle" fill="{lab}" '
                   f'font-size="11" letter-spacing=".4" font-family="sans-serif">'
                   f'{html.escape(c["label"].upper())}</text>')
        out.append(f'<text x="{xs[idx]:.1f}" y="{col_label_y + 14}" text-anchor="middle" fill="#475569" '
                   f'font-size="9.5" font-family="monospace">top {len(c["nodes"])} of {k}</text>')

    # --- stacked-layer band (base layers zeroed = identity check) -------------
    stacked_x = []  # no base-layer stacking; BrainFilter blocks are drawn below (see brain section)
    if stacked_x:
        x0, x1 = min(stacked_x) - 34, max(stacked_x) + 34
        out.append(f'<rect x="{x0:.1f}" y="{neuron_top - 14}" width="{x1 - x0:.1f}" '
                   f'height="{neuron_bottom - neuron_top + 28}" rx="22" fill="rgba(251,191,36,.035)" '
                   f'stroke="rgba(251,191,36,.35)" stroke-width="1" stroke-dasharray="4 6"/>')

    # --- edges: real weights, strongest 18% per boundary -----------------------
    eg = []
    for a, b, W in edges:
        ca, cb = cols[a], cols[b]
        na, nb = len(ca["nodes"]), len(cb["nodes"])
        ya = [neuron_top + (j + 0.5) * (neuron_bottom - neuron_top) / na for j in range(na)]
        yb = [neuron_top + (j + 0.5) * (neuron_bottom - neuron_top) / nb for j in range(nb)]
        absW = np.abs(W)
        thr = np.quantile(absW, 0.82) if absW.size else 0
        hA = hue(a)
        for bi in range(W.shape[0]):
            for ai in range(W.shape[1]):
                w = float(W[bi, ai])
                if abs(w) < thr:
                    continue
                t = abs(w) / gmax
                color = _hsl(hA if w > 0 else 330, 95, 65 if w > 0 else 68)
                x1, x2 = xs[a], xs[b]
                mx = (x1 + x2) / 2
                eg.append(f'<path d="M{x1:.1f},{ya[ai]:.1f} C{mx:.1f},{ya[ai]:.1f} {mx:.1f},{yb[bi]:.1f} '
                          f'{x2:.1f},{yb[bi]:.1f}" stroke="{color}" stroke-width="{0.5 + 1.6 * t:.2f}" '
                          f'stroke-opacity="{0.12 + 0.55 * t ** 1.3:.3f}" fill="none"/>')
    out.append(f'<g filter="url(#soft)">{"".join(eg)}</g>')

    # --- neurons ----------------------------------------------------------------
    for idx, c in enumerate(cols):
        n = len(c["nodes"])
        smax = max((s for _, s in c["nodes"]), default=1.0) or 1.0
        for j, (nid, s) in enumerate(c["nodes"]):
            y = neuron_top + (j + 0.5) * (neuron_bottom - neuron_top) / n
            t = (float(s) / smax) ** 0.9
            r = 3.2 + 4.2 * t
            ring = "#fbbf24" if c["stacked"] else _hsl(hue(idx), 100, 85)
            out.append(f'<g><circle cx="{xs[idx]:.1f}" cy="{y:.1f}" r="{r + 3:.1f}" fill="{_hsl(hue(idx), 100, 70)}" '
                       f'fill-opacity="{0.10 + 0.15 * t:.3f}" filter="url(#halo)"/>'
                       f'<circle cx="{xs[idx]:.1f}" cy="{y:.1f}" r="{r:.1f}" fill="url(#n{idx})" stroke="{ring}" '
                       f'stroke-width="0.8"><title>{html.escape(c["label"])} · neuron #{int(nid)} · '
                       f'norm {float(s):.4f}</title></circle></g>')

    # --- bottom row: ONLY the BrainFilterStack blocks that exist in the adapter ----
    # A block is drawn only where the trained file contains stack{i}.*; no placeholders.
    for i in sorted(brain):
        if i not in mlp_idx or (i + 1) not in res_idx:  # block must sit between two displayed layers
            continue
        gx = (xs[mlp_idx[i]] + xs[res_idx[i + 1]]) / 2
        bstat = brain[i]
        zero_ok = "yes" if bstat["up_norm"] == 0 else f"no ({bstat['up_norm']:.4f})"
        lines = [
            f"in  h={bstat['hidden']} -> down {bstat['bottleneck']}",
            f"    SiLU -> up {bstat['bottleneck']} -> {bstat['hidden']}",
            f"gate sigma(forget) mean {bstat['gate_mean']:.3f}",
            f"zero-init ok: {zero_ok}",
        ]
        out.append(f'<line x1="{gx:.1f}" y1="{neuron_bottom + 6}" x2="{gx:.1f}" y2="{brain_y}" '
                   f'stroke="#c084fc" stroke-dasharray="3 4" stroke-width="1.2"/>')
        out.append(_block_card(gx - 118, brain_y, 236, brain_h, f"BrainFilter  after L{i}", lines,
                               "#c084fc", "#f3e8ff"))
    out.append(f'<text x="{width - 14}" y="{height - 10}" text-anchor="end" fill="#475569" font-size="10" '
               f'font-family="monospace">{html.escape(net["ckpt"])}'
               + (f' · adapter {html.escape(adapter_name)}' if adapter_name else ' · no adapter')
               + f' · k={k}</text>')
    return (f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" '
            f'direction="ltr" style="direction:ltr;text-align:left" '
            f'aria-label="شبكة حقيقية من {html.escape(net["ckpt"])}"><defs>{"".join(defs)}</defs>'
            + "".join(out) + "</svg>")


def runs_as_lists(net):
    return [list(r) for r in net["runs"]]


def stack_status(net):
    """Plain-language summary from the measured adapter (no invented block counts)."""
    brain = net.get("brain") or {}
    if not brain:
        return "لا يوجد adapter: لم تُقَس كتل BrainFilter"
    zero = sum(1 for b in brain.values() if b["up_norm"] == 0)
    return (f"{len(brain)} كتلة BrainFilter مقاسة من {net.get('adapter')} · "
            f"{zero} منها ما زالت هوية (W_up = 0)")


def network_section(net, error=None):
    if error:
        return f'<div class="empty">تعذّر قراءة الأوزان: {html.escape(error)}</div>'
    if net is None:
        return ('<div class="empty">لا يوجد checkpoint. مرّر <code>--checkpoint models/base/model.safetensors</code> '
                'ليُرسم المخطط من أوزان النموذج الحقيقية.</div>')
    return (f'<div class="graph">{render_network_svg(net)}</div>'
            f'<p class="netmeta">{html.escape(stack_status(net))} · الطبقات: {net["L"]} · '
            f'المعروض: {sum(len(r) for r in net["runs"])} · k={net["k"]} عصبون لكل عمود · '
            f'الخطوط = أوزان حقيقية (أزرق موجب، برتقالي سالب) · المصدر: {html.escape(net["ckpt"])}</p>')


# ---------------------------------------------------------------- html parts

def _fmt(v, d=4):
    return "—" if v is None else f"{v:.{d}f}"


def _fmt_params(n):
    for size, unit in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if n >= size:
            return f"{n / size:.2f}{unit}"
    return str(n)


def _delta(cur, prev, lower_is_better=True):
    if cur is None or prev is None:
        return ""
    diff = cur - prev
    if abs(diff) < 1e-9:
        return '<span class="d flat">= 0</span>'
    good = (diff < 0) if lower_is_better else (diff > 0)
    arrow = "▲" if diff > 0 else "▼"
    return f'<span class="d {"good" if good else "bad"}">{arrow} {diff:+.4f}</span>'


def kpi_cards(rows):
    tr, tr_step = last_valid(rows, "train_loss")
    va, _ = last_valid(rows, "val_loss")
    lr, _ = last_valid(rows, "lr")
    tps, _ = last_valid(rows, "tok_per_s")
    sc, _ = last_valid(rows, "loss_scale")
    last = rows[-1] if rows else {}
    skipped = sum(1 for r in rows if r.get("skipped"))
    best_tr = min((r["train_loss"] for r in rows if isinstance(r.get("train_loss"), (int, float))), default=None)
    dev = f"{last.get('device', '—')} · {last.get('dtype', '—')}" if rows else "—"

    def card(label, value, sub, delta="", acc="var(--c1)"):
        return (f'<div class="kpi" style="--acc:{acc}"><div class="l"><span>{label}</span>{delta}</div>'
                f'<div class="v">{value}</div><div class="s">{sub}</div></div>')

    stale = lambda key: ("" if (rows and (rows[-1].get(key) is not None)) else
                         (f"آخر قيمة صالحة من خطوة {last_valid(rows, key)[1]}" if last_valid(rows, key)[1] else ""))
    return "".join([
        card("الخطوة الحالية", str(last.get("step", "—")), f"من {last.get('step','—')} خطوة مسجّلة"),
        card("Train Loss", _fmt(tr), stale("train_loss") or f"أفضل قيمة: {_fmt(best_tr)}",
             _delta(tr, prev_valid(rows, "train_loss")), "var(--c1)"),
        card("Val Loss", _fmt(va), stale("val_loss") or "على مجموعة التحقق المجمّدة",
             _delta(va, prev_valid(rows, "val_loss")), "var(--c2)"),
        card("Learning Rate", "—" if lr is None else f"{lr:.2e}", "جدول cosine مع warmup", "", "var(--lora)"),
        card("Throughput", "—" if tps is None else f"{tps:,.0f}", "tok/s", "", "var(--ok)"),
        card("Loss Scale", "—" if sc is None else f"{sc:,.0f}", "Dynamic (FP16)", "", "var(--c2)"),
        card("خطوات متخطاة", str(skipped), "تحديث أُسقط بسبب NaN/Inf" if skipped else "لا توجد خطوات متخطاة",
             "", "var(--warn)" if skipped else "var(--ok)"),
        card("الجهاز / النوع", dev, f"عدد الطبقات {last.get('num_layers', '—')}", "", "var(--frz)"),
    ])


def notice_html(rows):
    if not rows:
        return "", False
    last = rows[-1]
    if last.get("skipped"):
        why = last.get("skip_reason") or "قيمة غير صالحة"
        return (f"تم تخطي تحديث الخطوة {last.get('step')} ({html.escape(str(why))}). "
                "المعروض أعلاه هو آخر قيمة صالحة، والـ checkpoint لم يتأثر."), True
    if last.get("nonfinite"):
        return f"الخطوة {last.get('step')} تحتوي قيمة غير صالحة (NaN/Inf).", True
    return "", False


def charts_html(rows):
    blocks, configs = [], []
    for key, title, color, unit in METRICS:
        pts = [{"x": r.get("step"), "y": r.get(key)} for r in rows
               if r.get("step") is not None and (r.get(key) is None or isinstance(r.get(key), (int, float)))]
        if not any(p["y"] is not None for p in pts):
            continue
        cid = f"c_{key}"
        blocks.append(f'<div class="cbox"><h3>{html.escape(title)}</h3><div class="cv"><canvas id="{cid}"></canvas></div></div>')
        configs.append({"id": cid, "title": title, "color": color, "unit": unit, "points": pts})
    if not blocks:
        return ('<div class="empty">لا توجد بيانات بعد. شغّل التدريب ليظهر هنا منحنى الخسارة.</div>', "[]")
    return "".join(blocks), json.dumps(configs, ensure_ascii=False)


def logs_html(rows):
    if not rows:
        return '<div class="empty">لا توجد سجلات بعد.</div>'
    body = []
    for r in rows[-15:][::-1]:
        cls = ' class="skip"' if r.get("skipped") else ""
        status = "متخطّى" if r.get("skipped") else ("NaN" if r.get("nonfinite") else "ok")
        body.append(
            f"<tr{cls}><td class='num'>{html.escape(str(r.get('step','—')))}</td>"
            f"<td class='num'>{_fmt(r.get('train_loss'), 5)}</td>"
            f"<td class='num'>{_fmt(r.get('val_loss'), 5)}</td>"
            f"<td class='num'>{'—' if r.get('lr') is None else f'{r['lr']:.2e}'}</td>"
            f"<td class='num'>{'—' if r.get('loss_scale') is None else f'{r['loss_scale']:,.0f}'}</td>"
            f"<td>{status}</td></tr>")
    return ("<table><thead><tr><th>الخطوة</th><th>Train</th><th>Val</th><th>LR</th>"
            "<th>Loss Scale</th><th>الحالة</th></tr></thead><tbody>" + "".join(body) + "</tbody></table>")


def tree_html(tree):
    rows = "".join(
        f"<tr><td>{html.escape(l)}</td><td class='num'>{html.escape(t or '—')}</td>"
        f"<td class='num'>{html.escape(s)}</td><td class='num'>{_fmt_params(p) if p else '—'}</td>"
        f"<td>{html.escape(r)}</td></tr>"
        for l, t, s, p, r in tree)
    return ("<details><summary>شجرة الوحدات الكاملة (Module Tree)</summary><div class='tw'><table>"
            "<thead><tr><th>الوحدة</th><th>Tensor</th><th>Shape</th><th>Params</th><th>الدور</th></tr></thead>"
            f"<tbody>{rows}</tbody></table></div></details>")


JS = r"""
const CHARTS = @@CHARTS@@;
function fixAxes(c){ return {
  responsive:true, maintainAspectRatio:false, animation:{duration:400},
  interaction:{mode:'index',intersect:false},
  plugins:{legend:{display:false},tooltip:{rtl:true,textDirection:'ltr'}},
  scales:{
    x:{title:{display:true,text:'الخطوة',color:'#8ea2c0'},ticks:{color:'#8ea2c0',maxTicksLimit:8},grid:{color:'rgba(142,162,192,.10)'}},
    y:{title:{display:true,text:c.unit,color:'#8ea2c0'},ticks:{color:'#8ea2c0'},grid:{color:'rgba(142,162,192,.10)'}}
  }}; }
CHARTS.forEach(c => {
  const ctx = document.getElementById(c.id).getContext('2d');
  const g = ctx.createLinearGradient(0,0,0,220);
  g.addColorStop(0, c.color + '55'); g.addColorStop(1, c.color + '00');
  new Chart(ctx, {type:'line', data:{datasets:[{label:c.title, data:c.points.map(p=>({x:p.x,y:p.y})),
    borderColor:c.color, backgroundColor:g, fill:true, borderWidth:2, tension:.3,
    pointRadius:0, pointHoverRadius:4, spanGaps:true}]}, options:fixAxes(c)});
});
document.getElementById('theme').onclick = () => {
  document.body.classList.toggle('light');
  try { localStorage.setItem('mm-theme', document.body.classList.contains('light')?'light':'dark'); } catch(e) {}
};
try { if (localStorage.getItem('mm-theme') === 'light') document.body.classList.add('light'); } catch(e) {}
const AUTO = @@AUTO@@;
if (AUTO > 0) setTimeout(() => location.reload(), AUTO);
"""


def build_html(rows, title, auto_refresh_ms=0, net=None, net_error=None):
    spec = model_spec(rows)
    last = rows[-1] if rows else {}
    num_layers = int(last.get("num_layers") or (24 if spec is QWEN_SPEC else 6))
    lora_r = int(last.get("lora_r") or 0) if spec is QWEN_SPEC else 0
    graph_html = network_section(net, net_error)
    charts, chart_cfg = charts_html(rows)
    notice, show = notice_html(rows)
    gen = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    js = JS.replace("@@CHARTS@@", chart_cfg).replace("@@AUTO@@", str(int(auto_refresh_ms)))
    t = html.escape(title)
    return f"""<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{t}</title>
<style>{CSS}</style>
</head>
<body>
<header class="top">
  <div class="brand"><div class="logo">MM</div><span>{t}</span></div>
  <div class="btns">
    <span class="chip"><span class="live"></span>&nbsp;محدَّث: {gen}</span>
    <button class="btn" id="theme" type="button">تبديل السمة</button>
    <button class="btn" onclick="location.reload()" type="button">تحديث</button>
  </div>
</header>

<main class="wrap">
  <section class="hero">
    <div>
      <h1>تدريب {html.escape(spec['name'])} — LoRA على FP16</h1>
      <p>المصدر: telemetry.jsonl · {len(rows)} سجل · وضع العرض: آخر قيمة صالحة مع مؤشر التغيّر</p>
    </div>
    <div class="chips">
      <span class="chip">الخطوة <b>{html.escape(str(last.get('step','—')))}</b></span>
      <span class="chip">الطبقات <b>{num_layers}</b></span>
      <span class="chip">LoRA r <b>{lora_r or '—'}</b></span>
      <span class="chip">الجهاز <b>{html.escape(str(last.get('device','—')))}</b></span>
    </div>
  </section>

  <div class="notice{' show' if show else ''}" role="alert">{notice}</div>

  <section class="kpis">{kpi_cards(rows)}</section>

  <section class="panel">
    <div class="ph"><h2>منحنيات التدريب</h2><small>الخط المتقطع يعني فجوة في الخطوات المتخطاة</small></div>
    <div class="charts">{charts}</div>
  </section>

  <section class="panel">
    <div class="ph"><h2>الشبكة العصبية (أوزان حقيقية)</h2>
      <div class="legend">
        <span><i style="background:#22d3ee"></i>نورون قوي</span>
        <span><i style="background:#3b0764"></i>نورون ضعيف</span>
        <span><i style="background:#f59e0b"></i>طبقة مكدّسة ★</span>
      </div>
    </div>
    {graph_html}
  </section>

  <section class="panel">
    <div class="ph"><h2>آخر السجلات</h2><small>الصفوف المتخطاة مظللة</small></div>
    <div class="tw">{logs_html(rows)}</div>
  </section>

  <div class="foot">MyModel Dashboard · يُولَّد من telemetry.jsonl</div>
</main>
<script src="{CHART_JS_URL}"></script>
<script>{js}</script>
</body>
</html>
"""


def main(argv=None):
    p = argparse.ArgumentParser(description="لوحة مراقبة تدريب MyModel")
    p.add_argument("--checkpoint", default=None, help="model.safetensors الأساسي لرسم الأوزان الحقيقية")
    p.add_argument("--k", type=int, default=14, help="عدد العصبونات المعروضة في كل عمود")
    p.add_argument("--max-layers", type=int, default=6, help="أقصى عدد طبقات معروضة (الكدسات تُعرض دائماً)")
    p.add_argument("--stacks", type=int, default=None, help="عدد الطبقات المكدّسة (افتراضي: من telemetry)")
    p.add_argument("--adapter", default=None, help="lora_adapter.safetensors لقراءة قيم BrainFilter الحقيقية")
    p.add_argument("--in", dest="inp", default="runs/telemetry.jsonl", help="ملف telemetry.jsonl")
    p.add_argument("--out", default="runs/dashboard.html", help="ملف HTML المخرج")
    p.add_argument("--title", default="لوحة مراقبة MyModel", help="عنوان اللوحة")
    p.add_argument("--refresh", type=int, default=0, help="تحديث تلقائي كل X مللي ثانية (0 = إيقاف)")
    a = p.parse_args(argv)
    rows = read_telemetry(a.inp)
    stacks = a.stacks
    if stacks is None:
        stacks = int(next((r.get("stack_count") for r in reversed(rows) if r.get("stack_count") is not None), 0) or 0)
    net, net_error = None, None
    if a.checkpoint:
        if Path(a.checkpoint).exists():
            try:
                net = load_network(a.checkpoint, k=a.k, max_layers=a.max_layers, stacks=stacks,
                                   adapter=a.adapter)
            except Exception as e:  # keep the dashboard usable even if the file is unreadable
                net_error = str(e)
        else:
            net_error = f"الملف غير موجود: {a.checkpoint}"
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build_html(rows, a.title, a.refresh, net=net, net_error=net_error), encoding="utf-8")
    steps = sum(1 for r in rows if r.get("step") is not None)
    print(f"تم توليد اللوحة: {out} (سجلات: {len(rows)}, خطوات: {steps})")


if __name__ == "__main__":
    main()

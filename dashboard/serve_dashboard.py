#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
dashboard/serve_dashboard.py
=========================
Live MyModel dashboard + Canvas neural network viewer with auto-refresh and optional ngrok tunnel.

Usage:
  python dashboard/serve_dashboard.py \
    --telemetry runs/train/telemetry.jsonl \
    --checkpoint models/base/model.safetensors \
    --port 8080 --ngrok --refresh 5

Port handling:
  * The socket is bound with SO_REUSEADDR so a quick restart does not fail on TIME_WAIT.
  * If the requested port is busy, the server reports it and
    tries the next free ports (up to --port-span). Pass --no-port-fallback to fail instead.
  * The port that was actually bound is printed, and ngrok tunnels that port.

Telemetry safety:
  * Lines are parsed with NaN/Infinity mapped to null, so the browser always receives valid JSON.
  * Responses are sent with Cache-Control: no-store.
"""

from __future__ import annotations

import argparse
import errno
import http.server
import json
import math
import os
import socket
import socketserver
import subprocess
import sys
from pathlib import Path

LIVE_PAGE = r"""<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MyModel — لوحة التدريب الحية</title>
<style>
  :root{
    --bg:#06080f; --card:rgba(14,20,34,0.82); --bd:rgba(148,163,184,0.14);
    --bd-hover:rgba(76,201,255,0.35); --fg:#eef2f7; --mut:#8da0b8;
    --c1:#38bdf8; --c2:#fb923c; --ok:#34d399; --warn:#f59e0b; --err:#f87171;
    --mono:ui-monospace,SFMono-Regular,Menlo,Monaco,Consolas,monospace;
  }
  *{box-sizing:border-box}
  body{margin:0;color:var(--fg);font:14px/1.6 system-ui,-apple-system,"Segoe UI",Tahoma,sans-serif;
    background:radial-gradient(900px 420px at 85% -10%,rgba(56,189,248,.10),transparent 60%),
      radial-gradient(700px 380px at 10% 0%,rgba(251,146,60,.08),transparent 55%),
      linear-gradient(180deg,var(--bg),#04060b);min-height:100vh;padding:18px}
  .wrap{max-width:1360px;margin:0 auto}
  .top{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:12px;margin-bottom:14px;
    padding:14px 18px;background:var(--card);border:1px solid var(--bd);border-radius:16px}
  .brand{display:flex;align-items:center;gap:12px}
  .logo{width:38px;height:38px;border-radius:11px;background:linear-gradient(135deg,#0ea5e9,#6366f1);
    display:grid;place-items:center;font-weight:800;font-family:var(--mono);color:#fff;box-shadow:0 6px 20px rgba(14,165,233,.28)}
  h1{margin:0;font-size:17px;font-weight:700}
  .sub{font-size:12px;color:var(--mut)}
  .actions{display:flex;flex-wrap:wrap;align-items:center;gap:8px}
  .btn{background:rgba(255,255,255,.04);color:var(--fg);border:1px solid var(--bd);border-radius:10px;
    padding:6px 12px;font-weight:600;font-size:12px;cursor:pointer;text-decoration:none;display:inline-flex;align-items:center;gap:6px;transition:.15s}
  .btn:hover{border-color:var(--bd-hover);background:rgba(56,189,248,.08)}
  .btn:focus-visible{outline:2px solid var(--c1);outline-offset:2px}
  .badge{display:inline-flex;align-items:center;gap:8px;padding:6px 12px;border-radius:999px;font-size:12px;font-weight:600;
    background:rgba(52,211,153,.10);color:var(--ok);border:1px solid rgba(52,211,153,.28)}
  .badge.warn{background:rgba(245,158,11,.12);color:var(--warn);border-color:rgba(245,158,11,.3)}
  .badge.err{background:rgba(248,113,113,.12);color:var(--err);border-color:rgba(248,113,113,.3)}
  .badge.mut{background:rgba(148,163,184,.10);color:var(--mut);border-color:var(--bd)}
  .dot{width:8px;height:8px;border-radius:50%;background:currentColor;box-shadow:0 0 10px currentColor}
  .badge:not(.mut):not(.warn):not(.err) .dot{animation:pulse 1.8s infinite}
  @keyframes pulse{0%,100%{opacity:1}50%{opacity:.4}}
  .notice{display:none;margin-bottom:14px;padding:10px 14px;border-radius:12px;font-size:13px;
    background:rgba(245,158,11,.12);border:1px solid rgba(245,158,11,.35);color:#fcd34d}
  .notice.show{display:block}
  .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;margin-bottom:16px}
  .card{background:var(--card);border:1px solid var(--bd);border-radius:14px;padding:14px 16px;position:relative;overflow:hidden}
  .card::before{content:"";position:absolute;inset:0 0 auto 0;height:2px;background:var(--accent,transparent)}
  .lbl{color:var(--mut);font-size:12px;display:flex;justify-content:space-between;align-items:center;gap:6px}
  .val{font:700 22px/1.35 var(--mono);margin-top:6px;direction:ltr;text-align:right;letter-spacing:-.02em}
  .val.sm{font-size:15px;padding-top:5px}
  .stale{font-size:11px;color:var(--warn);margin-top:2px;min-height:16px}
  .delta{font:600 11px/1 var(--mono);padding:3px 6px;border-radius:6px;direction:ltr;white-space:nowrap}
  .delta.good{background:rgba(52,211,153,.12);color:var(--ok)}
  .delta.bad{background:rgba(248,113,113,.12);color:var(--err)}
  .delta.flat{background:rgba(148,163,184,.10);color:var(--mut)}
  .panel{background:var(--card);border:1px solid var(--bd);border-radius:16px;padding:16px;margin-bottom:16px}
  .panel-head{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:10px;margin-bottom:12px}
  .panel h2{margin:0;font-size:15px;font-weight:700}
  .legend{display:flex;gap:14px;font-size:12px;color:var(--mut)}
  .legend span{display:inline-flex;align-items:center;gap:6px}
  .sw{width:10px;height:10px;border-radius:3px;display:inline-block}
  svg{width:100%;height:260px;display:block;direction:ltr}
  .frame-wrap{border:1px solid var(--bd);border-radius:12px;overflow:hidden;background:#04060b}
  .frame-wrap:fullscreen{border-radius:0;border:0}
  iframe{width:100%;height:700px;border:0;display:block;background:#04060b}
  .frame-wrap:fullscreen iframe{height:100vh}
  .foot{display:flex;flex-wrap:wrap;justify-content:space-between;gap:8px;color:var(--mut);font-size:12px;padding:4px 4px 10px}
</style>
</head>
<body>
<div class="wrap">
  <header class="top">
    <div class="brand">
      <div class="logo">MM</div>
      <div>
        <h1>MyModel — متابعة التدريب والخلايا العصبية</h1>
        <div class="sub"><span id="last-sync">جاري الاتصال...</span></div>
      </div>
    </div>
    <div class="actions">
      <button class="btn" id="toggle-btn" type="button" aria-pressed="false">إيقاف مؤقت</button>
      <button class="btn" id="refresh-btn" type="button">تحديث الآن</button>
      <span class="badge" id="status" role="status" aria-live="polite"><span class="dot"></span><span id="status-txt">متصل • تحديث كل __REFRESH__ث</span></span>
    </div>
  </header>

  <div class="notice" id="notice" role="alert"></div>

  <section class="grid" aria-label="مؤشرات رئيسية">
    <div class="card" style="--accent:linear-gradient(90deg,#6366f1,#38bdf8)">
      <div class="lbl"><span>الخطوة (Step)</span></div>
      <div class="val" id="k-step">-</div>
    </div>
    <div class="card" style="--accent:var(--c1)">
      <div class="lbl"><span>Train Loss</span><span class="delta flat" id="d-train" hidden></span></div>
      <div class="val" id="k-train" style="color:var(--c1)">-</div>
      <div class="stale" id="s-train"></div>
    </div>
    <div class="card" style="--accent:var(--c2)">
      <div class="lbl"><span>Val Loss</span><span class="delta flat" id="d-val" hidden></span></div>
      <div class="val" id="k-val" style="color:var(--c2)">-</div>
      <div class="stale" id="s-val"></div>
    </div>
    <div class="card">
      <div class="lbl"><span>Learning Rate</span></div>
      <div class="val" id="k-lr">-</div>
    </div>
    <div class="card">
      <div class="lbl"><span>Throughput (tok/s)</span></div>
      <div class="val" id="k-tps">-</div>
    </div>
    <div class="card">
      <div class="lbl"><span>Loss Scale</span></div>
      <div class="val" id="k-scale">-</div>
    </div>
    <div class="card">
      <div class="lbl"><span>Device / Dtype</span></div>
      <div class="val sm" id="k-dev">-</div>
    </div>
  </section>

  <section class="panel">
    <div class="panel-head">
      <h2>منحنى الخسارة المباشر (Loss Curve)</h2>
      <div class="legend">
        <span><i class="sw" style="background:var(--c1)"></i>Train Loss</span>
        <span><i class="sw" style="background:var(--c2)"></i>Val Loss</span>
      </div>
    </div>
    <svg id="chart" viewBox="0 0 900 260" preserveAspectRatio="none" role="img" aria-label="منحنى الخسارة"></svg>
  </section>

  <section class="panel">
    <div class="panel-head">
      <h2>الشبكة العصبية الحقيقية (أوزان النموذج)</h2>
      <div class="actions">
        <button class="btn" id="reload-net" type="button">إعادة تحميل الشبكة</button>
        <button class="btn" id="fullscreen-net" type="button">ملء الشاشة</button>
        <a class="btn" href="/network.html" target="_blank" rel="noopener">فتح بصفحة كاملة</a>
      </div>
    </div>
    <div class="frame-wrap" id="net-wrap">
      <iframe id="net-frame" src="/network.html" loading="lazy" title="عرض الشبكة العصبية"></iframe>
    </div>
  </section>

  <footer class="foot">
    <span id="points-info">النقاط المعروضة: 0</span>
    <span>المصدر: /api/telemetry</span>
  </footer>
</div>

<script>
const REFRESH = __REFRESH__ * 1000;
const KEYS = ['train_loss','val_loss','lr','tok_per_s','loss_scale','dtype','device'];
let paused = false;
let lastOkAt = 0;
let timer = null;

const $ = (id) => document.getElementById(id);
const isNum = (v) => typeof v === 'number' && isFinite(v);

// Last valid value per field, scanning from the newest row backwards.
function lastValid(rows){
  const out = {};
  for(const k of KEYS){
    for(let i = rows.length - 1; i >= 0; i--){
      const v = rows[i][k];
      if(v !== null && v !== undefined && (typeof v !== 'number' || isNum(v))){
        out[k] = {value: v, step: rows[i].step ?? null};
        break;
      }
    }
  }
  return out;
}

function deltaText(prev, curr){
  const diff = curr - prev;
  if(Math.abs(diff) < 1e-6) return {cls:'flat', txt:'= 0'};
  return {cls: diff < 0 ? 'good' : 'bad', txt: (diff > 0 ? '▲ +' : '▼ ') + diff.toFixed(4)};
}

function setDelta(id, prev, curr){
  const el = $(id);
  if(!isNum(prev) || !isNum(curr)){ el.hidden = true; return; }
  const d = deltaText(prev, curr);
  el.hidden = false;
  el.className = 'delta ' + d.cls;
  el.textContent = d.txt;
  el.title = 'مقارنةً بالقيمة الصالحة السابقة';
}

function setStatus(mode, text){
  const b = $('status');
  b.className = 'badge' + (mode ? ' ' + mode : '');
  $('status-txt').textContent = text;
}

function plot(rows){
  const svg = $('chart');
  $('points-info').textContent = `النقاط المعروضة: ${rows.length}`;
  const msg = (t) => { svg.innerHTML = `<text x="450" y="135" text-anchor="middle" fill="#8da0b8" font-size="14">${t}</text>`; };
  if(!rows.length){ msg('بانتظار بيانات telemetry.jsonl ...'); return; }
  const tr = rows.map(r => r.train_loss).filter(isNum);
  const va = rows.map(r => r.val_loss).filter(isNum);
  const all = tr.concat(va);
  if(!all.length){ msg('لا توجد قيم loss صالحة بعد'); return; }

  let mn = Math.min(...all), mx = Math.max(...all);
  const pad = (mx - mn) * 0.08 || 0.05;
  mn -= pad; mx += pad;
  const span = (mx - mn) || 1;
  const W = 900, H = 260, PL = 56, PR = 20, PT = 18, PB = 30;
  const cw = W - PL - PR, ch = H - PT - PB;

  let grid = '';
  for(let i = 0; i <= 4; i++){
    const frac = i / 4, y = PT + frac * ch, v = mx - frac * span;
    grid += `<line x1="${PL}" y1="${y.toFixed(1)}" x2="${W-PR}" y2="${y.toFixed(1)}" stroke="rgba(148,163,184,0.12)" stroke-dasharray="${i===4?'':'4 4'}"/>`;
    grid += `<text x="${PL-8}" y="${(y+4).toFixed(1)}" text-anchor="end" fill="#8da0b8" font-size="11" font-family="monospace">${v.toFixed(3)}</text>`;
  }
  const first = rows[0].step ?? 0, last = rows[rows.length-1].step ?? rows.length-1;
  grid += `<text x="${PL}" y="${H-10}" fill="#8da0b8" font-size="11" font-family="monospace">step ${first}</text>`;
  grid += `<text x="${W-PR}" y="${H-10}" text-anchor="end" fill="#8da0b8" font-size="11" font-family="monospace">step ${last}</text>`;

  const series = (key, color, gradId) => {
    const pts = [];
    rows.forEach((r, i) => {
      const v = r[key];
      if(isNum(v)){
        pts.push([PL + (i / Math.max(rows.length - 1, 1)) * cw, PT + (1 - (v - mn) / span) * ch]);
      }
    });
    if(!pts.length) return '';
    const line = pts.map(p => `${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(' ');
    const base = (PT + ch).toFixed(1);
    const area = `M ${pts[0][0].toFixed(1)},${base} L ` + pts.map(p => `${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(' L ') +
                 ` L ${pts[pts.length-1][0].toFixed(1)},${base} Z`;
    const l = pts[pts.length-1];
    return `<path d="${area}" fill="url(#${gradId})"/>
      <polyline fill="none" stroke="${color}" stroke-width="2.4" stroke-linejoin="round" stroke-linecap="round" points="${line}"/>
      <circle cx="${l[0].toFixed(1)}" cy="${l[1].toFixed(1)}" r="4" fill="${color}" stroke="#06080f" stroke-width="2"/>`;
  };

  svg.innerHTML = `
    <defs>
      <linearGradient id="gTrain" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="#38bdf8" stop-opacity="0.22"/><stop offset="100%" stop-color="#38bdf8" stop-opacity="0"/>
      </linearGradient>
      <linearGradient id="gVal" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="#fb923c" stop-opacity="0.18"/><stop offset="100%" stop-color="#fb923c" stop-opacity="0"/>
      </linearGradient>
    </defs>
    ${grid}
    ${series('train_loss','#38bdf8','gTrain')}
    ${series('val_loss','#fb923c','gVal')}`;
}

function render(rows){
  const valid = lastValid(rows);
  const latest = rows.length ? rows[rows.length-1] : null;
  const prevValid = (k) => {
    // the valid value immediately before the one shown
    let seen = false;
    for(let i = rows.length - 1; i >= 0; i--){
      const v = rows[i][k];
      if(!isNum(v)) continue;
      if(seen) return v;
      seen = true;
    }
    return null;
  };

  $('k-step').textContent = latest ? (latest.step ?? '-') : '-';
  const show = (id, key, fmt) => {
    const v = valid[key]?.value;
    $(id).textContent = (v !== undefined && v !== null) ? fmt(v) : '-';
  };
  show('k-train', 'train_loss', v => isNum(v) ? v.toFixed(4) : String(v));
  show('k-val', 'val_loss', v => isNum(v) ? v.toFixed(4) : String(v));
  show('k-lr', 'lr', v => isNum(v) ? v.toExponential(2) : String(v));
  show('k-tps', 'tok_per_s', v => isNum(v) ? v.toFixed(0) : String(v));
  show('k-scale', 'loss_scale', v => String(v));
  $('k-dev').textContent = valid.device || valid.dtype
    ? `${valid.device?.value ?? '-'} (${valid.dtype?.value ?? '-'})` : '-';

  const trainCur = valid.train_loss?.value, valCur = valid.val_loss?.value;
  setDelta('d-train', prevValid('train_loss'), trainCur);
  setDelta('d-val', prevValid('val_loss'), valCur);

  // Staleness notes: which values are older than the newest row.
  const note = (id, key) => {
    const v = valid[key];
    const el = $(id);
    if(!v){ el.textContent = ''; return; }
    el.textContent = (latest && v.step !== latest.step) ? `آخر قيمة صالحة من خطوة ${v.step}` : '';
  };
  note('s-train', 'train_loss');
  note('s-val', 'val_loss');

  const bad = latest && (latest.nonfinite === true || latest.train_loss === null || latest.skipped === true);
  const n = $('notice');
  if(bad){
    n.textContent = latest.skipped
      ? `تم تخطي تحديث الخطوة ${latest.step} (${latest.skip_reason || 'قيمة غير صالحة'}). المعروض هو آخر قيمة صالحة.`
      : `الخطوة ${latest.step} تحتوي قيمة غير صالحة (NaN/Inf). المعروض هو آخر قيمة صالحة.`;
    n.classList.add('show');
  } else {
    n.classList.remove('show');
    n.textContent = '';
  }
  plot(rows);
}

async function tick(){
  try{
    const r = await fetch('/api/telemetry?t=' + Date.now(), {cache:'no-store'});
    if(!r.ok) throw new Error('HTTP ' + r.status);
    const rows = await r.json();
    lastOkAt = Date.now();
    render(rows);
    $('last-sync').textContent = `آخر تحديث: ${new Date().toLocaleTimeString('ar-JO', {hour12:false})}`;
    if(paused) setStatus('warn', 'متوقف مؤقتاً');
    else setStatus('', `متصل • تحديث كل __REFRESH__ث`);
  }catch(e){
    // Keep the last valid values on screen; only the status changes.
    const age = lastOkAt ? Math.round((Date.now() - lastOkAt) / 1000) : null;
    setStatus('err', age === null ? 'انقطع الاتصال' : `انقطع الاتصال منذ ${age}ث`);
    $('last-sync').textContent = `تعذّر جلب /api/telemetry (${e.message})`;
  }
}

function schedule(){
  clearInterval(timer);
  timer = setInterval(() => { if(!paused) tick(); }, REFRESH);
}

$('toggle-btn').onclick = (e) => {
  paused = !paused;
  e.currentTarget.textContent = paused ? 'استئناف التحديث' : 'إيقاف مؤقت';
  e.currentTarget.setAttribute('aria-pressed', String(paused));
  if(paused) setStatus('warn', 'متوقف مؤقتاً'); else tick();
};
$('refresh-btn').onclick = () => tick();
$('reload-net').onclick = () => { $('net-frame').src = '/network.html?t=' + Date.now(); };
$('fullscreen-net').onclick = () => {
  const w = $('net-wrap');
  if(document.fullscreenElement){ document.exitFullscreen(); }
  else if(w.requestFullscreen){ w.requestFullscreen().catch(() => {}); }
};

tick();
schedule();
</script>
</body>
</html>
"""


def _finite_or_none(_const: str):
    # json.loads calls this for the tokens NaN, Infinity and -Infinity.
    return None


def _clean(obj):
    """Replaces any non-finite float that slipped through with None."""
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean(v) for v in obj]
    return obj


def _read_telemetry(path: Path, tail: int = 300) -> list[dict]:
    if not path.exists():
        return []
    rows: list[dict] = []
    try:
        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return []
    for line in lines[-tail:]:
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line, parse_constant=_finite_or_none)
        except json.JSONDecodeError:
            continue  # a partially written line during an active run
        if isinstance(obj, dict):
            rows.append(_clean(obj))
    return rows


def _bind(host: str, port: int, handler, span: int, allow_fallback: bool):
    """Binds a threaded HTTP server with SO_REUSEADDR; falls back to the next free port if asked."""

    class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True
        allow_reuse_address = True  # SO_REUSEADDR before bind()

    last_err: OSError | None = None
    candidates = [port] if not allow_fallback else range(port, port + max(span, 1))
    for p in candidates:
        try:
            return Server((host, p), handler), p
        except OSError as e:
            last_err = e
            if e.errno != errno.EADDRINUSE:
                raise
            print(f"[PORT] {p} is already in use.", file=sys.stderr)
    msg = f"no free port in {port}..{port + span - 1}" if allow_fallback else f"port {port} is already in use"
    hint = ("stop the previous dashboard (or whatever owns the port), or choose another with --port. "
            "On Linux/Kaggle: `fuser -k 8080/tcp`; on Windows: `netstat -ano | findstr :8080`.")
    raise SystemExit(f"[PORT] {msg}. {hint} ({last_err})")


def _start_ngrok(port: int) -> None:
    try:
        from pyngrok import ngrok  # type: ignore
    except ImportError:
        print("[NGROK] pyngrok not installed. Run: pip install pyngrok")
        print(f"[NGROK] Or in another terminal: ngrok http {port}")
        return
    tok = os.environ.get("NGROK_AUTHTOKEN", "").strip()
    if tok:
        try:
            ngrok.set_auth_token(tok)
        except Exception as e:
            # pyngrok refuses to overwrite an existing ngrok.yml token. That is not a failure:
            # the token already configured is used. Any other error is reported, not hidden.
            if "already set" not in str(e):
                print(f"[NGROK] could not set auth token: {e}")
                return
            print("[NGROK] auth token already configured; using it")
    else:
        print("[NGROK] NGROK_AUTHTOKEN is not set; free-tier tunnels may refuse to start.")
    try:
        tunnel = ngrok.connect(port, "http")
    except Exception as e:  # pyngrok raises several exception types
        print(f"[NGROK] could not open a tunnel to port {port}: {e}")
        return
    url = tunnel.public_url
    bar = "=" * 64
    print(bar)
    print(f"[NGROK] PUBLIC URL : {url}")
    print(f"  dashboard        : {url}/")
    print(f"  telemetry JSON   : {url}/api/telemetry")
    print(f"  network view     : {url}/network.html")
    print(bar, flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Live MyModel dashboard + neural network viewer + ngrok")
    p.add_argument("--dir", default="runs", help="Directory to serve")
    p.add_argument("--telemetry", default="runs/train/telemetry.jsonl", help="Path to telemetry.jsonl")
    p.add_argument("--checkpoint", default=None, help="Optional .safetensors/.pt to build network.html")
    p.add_argument("--k", type=int, default=14, help="Top-k neurons per column for network_view.py")
    p.add_argument("--adapter", default=None, help="lora_adapter.safetensors to show BrainFilter blocks")
    p.add_argument("--refresh", type=int, default=5, help="Auto-refresh interval in seconds")
    p.add_argument("--host", default="", help="Bind address ('' = all interfaces, '127.0.0.1' = local only)")
    p.add_argument("--port", type=int, default=8080, help="HTTP port")
    p.add_argument("--port-span", type=int, default=20, help="How many consecutive ports to try on conflict")
    p.add_argument("--no-port-fallback", action="store_true", help="Fail instead of trying another port")
    p.add_argument("--ngrok", action="store_true", help="Open ngrok tunnel (reads NGROK_AUTHTOKEN from env)")
    args = p.parse_args()

    out_dir = Path(args.dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tel_path = Path(args.telemetry)
    net_html = out_dir / "network.html"

    if args.checkpoint and Path(args.checkpoint).exists():
        script = Path(__file__).resolve().parent / "network_view.py"
        print(f"[NETWORK] Generating {net_html} from {args.checkpoint} (k={args.k})...")
        subprocess.run(
            [sys.executable, str(script), args.checkpoint, "--k", str(args.k), "--out", str(net_html)]
            + (["--adapter", args.adapter] if args.adapter and Path(args.adapter).exists() else []),
            check=False,
        )

    page_bytes = LIVE_PAGE.replace("__REFRESH__", str(max(args.refresh, 1))).encode("utf-8")

    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(out_dir), **kw)

        def end_headers(self):
            # Every response (dashboard, API, network.html) must be fresh; tunnels cache otherwise.
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.send_header("Pragma", "no-cache")
            super().end_headers()

        def do_GET(self):
            if self.path == "/" or self.path.startswith("/?"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(page_bytes)))
                self.end_headers()
                self.wfile.write(page_bytes)
                return
            if self.path.startswith("/api/telemetry"):
                payload = json.dumps(_read_telemetry(tel_path), allow_nan=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            super().do_GET()

        def log_message(self, fmt, *a):
            return

    httpd, port = _bind(args.host, args.port, Handler, args.port_span, not args.no_port_fallback)
    if port != args.port:
        print(f"[PORT] using port {port} instead of {args.port}")

    if args.ngrok:
        _start_ngrok(port)

    shown_host = args.host or "127.0.0.1"
    print(f"[SERVER] http://{shown_host}:{port}/ (refresh={args.refresh}s, telemetry={tel_path})", flush=True)
    with httpd:
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\n[SERVER] Stopped.")


if __name__ == "__main__":
    main()
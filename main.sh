#!/usr/bin/env bash
# MyModel / xdpai: one entry point.
#
#   bash main.sh help
#   bash main.sh ask query="what is the acceptance gate?" kb=docs
#   bash main.sh chat kb=docs
#   bash main.sh train-text
#   bash main.sh train-image manifest=data/diffusion/pairs.jsonl
#   bash main.sh dashboard ngrok="YOUR_NGROK_TOKEN"
#   bash main.sh status
#
# Tokens: pass them as key=value (ngrok=, hf=) OR export them once (NGROK_AUTHTOKEN, HF_TOKEN).
# Tokens are never printed. Note: a token typed on the command line is saved in shell history;
# exporting it in the session, or putting it in .secrets.env (git-ignored), avoids that.
set -euo pipefail
cd "$(dirname "$0")"
[ -f "$(dirname "$0")/configs/model.env" ] && . "$(dirname "$0")/configs/model.env"
export PYTHONPATH="$PWD/pipeline:$PWD/xdpai:$PWD/dashboard:$PWD/tools:$PWD/image:$PWD/guard:${PYTHONPATH:-}"

# ---------- defaults (override with key=value) ----------
KB="docs"
MODEL="${MERGED_OUT:-models/active/merged}"
BASE="${BASE:-models/active/base}"
REPO=""
STEPS="10000"
EXPAND="4"
MANIFEST="data/diffusion/pairs.jsonl"
PORT="8080"

# load local secrets file if present (never committed: listed in .gitignore)
if [ -f .secrets.env ]; then set -a; . ./.secrets.env; set +a; fi

die()  { echo "error: $*" >&2; exit 1; }
say()  { echo "== $*"; }

# parse key=value arguments after the command
CMD="${1:-help}"; shift || true
if [ "$CMD" = "brain-run" ]; then exec python3 pipeline/brain_runner.py "$@"; fi
for kv in "$@"; do
  case "$kv" in
    *=*) k="${kv%%=*}"; v="${kv#*=}"; v="${v%\"}"; v="${v#\"}"
         case "$k" in
           ngrok) export NGROK_AUTHTOKEN="$v" ;;
           hf)    export HF_TOKEN="$v" ;;
           repo)  REPO="$v" ;;
           kb)    KB="$v" ;;
           query) QUERY="$v" ;;
           model) MODEL="$v" ;;
           base)  BASE="$v" ;;
           steps) STEPS="$v" ;;
           expand) EXPAND="$v" ;;
           manifest) MANIFEST="$v" ;;
           port)  PORT="$v" ;;
           *) die "unknown option: $k" ;;
         esac ;;
    *) die "expected key=value, got: $kv" ;;
  esac
done

python_ok() { command -v python3 >/dev/null 2>&1 || die "python3 not found"; }

cmd_help() {
  sed -n '2,12p' "$0"
}

cmd_status() {
  say "project"; pwd
  say "gpu"; nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader 2>/dev/null || echo "no GPU visible"
  say "models"; ls -d models/* 2>/dev/null || echo "no models yet"
  say "runs"; ls runs 2>/dev/null || echo "no runs yet"
  say "tokens set"; [ -n "${NGROK_AUTHTOKEN:-}" ] && n=yes || n=no; [ -n "${HF_TOKEN:-}" ] && h=yes || h=no; echo "ngrok: $n  hf: $h"
  if [ -n "${NGROK_AUTHTOKEN:-}" ]; then echo "ngrok: yes (hidden)"; else echo "ngrok: no"; fi
  if [ -n "${HF_TOKEN:-}" ]; then echo "hf: yes (hidden)"; else echo "hf: no"; fi
}

cmd_ask() {
  python_ok
  [ -n "${QUERY:-}" ] || die "usage: bash main.sh ask query=\"your question\" kb=docs"
  python3 xdpai/xdpai.py --kb "$KB" --query "$QUERY"
}

cmd_chat() {
  python_ok
  # uses the trained model when it exists; falls back to retrieval-only otherwise
  if [ -f "$MODEL/model.safetensors" ]; then
    say "chat with model: $MODEL (rate each answer with /good or /bad)"
    python3 xdpai/xdpai.py --kb "$KB" --model "$MODEL" --interactive
  else
    say "no model at $MODEL: retrieval-only mode (rate with /good or /bad)"
    python3 xdpai/xdpai.py --kb "$KB" --interactive
  fi
}

cmd_dashboard() {
  python_ok
  [ -n "${NGROK_AUTHTOKEN:-}" ] && say "ngrok: token set (hidden)" || say "ngrok: no token; local only"
  python3 dashboard/serve_dashboard.py --dir runs --telemetry "${OUT:-runs/active/train}/telemetry.jsonl" \
    --checkpoint "$BASE/model.safetensors" --k 14 --refresh 5 --port "$PORT" \
    ${NGROK_AUTHTOKEN:+--ngrok}
}

cmd_train_text() {
  [ -n "${HF_TOKEN:-}" ] && say "hf: token set (hidden)" || say "hf: no token; no upload"
  MODE=text BASE="$BASE" EXPAND_LAYERS="$EXPAND" MAX_STEPS="$STEPS" \
    TRAIN_BIN="${TRAIN_BIN:-data/chat/train_shard_000.bin}" \
    VAL_BIN="${VAL_BIN:-data/chat/val_tokens.bin}" VAL_JSONL="${VAL_JSONL:-data/chat/val.jsonl}" \
    OUT="${OUT:-runs/active/train}" MERGED_OUT="${MERGED_OUT:-models/active/merged}" \
    HF_REPO="$REPO" bash scripts/train_gpu.sh
}

cmd_train_image() {
  python_ok
  say "validating image manifest (no GPU)"
  python3 image/train_lora.py --manifest "$MANIFEST" --dry-run
  say "starting image LoRA training (requires GPU and Stable Diffusion weights)"
  python3 image/train_lora.py --manifest "$MANIFEST" --steps "${STEPS:-2000}" --out runs/diffusion
}

case "$CMD" in
  help|-h|--help) cmd_help ;;
  status)         cmd_status ;;
  ask)            cmd_ask ;;
  chat)           cmd_chat ;;
  dashboard)      cmd_dashboard ;;
  train-text)     cmd_train_text ;;
  train-image)    cmd_train_image ;;
  *) die "unknown command: $CMD (try: bash main.sh help)" ;;
esac

#!/usr/bin/env bash
# export_gguf.sh: converts the merged model to a small GGUF file for the phone (run on Colab/Linux).
#   bash phone/export_gguf.sh [merged_model_dir]  -> writes phone/xdp-q4.gguf (default from configs/model.env)
set -euo pipefail
cd "$(dirname "$0")/.."
. configs/model.env
SRC="${1:-$MERGED_OUT}"
QUANT="${QUANT:-Q4_K_M}"
LLAMA="${LLAMA_DIR:-/content/llama.cpp}"
OUT="phone/xdp-q4.gguf"
test -f "$SRC/model.safetensors" || { echo "missing $SRC/model.safetensors" >&2; exit 1; }
if [ ! -d "$LLAMA" ]; then git clone --depth 1 https://github.com/ggml-org/llama.cpp "$LLAMA"; fi
python3 -m pip install -q -r "$LLAMA/requirements/requirements-convert_hf_to_gguf.txt"
python3 "$LLAMA/convert_hf_to_gguf.py" "$SRC" --outtype f16 --outfile /tmp/xdp-f16.gguf
cmake -S "$LLAMA" -B "$LLAMA/build" -DGGML_NATIVE=OFF >/dev/null
cmake --build "$LLAMA/build" -j --target llama-quantize >/dev/null
"$LLAMA/build/bin/llama-quantize" /tmp/xdp-f16.gguf "$OUT" "$QUANT"
rm -f /tmp/xdp-f16.gguf
echo "done: $OUT ($(du -h "$OUT" | cut -f1))"

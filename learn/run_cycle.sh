#!/usr/bin/env bash
# run_cycle.sh: one learning cycle, fully automatic.
#   clean rated conversations -> tokenize -> train (pull latest base, gate, publish if PROMOTED)
# Only the gate decides what is published (PUBLISH defaults to gate).
set -euo pipefail
cd "$(dirname "$0")/.."
. configs/model.env
export PYTHONPATH="$PWD/learn:$PWD/xdpai:$PWD/guard:${PYTHONPATH:-}"
MIN_EXAMPLES="${MIN_EXAMPLES:-100}"
TOK="${TOK:-$BASE}"
echo "== 1) clean"
python3 learn/clean_dataset.py
N=$(python3 -c "import json;print(json.load(open('data/learn/report.json'))['train'])")
if [ "$N" -lt "$MIN_EXAMPLES" ]; then
  echo "only $N training examples (need $MIN_EXAMPLES): keep chatting and rating, then run again"; exit 0
fi
echo "== 2) tokenize"
python3 learn/tokenize_learn.py --tokenizer "$TOK" --src data/learn --out data/learn
echo "== 3) train, gate, publish-if-promoted"
MODE=text TRAIN_BIN=data/learn/train_shard_000.bin VAL_BIN=data/learn/val_tokens.bin \
  VAL_JSONL=data/learn/val.jsonl OUT="runs/learn_$(date +%Y%m%d_%H%M)" \
  MERGED_OUT=models/learn-merged PUBLISH="${PUBLISH:-gate}" bash scripts/train_gpu.sh
echo "== done"

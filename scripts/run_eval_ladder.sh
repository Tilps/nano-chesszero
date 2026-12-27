#!/usr/bin/env bash
# Run uncontended (-concurrency 1) 8+0.08 evaluation ladder against full-strength historic 1-core Stockfish 8..15.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

CKPT="${1:?Usage: $0 path/to/final.pt [rounds_per_sf=20] [book=books/uho_eval_2k.pgn]}"
ROUNDS="${2:-20}"
BOOK="${3:-books/uho_eval_2k.pgn}"
PYTHON="${PYTHON:-python3}"

for ver in sf_8 sf_9 sf_10 sf_11 sf_12 sf_13 sf_14 sf_15; do
  SF_BIN="third_party/historic_sf/stockfish_${ver}"
  if [ ! -x "$SF_BIN" ]; then
    echo "[SKIP] $SF_BIN not found (run ./scripts/setup_eval_tools.sh first)"
    continue
  fi
  echo ""
  echo "================ Evaluating vs ${ver^^} (1 core, Hash=64, 8+0.08) ================"
  "$PYTHON" eval_arena.py \
    --weights "$CKPT" \
    --mode tc \
    --tc 8+0.08 \
    --sf-bin "$SF_BIN" \
    --sf-name "${ver^^}_1t" \
    --book "$BOOK" \
    --rounds "$ROUNDS" \
    --concurrency 1 \
    --pst 1.30 \
    --vst 0.70 \
    --pgn-out "eval_logs/$(basename "$(dirname "$CKPT")")_vs_${ver}_${ROUNDS}r.pgn"
done

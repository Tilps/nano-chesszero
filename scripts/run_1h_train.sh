#!/usr/bin/env bash
# Reproduce our ~3494 CCRL 40/15 (~3557 CCRL Blitz) 1-hour from-scratch tabula rasa RL run (Attempt 12).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python3}"
RUN_DIR="${1:-runs/nano_1h}"
THREADS="${THREADS:-$(nproc)}"

make -j all
make data

exec "$PYTHON" train.py \
  --run-dir "$RUN_DIR" \
  --duration 3600 \
  --arch hybrid_6c2a_128 \
  --grow-arch hybrid_6c2a_160 \
  --grow-frac 0.36 \
  --grow-lr-scale 0.90 \
  --tac-aux \
  --opp-aux \
  --max-autotune \
  --fens curations/positions_v2.fen \
  --schedule v7 \
  --cd-start 0.75 \
  --play-noise 1.0 \
  --sp-resign-frac 0.15 \
  --sp-resign-thresh 0.93 \
  --sp-resign-disable-p 0.18 \
  --num-games 2048 \
  --threads "$THREADS" \
  --sample-reuse 1.25 \
  --replay-cap 2000000 \
  --lr-muon 0.025 \
  --lr-adam 0.0025 \
  --wdl-weight 2.0 \
  --td-lambda 0.97 \
  --save-every 900 \
  --seed 1201

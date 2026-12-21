#!/usr/bin/env bash
# Reproduce our 1-hour from-scratch tabula rasa RL champion (Attempt 21: 60.00% / +70 Elo, LOS 96.0% vs 1-core SF11; 31.25% vs 1-core SF12 NNUE; 909M evals, 0 spikes).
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
  --grow-frac 0.34 \
  --grow-lr-scale 0.78 \
  --grad-clip 1.5 \
  --in-c 34 \
  --tac-aux \
  --opp-aux \
  --fut2-aux \
  --tac2-aux \
  --max-autotune \
  --fens curations/positions_v2.fen \
  --schedule v7 \
  --gumbel-m 12 \
  --gumbel-c-scale 0.5 \
  --sp-cpuct 1.5 \
  --play-noise 1.0 \
  --sp-resign-frac 0.15 \
  --sp-resign-thresh 0.90 \
  --sp-resign-disable-p 0.14 \
  --num-games 2048 \
  --threads "$THREADS" \
  --batch-size 1024 \
  --sample-reuse 1.25 \
  --sample-reuse-late 1.50 \
  --reuse-late-frac 0.45 \
  --replay-cap 2000000 \
  --lr-muon 0.025 \
  --wd-muon 0.004 \
  --lr-adam 0.0025 \
  --ema-decay 0.996 \
  --cd-start 0.72 \
  --wdl-weight 2.0 \
  --td-lambda 0.97 \
  --surprise-weight 0.0 \
  --save-every 900 \
  --seed 2101

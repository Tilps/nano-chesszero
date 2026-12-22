#!/usr/bin/env bash
# Reproduce our 2-hour from-scratch tabula rasa RL recipe on lean hybrid_6c2a_128 -> hybrid_6c2a_160
# with W1.1 Raw Dual-Slot Self-Play CUDAGraph + Wave 2.2 pure-rules --fut2-aux --tac2-aux (0% UCI cost).
# Verified 2-hour milestones:
#   - run_2h_4 (+ W0.2a UCI & cpuct_factor=2.0): 50.00% (14-14-12) vs 32-thread SF8 (66-70M NPS),
#     62.50% (+89 Elo, LOS 99.72%) vs 1-core SF11, 42.50% (40.00% W0.2a) vs 1-core SF12 NNUE, 33.75% vs SF13 NNUE.
#   - run_2h_5 (_val + --fut2-aux --tac2-aux): 52.0% H2H over run_2h_4 (100g), 40.00% vs SF12 NNUE, 35.00% vs SF13 NNUE.
#   - run_2h_6 (this exact recipe): 1,838.4M evals (255.8k/s), 0 spikes, 57.50% (+53 Elo, LOS 93.2%) vs 1-core SF11,
#     40.00% vs 1-core SF12 NNUE, 30.00% vs SF13 NNUE, all-time best Top5=84.2% & Jitter=0.1043.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python3}"
RUN_DIR="${1:-runs/nano_2h}"
THREADS="${THREADS:-$(nproc)}"

make -j all
make data

exec "$PYTHON" train.py \
  --run-dir "$RUN_DIR" \
  --duration 7200 \
  --arch hybrid_6c2a_128 \
  --grow-arch hybrid_6c2a_160 \
  --grow-frac 0.16 \
  --grow-lr-scale 0.78 \
  --grad-clip 1.5 \
  --in-c 34 \
  --tac-aux \
  --opp-aux \
  --fut2-aux \
  --tac2-aux \
  --max-autotune \
  --fens curations/positions_v2.fen \
  --schedule v12_2h \
  --gumbel-m 12 \
  --gumbel-c-scale 0.5 \
  --sp-cpuct 1.5 \
  --play-noise 1.0 \
  --sp-resign-frac 0.10 \
  --sp-resign-thresh 0.90 \
  --sp-resign-disable-p 0.14 \
  --num-games 2048 \
  --threads "$THREADS" \
  --batch-size 1024 \
  --sample-reuse 1.25 \
  --sample-reuse-late 1.75 \
  --reuse-late-frac 0.40 \
  --replay-cap 3000000 \
  --window-scale 12.0 \
  --lr-muon 0.025 \
  --wd-muon 0.004 \
  --lr-adam 0.0025 \
  --ema-decay 0.996 \
  --cd-start 0.65 \
  --wdl-weight 2.0 \
  --td-lambda 0.97 \
  --surprise-weight 0.0 \
  --save-every 1800 \
  --seed 2006

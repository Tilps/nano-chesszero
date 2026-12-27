#!/usr/bin/env bash
# Reproduce our 1-hour from-scratch tabula rasa RL champion (Attempt 32:
# hybrid_1c128_4a160_v256, 2.08M params, T3-Safe L2-optimal B=768, v17_1h deep N->96, --st-val-aux --pv2-aux, Polar Express, WSD-sqrt):
#   - 1.579B evals (440.1k/s avg, 516.3k/s peak), 52,060 steps, 508,349 games, 0 spikes, all-time 1h SF13 WDL=0.819 / Q_MSE=0.2951 / ECE=0.012 / Jit=0.1128.
#   - Confirmed wide-book (80g, 0 forfeits): beat Attempt 30 +17.4 +/- 41.7 Elo (52.50%, 14:10 pairs, 0 DD-L, 80g @ 4+0.04);
#     46.88% (-21.7 Elo, 80g) vs 1-core SF12 NNUE; 42.50% (-52.5 Elo, 80g) vs 1-core SF13 NNUE (new 1h records on both!).
#   - (Previous 1h champ Attempt 30 also beat 32-thread SF8 57.92% / 0 DD-L in 120g and crushed 1-core SF11 67.50% in 80g.)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python3}"
RUN_DIR="${1:-runs/nano_1h}"
DURATION="${DURATION:-3600}"
THREADS="${THREADS:-16}"

make -j all
make data

exec "$PYTHON" train.py \
  --run-dir "$RUN_DIR" \
  --duration "$DURATION" \
  --arch hybrid_1c128_4a160_v256 \
  --grow-arch "" \
  --grad-clip 1.5 \
  --in-c 34 \
  --tac-aux \
  --opp-aux \
  --fut2-aux \
  --tac2-aux \
  --st-val-aux \
  --pv2-aux \
  --max-autotune \
  --fens curations/positions_v2.fen \
  --schedule v17_1h \
  --mode 1 \
  --gumbel-m 12 \
  --gumbel-c-scale 0.5 \
  --sp-cpuct 1.5 \
  --play-noise 1.0 \
  --sp-resign-frac 0.15 \
  --sp-resign-thresh 0.90 \
  --sp-resign-disable-p 0.14 \
  --num-games 2400 \
  --sp-infer-batch 768 \
  --sp-interleave \
  --threads "$THREADS" \
  --batch-size 1024 \
  --sample-reuse 1.25 \
  --sample-reuse-late 1.50 \
  --reuse-late-frac 0.45 \
  --replay-cap 2000000 \
  --window-scale 12.0 \
  --opt muon \
  --polar-express \
  --lr-muon 0.025 \
  --wd-muon 0.002 \
  --lr-adam 0.0040 \
  --wd-adam 0.0001 \
  --val-wd 0.01 \
  --lr-sched sqrt \
  --cd-start 0.72 \
  --ema-decay 0.996 \
  --ema-decay-cd 0.9985 \
  --q-blend 0.38 \
  --wdl-weight 2.0 \
  --td-lambda 0.97 \
  --surprise-weight 0.0 \
  --save-every 900 \
  --seed 3201

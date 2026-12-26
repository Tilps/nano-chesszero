#!/usr/bin/env bash
# Reproduce our 1-hour from-scratch tabula rasa RL champion (Attempt 30 / Attempt 31 unified recipe:
# hybrid_1c128_4a160_v256, 2.08M params, T3-Safe L2-optimal B=768, --st-val-aux --pv2-aux, Polar Express, WSD-sqrt):
#   - 1.561B-1.570B evals (436-438k/s avg, 485-497k/s peak), ~55.5k steps, ~533k games, 0 spikes.
#   - Confirmed wide-book (80-120g, 0 forfeits): +122.0 Elo (66.88%, 23:1 pairs) vs Attempt 23;
#     57.92% (+55.5 Elo, LOS 99.77%, 0 DD-L in 120g!) vs 32-thread Stockfish 8 (66-70M NPS);
#     67.50% (+127.0 Elo, 22:1 pairs, 80g) vs 1-core SF11; 46.67% (120g) vs 1-core SF12 NNUE; 41.88% (80g) vs 1-core SF13 NNUE.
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
  --schedule v7 \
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
  --seed 3101

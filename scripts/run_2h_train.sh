#!/usr/bin/env bash
# Reproduce our 2-hour from-scratch tabula rasa RL champion (run_2h_13:
# hybrid_1c128_4a160_v256, 2.08M params, T3-Safe L2-optimal B=768, v14_2h, --st-val-aux --pv2-aux, Polar Express, WSD-sqrt):
#   - 3.198B evals (445.1k/s avg, 506.9k/s peak), 104,411 steps, 858,200 games, 0 spikes, all-time Jitter=0.0943 & Rank=3.08.
#   - Confirmed wide-book (80-120g, 0 forfeits): +48.1 Elo (56.88%, LOS 99.70%) vs run_2h_12 & +117.2..+185 Elo vs run_2h_4;
#     55.42% (+37.8 Elo, LOS 96.13%, 120g; run_2h_12: 58.75% / 0 DD-L in 120g) vs 32-thread Stockfish 8 (66-70M NPS);
#     72.50% (+168.4 Elo, 27:1 pairs, 10 DD-W, 80g) vs 1-core SF11;
#     53.75% (+26.1 Elo, LOS 91.51%, 0 DD-L, 80g) vs 1-core SF12 NNUE;
#     46.25% (120g, only 1 DD-L; run_2h_12: 48.75% / -8.7 Elo in 120g) vs 1-core SF13 NNUE;
#     31.25% (run_2h_12: 35.62%, 80g) vs 1-core SF14 NNUE.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python3}"
RUN_DIR="${1:-runs/nano_2h}"
DURATION="${DURATION:-7200}"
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
  --schedule v14_2h \
  --mode 1 \
  --gumbel-m 12 \
  --gumbel-c-scale 0.5 \
  --sp-cpuct 1.5 \
  --play-noise 1.0 \
  --sp-resign-frac 0.10 \
  --sp-resign-thresh 0.90 \
  --sp-resign-disable-p 0.14 \
  --num-games 2400 \
  --sp-infer-batch 768 \
  --sp-interleave \
  --threads "$THREADS" \
  --batch-size 1024 \
  --sample-reuse 1.25 \
  --sample-reuse-late 1.75 \
  --reuse-late-frac 0.40 \
  --replay-cap 3000000 \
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
  --save-every 1800 \
  --seed 2013

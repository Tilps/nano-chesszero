#!/usr/bin/env bash
# Reproduce our 4-hour from-scratch tabula rasa RL champion (run_4h_1:
# hybrid_1c128_4a192_v256, 2.57M params, 6-head C=192 ffn=384 attention, T3-Safe L2-optimal B=768,
# v18_4h deep N->160, --st-val-aux --pv2-aux, Polar Express, WSD-sqrt, 4M VRAM replay):
#   - 5.564B evals (386.8k/s avg, 440.9k/s peak), 135,548 steps, 1,097,694 games, 0 spikes (max_gn=1.003).
#   - All-time offline records: SF13 Top1=44.3% / Top5=86.7% / NLL*=1.656 / P<1%=4.7% / WDL=0.559 / Jit=0.0972;
#     SF14 Top1=41.6% / NLL*=1.791 / WDL=0.674 / Q_MSE=0.2076 (-11.7% vs run_2h_14) / Jit=0.1034.
#   - Confirmed wide-book (360g, 0 forfeits, 311.3k UCI NPS): crushed 2h champ run_2h_14 +65.9 +/- 29.8 Elo
#     (59.38%, 30-15-35, LOS 100.00%, 16:1 pairs, 0 DD-L, 80g @ 4+0.04); beat 1-core SF13 NNUE 55.62%
#     (+39.3 +/- 35.7 Elo, LOS 98.55%, 14:5 pairs, 0 DD-L, 80g); new all-time record vs 1-core SF14 NNUE
#     43.33% (-46.6 +/- 29.4 Elo, 1 DD-L in 120g); 35.62% (-102.8 Elo, 2 DD-L, 80g) vs 1-core SF15 NNUE.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python3}"
RUN_DIR="${1:-runs/nano_4h}"
DURATION="${DURATION:-14400}"
THREADS="${THREADS:-16}"

make -j all
make data

exec "$PYTHON" train.py \
  --run-dir "$RUN_DIR" \
  --duration "$DURATION" \
  --arch hybrid_1c128_4a192_v256 \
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
  --schedule v18_4h \
  --mode 1 \
  --gumbel-m 12 \
  --gumbel-c-scale 0.5 \
  --sp-cpuct 1.5 \
  --play-noise 1.0 \
  --sp-resign-frac 0.06 \
  --sp-resign-thresh 0.90 \
  --sp-resign-disable-p 0.14 \
  --num-games 2400 \
  --sp-infer-batch 768 \
  --sp-interleave \
  --threads "$THREADS" \
  --batch-size 1024 \
  --sample-reuse 1.25 \
  --sample-reuse-late 1.75 \
  --reuse-late-frac 0.36 \
  --replay-cap 4000000 \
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
  --save-every 3600 \
  --seed 4001

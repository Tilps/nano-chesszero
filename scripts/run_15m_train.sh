#!/usr/bin/env bash
# Reproduce our 15-minute from-scratch tabula rasa RL champion (run_15m_7_lr30:
# hybrid_1c128_3a160_v256, 1.82M params, 3-layer 5-head C=160 attention + val_fc=256, T3-Safe B=768,
# v17_15m N: 16->24->32->48->64, --st4-val-aux --opp3-aux, Polar Express Muon lr=0.030/0.0045, WSD-sqrt):
#   - 407.8M evals (460.6k/s avg, 535k/s peak), 15,428 steps, 159,015 games, 0 spikes; +25% UCI NPS vs 4a160.
#   - Offline SF13 (2,500 pos): Top1=42.1% / Top3=69.9% / NLL*=1.897 / P<1%=8.5% / Q_MSE=0.2786.
#   - Confirmed wide-book (160g @ 8+0.08, 0 forfeits): 48.75% (27W-29L-24D, -8.7 +/- 48.4 Elo, 2 DD-L, 80g)
#     vs full-strength 1-core SF11; 47.50% (27W-31L-22D, -17.4 +/- 52.7 Elo, 80g) vs full-strength 1-core SF10.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python3}"
RUN_DIR="${1:-runs/nano_15m}"
DURATION="${DURATION:-900}"
THREADS="${THREADS:-16}"

make -j all
make data

exec "$PYTHON" train.py \
  --run-dir "$RUN_DIR" \
  --duration "$DURATION" \
  --arch hybrid_1c128_3a160_v256 \
  --grow-arch "" \
  --grad-clip 1.5 \
  --in-c 34 \
  --tac-aux \
  --opp-aux \
  --fut2-aux \
  --tac2-aux \
  --st-val-aux \
  --pv2-aux \
  --st4-val-aux \
  --opp3-aux \
  --max-autotune \
  --fens curations/positions_v2.fen \
  --schedule v17_15m \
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
  --sample-reuse-late 1.50 \
  --reuse-late-frac 0.45 \
  --replay-cap 2000000 \
  --window-scale 12.0 \
  --opt muon \
  --polar-express \
  --lr-muon 0.030 \
  --wd-muon 0.002 \
  --lr-adam 0.0045 \
  --wd-adam 0.0001 \
  --val-wd 0.01 \
  --lr-sched sqrt \
  --cd-start 0.72 \
  --ema-decay 0.995 \
  --ema-decay-cd 0.9975 \
  --q-blend 0.38 \
  --wdl-weight 2.0 \
  --td-lambda 0.97 \
  --surprise-weight 0.0 \
  --save-every 0 \
  --seed 1502

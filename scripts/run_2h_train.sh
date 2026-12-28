#!/usr/bin/env bash
# Reproduce our 2-hour from-scratch tabula rasa RL champion (run_2h_15:
# hybrid_1c128_4a160_v256, 2.08M params, T3-Safe L2-optimal B=768, v18_2h deep N->160, --rel-bias-wd 0.003, --val-dropout 0.15, --st-val-aux --pv2-aux, Polar Express, WSD-sqrt):
#   - 3.296B evals (458.7k/s avg, 537.0k/s peak), 93,262 steps, 790,386 games, 0 spikes; rel_bias norms tamed to [185, 211, 308, 315].
#   - Confirmed wide-book (280g, 0 forfeits): DEFEATED previous 2h champ run_2h_14 55.00% (22-14-44, +34.9 +/- 37.0 Elo, nElo +72.5, LOS 96.89%, 12:5 pairs, 0 DD-L, 80g @ 4+0.04);
#     matched 1-core SF13 NNUE 49.58% (39-40-41, -2.9 +/- 37.4 Elo, 0 DD-L / 3 DD-W in 120g!, 51% value-blind rate & 91.4% end SF_T5);
#     39.38% (-75.0 +/- 41.8 Elo, 80g @ 8+0.08) vs 1-core SF14 NNUE.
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
  --schedule v18_2h \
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
  --rel-bias-wd 0.003 \
  --val-dropout 0.15 \
  --lr-sched sqrt \
  --cd-start 0.72 \
  --ema-decay 0.996 \
  --ema-decay-cd 0.9985 \
  --q-blend 0.38 \
  --wdl-weight 2.0 \
  --td-lambda 0.97 \
  --surprise-weight 0.0 \
  --save-every 1800 \
  --seed 2015

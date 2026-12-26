#!/usr/bin/env bash
# Reproduce our 2-hour from-scratch tabula rasa RL champion (run_2h_14:
# hybrid_1c128_4a160_v256, 2.08M params, T3-Safe L2-optimal B=768, v17_2h deep N->128, --st-val-aux --pv2-aux, Polar Express, WSD-sqrt):
#   - 3.260B evals (453.7k/s avg, 517.1k/s peak), 96,542 steps, 813,166 games, 0 spikes, all-time SF13 NLL1.0=1.884 / NLL*=1.781 / Top1=42.6%.
#   - Confirmed wide-book (80-120g, 0 forfeits): DEFEATED 1-core Stockfish 13 NNUE 53.33% (38-30-52, +23.2 +/- 33.8 Elo, LOS 91.21%, 15:9 pairs, 120g!);
#     51.88% (+13.0 Elo, 80g) vs 1-core SF12 NNUE; 40.00% (-70.4 Elo, 0 DD-L in 80g!, +66.6 Elo over run_2h_13) vs 1-core SF14 NNUE;
#     tied run_2h_13 50.00% (20-20-40, 8:7 pairs, 80g @ 4+0.04) while cutting SF13 middlegame Q_MSE_sf -23.5% (0.0810 -> 0.0620).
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
  --schedule v17_2h \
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
  --seed 2014

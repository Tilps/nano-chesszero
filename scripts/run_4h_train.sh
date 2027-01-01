#!/usr/bin/env bash
# Reproduce our 4-hour from-scratch tabula rasa RL champion (run_4h_7:
# hybrid_1c128_4a256_v256, 3.79M params, 8-head C=256 ffn=512 attention, Triton W8A8 --int8-infer,
# B=640, v18_4h deep N->160, --st-val-aux --pv2-aux, Polar Express, WSD-sqrt, 4M VRAM replay):
#   - 4.659B evals (323.9k/s avg, 364.2k/s peak), 112,920 steps, 907,695 games, 79.0M moves, 0 spikes.
#   - All-time offline SF14 (2,500 pos) & Hard-160 records: Hard160 Hit=33.8% / Q_MSE160=0.0656;
#     SF14 Top1=46.7% / Top5=87.4% / Rank=2.84 / NLL*=1.617 / WDL_NLL=0.596 / Q_MSE=0.2062 / ECE=0.012 / Bias=-0.0005.
#   - Confirmed wide-book (360g + 80g INT8 A/B, 0 forfeits, run UCI with --int8):
#     - Unified Elo (SF12_1t=0.0): +98.9 +/- 14.0 (Games-Only +118.4 +/- 16.5, #1 all-time!).
#     - Beat previous 4h champ run_4h_1 56.25% (+43.7 +/- 45.6 Elo, 26-16-38, LOS 97.17%, 18:9 pairs, 0 DD-L, 80g @ 4+0.04).
#     - Beat 1-core SF13 NNUE 52.50% (+17.4 +/- 37.9 Elo, 25-21-34, 12:8 pairs, 0 DD-L, 80g @ 8+0.08).
#     - Tied all-time record vs 1-core SF14 NNUE 46.67% (-23.2 +/- 35.7 Elo, 28-36-56, 1 DD-L, 120g @ 8+0.08).
#     - New all-time record vs 1-core SF15 NNUE 40.00% (-70.4 +/- 43.3 Elo, 14-30-36, 2 DD-L / 1 DD-W, 80g @ 8+0.08).
#     - W8A8 --int8 UCI crushed BF16 UCI on the same weights +65.9 +/- 41.0 Elo (59.38%, LOS 99.94%, 17:4 pairs, 0 DD-L, 80g).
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
  --arch hybrid_1c128_4a256_v256 \
  --grow-arch "" \
  --grad-clip 1.5 \
  --in-c 34 \
  --tac-aux \
  --opp-aux \
  --fut2-aux \
  --tac2-aux \
  --st-val-aux \
  --pv2-aux \
  --int8-infer \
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
  --sp-infer-batch 640 \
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
  --seed 4007

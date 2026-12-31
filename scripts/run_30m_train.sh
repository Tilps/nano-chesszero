#!/usr/bin/env bash
# Reproduce our 30-minute from-scratch tabula rasa RL champion (run_30m_1_4a160:
# hybrid_1c128_4a160_v256, 2.09M params, 4-layer 5-head C=160 attention + val_fc=256, T3-Safe B=768,
# v17_30m N: 16->24->32->48->64->80, --st4-val-aux --opp3-aux, Polar Express Muon lr=0.028/0.0043, WSD-sqrt):
#   - 768.4M evals (430.4k/s avg, 505k/s peak), 26,701 steps, 271,891 games, 0 spikes.
#   - Offline SF13 (2,500 pos): Top1=42.6% / Top3=72.1% / Top5=85.2% / NLL*=1.821 / WDL=0.794 / Q_MSE=0.2576 / Jit=0.1197.
#   - Confirmed wide-book (200g, 0 forfeits): beat 30m 3a160 +17.4 +/- 53.9 Elo (52.50%, 6:4 pairs, 0 DD-L, 40g @ 4+0.04);
#     crushed full-strength 1-core SF11 58.75% (31W-17L-32D, +61.4 +/- 34.2 Elo, LOS 99.98%, 15:2 pairs, 0 DD-L, 80g @ 8+0.08);
#     scored 38.12% (17W-36L-27D, -84.1 +/- 44.5 Elo, 80g @ 8+0.08) vs full-strength 1-core SF12 NNUE.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python3}"
RUN_DIR="${1:-runs/nano_30m}"
DURATION="${DURATION:-1800}"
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
  --st4-val-aux \
  --opp3-aux \
  --max-autotune \
  --fens curations/positions_v2.fen \
  --schedule v17_30m \
  --mode 1 \
  --gumbel-m 12 \
  --gumbel-c-scale 0.5 \
  --sp-cpuct 1.5 \
  --play-noise 1.0 \
  --sp-resign-frac 0.12 \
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
  --lr-muon 0.028 \
  --wd-muon 0.002 \
  --lr-adam 0.0043 \
  --wd-adam 0.0001 \
  --val-wd 0.01 \
  --lr-sched sqrt \
  --cd-start 0.72 \
  --ema-decay 0.9955 \
  --ema-decay-cd 0.998 \
  --q-blend 0.38 \
  --wdl-weight 2.0 \
  --td-lambda 0.97 \
  --surprise-weight 0.0 \
  --save-every 900 \
  --seed 3001

# nano-chesszero

**How strong of a chess engine can you train from complete scratch in 1 hour — or 2 hours — on a single consumer GPU?**

> [!NOTE]
> **AI Agentic Development:** This project is the result of AI agentic development — its code, experiments, and documentation were not written by human hands.

`nano-chesszero` is a self-contained, high-speed tabula rasa reinforcement learning codebase — a *"NanoGPT for ChessZero RL"* — designed to maximize real chess Elo under strict constrained wall-clock budgets (**1-hour `<= 3,600s` and 2-hour `<= 7,200s` ladder rungs**) on a single workstation (**1× NVIDIA RTX 5090 + 16-core Ryzen 9 9950X3D**).

Starting from random weights with **zero external training data, zero engine labels, zero pre-trained networks, and zero handcrafted evaluation**:
- **1-Hour Rung (`Attempt 19`, `59m 45s`):** Trains a `3.98M`-parameter hybrid Conv+Attention network (`hybrid_6c2a_128 -> hybrid_6c2a_160`) across **356,612 self-play games and 944.1M NN evaluations** and **beats full-strength 1-core Stockfish 11 (`56.25%`, `+44 Elo`, `17W-12L-11D`)**.
- **2-Hour Rung (`run_2h_4`, `1h 59m 45s`):** Trains the same lean `3.98M` network (`196.4k` real UCI NPS) across **454,054 self-play games and 1.826B NN evaluations**, **crushing full-strength 1-core Stockfish 11 (`62.50%`, `+89 Elo`, LOS `99.72%`, zero 0-2 sweeps)**, scoring **`42.50%` (`-53 Elo`) against 1-core Stockfish 12 NNUE**, and **`33.75%` (`-117 Elo`, zero 0-2 sweeps over 40 games) against 1-core Stockfish 13 NNUE**.

*(Note: This RTX 5090 vs. 1-core CPU matchup is not expected to be a representative or equal-hardware comparison, and it is **not calibrated to CCRL standards** — neither the CPU core nor the GPU (nor the time control) is calibrated to CCRL's testing protocol. Historic 1-core Stockfish releases are used purely as a local reference ladder.)*

---

## Strict Constrained-Training Rules

Every official attempt adheres to strict purity rules:
1. **Strict wall-clock limit (`<= 3,600s` for 1h, `<= 7,200s` for 2h):** All self-play generation, training, compilation, BN recalibration, and final checkpoint export happen inside the wall clock from random initialization.
2. **Zero external supervision:** No downloaded networks, no engine-labeled positions, no supervised pre-training, no tablebases, and no handcrafted piece values or classical evaluation heuristics.
3. **Pure rules-of-chess self-play:** Only exact rules of chess (legal move generation, check/mate/repetition/draw rules, rules-only tactical planes) plus strictly **unlabeled** pre-curated starting FENs (`curations/positions_v2.fen.gz`, zero metadata attached, verified `0` overlap with held-out evaluation openings).
4. **Honest uncontended evaluation:** All timed benchmarks run on strictly held-out openings (`8+0.08`, `-concurrency 1` so GPU and 1-core CPU opponents never contend) against **full-strength historic Stockfish releases on 1 core (`Threads=1, Hash=64`)**.

---

## Verified Benchmark Results (1-Hour & 2-Hour Rungs)

### Training Summaries (`runs/attempt_19/final.pt` & `runs/run_2h_4/final.pt`)

| Metric | 1-Hour Champion (`Attempt 19`) | 2-Hour Champion (`run_2h_4`) |
|---|---|---|
| Wall-clock time | **`3,585.77 s`** (`59m 45s`, `< 3,600s`) | **`7,185.86 s`** (`1h 59m 45s`, `< 7,200s`) |
| Architecture | `hybrid_6c2a_128` (`2.58M`) → `Net2WiderNet` (`t=21.6m`) → `hybrid_6c2a_160` (`3.98M`) | `hybrid_6c2a_128` (`2.58M`) → `Net2WiderNet` (`t=19.2m`) → `hybrid_6c2a_160` (`3.98M`) |
| Self-play volume | **`356,612` games** / **`944.1M` NN evals** (`263.3k/s`) | **`454,054` games** / **`1,826.1M` NN evals** (`254.1k/s`) |
| Search schedule | `v7` (`N: 16 -> 24 -> 32 -> 48 -> 64`) | `v12_2h` (`N: 16 -> 24 -> 40 -> 64 -> 96 -> 128`) |
| Optimization | `34,907` steps, `reuse 1.25 -> 1.50`, Muon (`wd=0.004`), **0 spikes** | `48,333` steps, `reuse 1.25 -> 1.75`, Muon (`wd=0.004`), **0 spikes** |
| Native UCI speed (`UCI v9`) | **`196.4k` real middlegame NPS** (`0` forfeits) | **`196.4k` real middlegame NPS** (`0` forfeits) |

### Full-Strength 1-Core Historic Stockfish Ladder (`8+0.08`, `-concurrency 1`, `Threads=1`, `Hash=64`)

All historic Stockfish opponents were compiled directly from official `official-stockfish/Stockfish` release tags (`BMI2`/`AVX2`/`AVX-512` with official embedded NNUE for SF12+) and run at **full strength on 1 Ryzen 9 9950X3D core** (`Hash=64`, zero `UCI_LimitStrength` handicapping), while `nano-chesszero` runs on the **RTX 5090 GPU** (`UCI v9` Raw Dual-Slot `CUDAGraph` + opening time curve). Remember this RTX 5090 vs. 1-core pairing is neither a representative hardware matchup nor calibrated to CCRL standards — historic 1-core Stockfish releases are used purely as a local progress ladder:

#### 2-Hour Rung Champion (`run_2h_4`, `1h 59m 45s` From Scratch)

| Opponent (1 Core, Full Strength) | Games | Score (W-L-D) | Win % | Elo Δ | LOS | Ptnml (0-2) | Forfeits |
|---|---:|---|---:|---:|---:|---|---:|
| **Stockfish 11** (BMI2) | **40** | **`20 - 10 - 10`** | **`62.50%`** | **`+89`** | **`99.72%`** | **`[0, 1, 11, 5, 3]`** (0 sweeps) | `0` |
| **Stockfish 12 NNUE** (`nn-82215d0fd0df`) | **40** | **`9 - 15 - 16`** | **`42.50%`** | **`-53`** | `7.98%` | `[2, 7, 6, 5, 0]` | `0` |
| **Stockfish 13 NNUE** (`nn-62ef826d1a6d`) | **40** | **`4 - 17 - 19`** | **`33.75%`** | **`-117`** | `0.00%` | **`[0, 13, 7, 0, 0]`** (0 sweeps) | `0` |

*Fixed-node H2H confirmation:* `run_2h_4` beats 1-hour champion `Attempt 19` by **`+41 Elo`** at `2,000n` (`23-16-21`, LOS `91.8%`) and **`+98 Elo`** at `10,000n` (`15-4-21`, **LOS `99.96%`**, `PairsRatio 6.00`, zero 0-2 sweeps), and beats prior 2-hour champion `run_2h_3` by **`+49 Elo`** pooled across 100 games (`32-18-50`).

#### 1-Hour Rung Progression (`Attempt 12` → `Attempt 19`, `59m 45s` From Scratch)

| Model (1h) | Opponent (1 Core, Full Strength) | Games | Score (W-L-D) | Win % | Elo Δ | Ptnml (0-2) | Forfeits |
|---|---|---:|---|---:|---:|---|---:|
| **`Attempt 19`** *(New 1h Champ)* | **Stockfish 11** (BMI2) | **40** | **`17 - 12 - 11`** | **`56.25%`** | **`+44`** | **`[1, 2, 9, 7, 1]`** (LOS `89.6%`) | `0` |
| **`Attempt 19`** *(New 1h Champ)* | **Stockfish 12 NNUE** | **40** | `4 - 23 - 13` | `26.25%` | `-179` | `[5, 13, 2, 0, 0]` | `0` |
| `Attempt 12` *(Baseline 1h)* | **Stockfish 8** (BMI2) | 20 | `9 - 6 - 5` | `57.50%` | `+53` | `[0, 2, 4, 3, 1]` | `0` |
| `Attempt 12` *(Baseline 1h)* | **Stockfish 9** (BMI2) | 20 | `7 - 5 - 8` | `55.00%` | `+35` | `[0, 3, 4, 1, 2]` | `0` |
| `Attempt 12` *(Baseline 1h)* | **Stockfish 10** (BMI2) | 20 | `4 - 4 - 12` | `50.00%` | `±0` | `[0, 3, 4, 3, 0]` | `0` |
| `Attempt 12` *(Baseline 1h)* | **Stockfish 11** (60g) | 60 | `12 - 13 - 35` | `49.17%` | `-6` | `[0, 8, 15, 7, 0]` | `0` |

*Ground-truth anchor calibration on this exact hardware (`8+0.08`, 60g, same UHO book):* `Stockfish 12 NNUE (1t)` beat `Stockfish 11 (1t)` **`34-2-24` (`76.67%`, `+207 Elo`, LOS `100.00%`)**, matching the ~`140–220 Elo` SF11→SF12 gap observed across our 1h and 2h models.

---

## Key Technical Breakthroughs

Every major design choice was validated through controlled 3-minute RL ablations, 1-hour runs, and 2-hour runs (see [EXPERIMENT_LEDGER.md](EXPERIMENT_LEDGER.md) for Attempts 1–19, `run_2h_1..4`, and 50+ probes, plus [REVISITABLE_IDEAS.md](REVISITABLE_IDEAS.md) for our confidence-tracked idea log):

1. **The "NanoGPT for ChessZero RL" Fresh-Streaming Law (`+280 Elo`):**
   - Training near 1-epoch (`sample_reuse = 1.25`, gently ramping to `1.50` / `1.75` only after width growth when GPU self-play dominates wall time) on a GPU-resident `2M–3M`-sample KataGo dynamic-window ring buffer eliminates value overfitting and halves 1-ply Bellman jitter.
   - 100%-policy-density Gumbel MCTS (`FPU-EB completedQ`, exact Danihelka `c_scale = 0.50` fix worth `+285 Elo`) with scaling search schedules (`v7` for 1h, `v12_2h` up to `N=128` for 2h) dominates playout-cap randomization under constrained compute budgets.

2. **Goldilocks Moonlight Muon Stabilization ([muon.py](muon.py)):**
   - Moving tiny Squeeze-and-Excitation bottlenecks (`se1/se2`) out of Muon into AdamW, adding `0.005` label smoothing on the tactical auxiliary head, and applying Goldilocks decoupled Muon weight decay (`--wd-muon 0.004`) eliminates the 20–50× trunk weight explosions and gradient spikes seen over 2-hour runs (`1e-4` spiked 15×) without the long-horizon over-regularization of heavy decay (`0.04` cost `-53 Elo` at `10k` nodes). Result: **0 spikes across 48k steps**, bounded weights, and all-time best `WDL_NLL` (`0.679`) and `Q_MSE` (`0.2235`).

3. **Exact Function-Preserving `Net2WiderNet` Mid-Run Width Growth ([net2wider.py](net2wider.py)):**
   - Starts fast on `hybrid_6c2a_128` (`2.58M`, `~300k+ evals/s`), then widens losslessly in **`1.6–3.4s`** to `hybrid_6c2a_160` (`3.98M`, `heads 4->5`, `ffn 256->320`, `pol_d 48->64`, `val_fc_d 128->192`) with exact `sqrt(c_old / c_new)` `RMSNorm` compensation, `0.000` WDL shift, `100%` policy preservation, and full VRAM replay retention.
   - Lean `hybrid_6c2a_160` sits at the RTX 5090 TC Pareto optimum (**`196.4k` real UCI NPS**, `+31.5%` faster than `C=192`).

4. **Zero-Overhead Blackwell Throughput Stack & Raw Dual-Slot `CUDAGraph` `UCI v9`:**
   - **Self-Play (`cpp/mcts_selfplay.cpp`):** 2-bank ping-pong `2,048`-game C++20/OpenMP self-play overlapped with `FusedInferSyncer` Conv+BN fusion + `torch.compile(mode="max-autotune")` CUDA-Graph inference (`~260k–305k evals/s`, 80% of bare-metal RTX 5090 roofline) and calibrated resignation (`|Q| >= 0.90`, `14%` disabled, verified `0.4–0.6%` false-resign rate via telemetry).
   - **Native UCI Engine (`UCI v9`, [uci_engine.py](uci_engine.py), [cpp/uci_mcts.cpp](cpp/uci_mcts.cpp)):** True DAG `LowNode` transposition graph (`6M` nodes / `32M` edges / `4M` TT slots), `1M`-entry Zobrist `NNCache`, universal Mate-in-1 + root Mate-in-2 guard, `depth_alpha=0.35`, **Raw Dual-Slot `torch.cuda.CUDAGraph()` replay** (slashing Python launch overhead `114ms -> 42ms` to reach **`196.4k` real middlegame NPS**), and **default opening time curve** (`0.50 -> 1.00` ramp over moves 1–10 with `log_pace` frozen, verified **`+44 Elo`**, LOS `96.38%`, zero 0-2 sweeps at TC).

5. **Zero-Overhead Telemetry & PGN Blunder Autopsy ([scripts/analyze_games.py](scripts/analyze_games.py)):**
   - Live training telemetry tracks `false_res_pct`, `KL(pi||p)`, `dQ`, `grad_norm(clip%)`, and wall-time split (`sel/gw/bp/tr`); `--telemetry` in `uci_engine.py` reports `fill%`, `coll/b`, `depth`, `reuse%`, `cache%`, and `g/w/s ms`.
   - `scripts/analyze_games.py` runs phase-stratified time/depth/blunder autopsies and raw NN root-cause attribution across evaluation PGNs.

---

## Quick Start

### 1. Prerequisites
- Linux (x86_64) with an NVIDIA GPU (BF16 Tensor Cores; tested on RTX 5090 `sm_120`, works on Ada/Ampere/Hopper/Blackwell)
- `g++` with C++20 and OpenMP support (`g++-12` or newer; `g++-14` auto-detected if present)
- Python 3.10+ with PyTorch (`>= 2.5.0`)

```bash
pip install -r requirements.txt
make -j all
make test
```

### 2. Run a Strict 1-Hour or 2-Hour From-Scratch Training Session
```bash
# 1-hour rung (reproduces Attempt 19: 56.25% / +44 Elo vs 1-core Stockfish 11)
./scripts/run_1h_train.sh runs/my_1h_run

# 2-hour rung (reproduces run_2h_4: 62.50% vs 1-core SF11, 42.50% vs 1-core SF12 NNUE, 33.75% vs 1-core SF13 NNUE)
./scripts/run_2h_train.sh runs/my_2h_run
```
*(Adjust `--num-games`, `--threads`, or `--batch-size` if running on smaller GPUs/CPUs; `curations/positions_v2.fen.gz` is automatically decompressed on first run.)*

### 3. Play Against Your Trained Engine via UCI
`uci_engine.py` is a standard UCI chess engine compatible with Cutechess, Fastchess, Arena, BanksiaGUI, and Nibbler:
```bash
./uci_engine.py --ckpt runs/my_2h_run/final.pt --pst 1.45 --vst 0.90
# Add --telemetry for per-move batch-fill, collision, cache, and GPU timing stats
```

### 4. Benchmark Against Full-Strength 1-Core Historic Stockfish
```bash
# Downloads & builds Fastchess + official Stockfish 8..15 (eval-only)
./scripts/setup_eval_tools.sh

# Place your strictly held-out evaluation book at books/uho_eval_2k.pgn (or pass --book)
./scripts/run_eval_ladder.sh runs/my_2h_run/final.pt 20 books/uho_eval_2k.pgn
```

### 5. Diagnostics & PGN Blunder Autopsy
```bash
# Offline policy/value calibration & 1-ply Bellman jitter across checkpoints
python3 diagnose_models.py \
  --models runs/my_2h_run/ckpt_60m.pt runs/my_2h_run/final.pt \
  --pgns eval_logs/*.pgn

# Phase-stratified time profile & blunder root-cause autopsy
python3 scripts/analyze_games.py \
  --pgns eval_logs/*.pgn \
  --ckpt runs/my_2h_run/final.pt
```

---

## Repository Layout

```text
nano-chesszero/
├── train.py                  # Strict 1h/2h tabula rasa RL trainer with zero-overhead telemetry
├── model.py                  # HybridConvAttnNet, BitboardUnpacker, Lc0 .pb.gz exporter
├── net2wider.py              # Exact RMSNorm-compensated Net2WiderNet width expansion
├── muon.py                   # Shape-grouped batched Newton-Schulz Muon (wd=0.004) + fused AdamW
├── fp8_utils.py              # Optional Blackwell FP8 (torch._scaled_mm) inference module
├── lc0_policy_table.py       # Lc0 1858-move policy lookup tables
├── uci_engine.py             # Native Raw Dual-Slot CUDAGraph DAG MCTS UCI engine (v9)
├── eval_arena.py             # Portable Fastchess evaluation harness
├── diagnose_models.py        # Offline policy/value calibration & Bellman jitter diagnostics
├── cpp/
│   ├── chess.hpp             # Zero-dependency C++20 bitboard chess engine
│   ├── lc0_policy_table.hpp  # C++ 1858-move policy tables
│   ├── mcts_selfplay.cpp     # 2-bank OpenMP Gumbel MCTS self-play library + telemetry
│   ├── uci_mcts.cpp          # DAG PUCT MCTS engine with batch padding, leaf packing & mate solver
│   └── test_chess.cpp        # C++ perft & move-generation test suite
├── curations/
│   ├── generate_fens.py      # Rules-only endgame/middlegame & eval-disjoint opening curator
│   └── positions_v2.fen.gz   # 303,276 strictly unlabeled starting FENs (zero metadata)
├── scripts/
│   ├── run_1h_train.sh       # One-command 1-hour champion reproduction (Attempt 19)
│   ├── run_2h_train.sh       # One-command 2-hour champion reproduction (run_2h_4)
│   ├── setup_eval_tools.sh   # Builds Fastchess + historic Stockfish 8..15 for 1-core eval
│   ├── run_eval_ladder.sh    # Runs uncontended 8+0.08 1-core historic Stockfish ladder
│   └── analyze_games.py      # PGN time-profile & blunder root-cause autopsy tool
├── tests/
│   └── test_pipeline.py      # Self-contained ABI, Conv-BN fusion & Net2WiderNet unit tests
├── EXPERIMENT_LEDGER.md      # Complete research log across Attempts 1–19, run_2h_1..4, 50+ probes
├── REVISITABLE_IDEAS.md      # Confidence-tracked log of revisitable ideas & dead ends
├── Makefile
├── requirements.txt
└── LICENSE                   # GNU General Public License v3.0
```

---

## License & Acknowledgments

This repository is licensed under the **GNU General Public License v3.0 (GPL-3.0)** — see [LICENSE](LICENSE).

- **Leela Chess Zero (Lc0)** (GPL-3.0): 1858-move policy table conventions (`lc0_policy_table.py`, `cpp/lc0_policy_table.hpp`), 112-plane input / WDL / MLH export compatibility, and DAG MCTS / search inspiration.
- **Stockfish** (GPL-3.0): Official historic Stockfish releases used strictly as post-training 1-core evaluation opponents.
- **KataGo / DeepMind Gumbel MuZero / Muon / Moonlight**: Algorithmic foundations for dynamic-window replay, auxiliary targets, Gumbel Sequential Halving, and decoupled-WD Newton-Schulz orthogonalized momentum.
- **UHO / Lichess** (CC0): Unlabeled opening positions (strictly stripped of all metadata and disjoint from evaluation).

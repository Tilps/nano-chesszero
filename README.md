# nano-chesszero

**How strong of a chess engine can you train from complete scratch in 1 hour on a single consumer GPU?**

> [!NOTE]
> **AI Agentic Development:** This project is the result of AI agentic development — its code, experiments, and documentation were not written by human hands.

`nano-chesszero` is a self-contained, high-speed tabula rasa reinforcement learning codebase — a *"NanoGPT for ChessZero RL"* — designed to maximize real chess Elo under a strict **1-hour wall-clock budget (`<= 3,600s`)** on a single workstation (**1× NVIDIA RTX 5090 + 16-core Ryzen 9 9950X3D**).

Starting from random weights with **zero external training data, zero engine labels, zero pre-trained networks, and zero handcrafted evaluation**, `nano-chesszero` trains a `3.98M`-parameter hybrid Conv+Attention neural network (`hybrid_6c2a_128 -> hybrid_6c2a_160`) across **349,073 self-play games and 951.9M neural network evaluations in 59m 45s**. In local ladder testing (**`nano-chesszero` on an RTX 5090 GPU vs. historic Stockfish on 1 Ryzen 9 9950X3D core** at `8+0.08` blitz), the resulting engine plays roughly even with **full-strength Stockfish 11 (1 core)** (roughly anchored near `~3494` CCRL 40/15 / `~3557` CCRL Blitz). *(Note: This RTX 5090 vs. 1-core CPU matchup is not expected to be a representative or equal-hardware comparison, and it is **not calibrated to CCRL standards** — neither the CPU core nor the GPU (nor the time control) is calibrated to CCRL's testing protocol. Historic 1-core Stockfish releases are used purely as a local reference ladder.)*

---

## Strict Constrained-Training Rules

Every official 1-hour attempt adheres to strict purity rules:
1. **Strict 1-hour wall-clock limit (`<= 3,600s`):** All self-play generation, training, compilation, BN recalibration, and final checkpoint export happen inside the 1-hour clock from random initialization.
2. **Zero external supervision:** No downloaded networks, no engine-labeled positions, no supervised pre-training, no tablebases, and no handcrafted piece values or classical evaluation heuristics.
3. **Pure rules-of-chess self-play:** Only exact rules of chess (legal move generation, check/mate/repetition/draw rules, rules-only tactical planes) plus strictly **unlabeled** pre-curated starting FENs (`curations/positions_v2.fen.gz`, zero metadata attached, verified `0` overlap with held-out evaluation openings).
4. **Honest uncontended evaluation:** All timed benchmarks run on strictly held-out openings (`8+0.08`, `-concurrency 1` so GPU and 1-core CPU opponents never contend) against **full-strength historic Stockfish releases on 1 core (`Threads=1, Hash=64`)**.

---

## Verified Benchmark Results (Attempt 12, `59m 45s` From Scratch)

### 1-Hour Training Summary (`runs/attempt_12/final.pt`)
| Metric | Value |
|---|---|
| Wall-clock time | **`3,585.54 s`** (`59m 45s`, strictly `< 3,600s`) |
| Architecture | `hybrid_6c2a_128` (`2.58M`) → exact `Net2WiderNet` at `t=21.6m` (`3.4s`) → `hybrid_6c2a_160` (`3.98M`) |
| Self-play volume | **`349,073` games** / **`26,877,041` moves** / **`951,879,124` NN evals** (`265,477 evals/s`) |
| Optimization | `32,668` near-1-epoch fresh steps (`B=1024`, `sample_reuse=1.25`, batched Muon + AdamW) |
| Native UCI speed (`UCI v7`) | **`172.4k` real middlegame NPS** (`~15.6` avg depth at `8+0.08`, `0` forfeits across 180+ games) |

### Full-Strength 1-Core Historic Stockfish Ladder (`8+0.08`, `-concurrency 1`, `Threads=1`, `Hash=64`)

All historic Stockfish opponents were compiled directly from official `official-stockfish/Stockfish` release tags (`64-bit BMI2/AVX2`) and run at **full strength on 1 Ryzen 9 9950X3D core** (`Hash=64`, zero `UCI_LimitStrength` handicapping), while `nano-chesszero` runs on the **RTX 5090 GPU**. This RTX 5090 vs. 1-core pairing is neither a representative hardware matchup nor calibrated to CCRL standards (neither the CPU core nor the GPU matches CCRL's reference hardware or time-control calibration)—the CCRL columns below are only rough reference anchors for a local progress ladder:

| Opponent (1 Core, Full Strength) | CCRL 40/15 (1CPU) | CCRL Blitz (1CPU) | Games | Score (W-L-D) | Win % | Elo Δ | Implied CCRL 40/15 | Ptnml (0-2) | Forfeits |
|---|---:|---:|---:|---|---:|---:|---:|---|---:|
| **Stockfish 8** (BMI2) | `~3360` | — | 20 | `9 - 6 - 5` | `57.50%` | `+53` | `~3413` | `[0, 2, 4, 3, 1]` | `0` |
| **Stockfish 9** (BMI2) | `~3424` | — | 20 | `7 - 5 - 8` | `55.00%` | `+35` | `~3459` | `[0, 3, 4, 1, 2]` | `0` |
| **Stockfish 10** (BMI2) | `~3446` | `~3509` | 20 | `4 - 4 - 12` | `50.00%` | `±0` | `~3446` | `[0, 3, 4, 3, 0]` | `0` |
| **Stockfish 11** (BMI2, 20g) | `~3500` | `~3563` | 20 | `8 - 5 - 7` | `57.50%` | `+53` | `~3553` | `[0, 0, 8, 1, 1]` | `0` |
| **Stockfish 11** (BMI2, **60g Verification**) | **`~3500`** | **`~3563`** | **60** | **`12 - 13 - 35`** | **`49.17%`** | **`-6`** | **`~3494`** | **`[0, 8, 15, 7, 0]`** | **`0`** |
| **Stockfish 12 NNUE** (`nn-82215d0fd0df`) | `~3544` | `~3656` | 20 | `5 - 7 - 8` | `45.00%` | `-35` | `~3509` | `[0, 2, 8, 0, 0]` | `0` |
| *Reference: Stockfish 19 (`UCI_Elo=3190`)*\* | *(`~3515`)\** | — | 20 | `7 - 2 - 11` | `62.50%` | `+89` | `~3604` | `[0, 1, 4, 4, 1]` | `0` |
| *Reference: Stockfish 19 Full (1t)* | `~3750+` | — | 20 | `0 - 13 - 7` | `17.50%` | `-269` | `~3480+` | `[3, 7, 0, 0, 0]` | `0` |

*\*Note: On this Ryzen 9 9950X3D hardware, `Stockfish 19` with `UCI_LimitStrength=true UCI_Elo=3190` beat full-strength `Stockfish 10` (1t) `8-4-8` (`+70 Elo`), confirming that real 1-core historic Stockfish releases are a much cleaner and more accurate Elo ladder.*

In the 60-game formal verification match against **Stockfish 11** (`avgD = 20.33` plies/move vs our `15.58` plies/move), `nano-chesszero` suffered **zero 0-2 opening-pair sweeps** and **zero time forfeits** (`min_rem = 0.12s`, `<40ms` moves = `0.9%`).

---

## Key Technical Breakthroughs

Every major design choice was validated through controlled 3-minute RL ablations and 1-hour runs (see [EXPERIMENT_LEDGER.md](EXPERIMENT_LEDGER.md) for all 12 official attempts and 40+ probes):

1. **The "NanoGPT for ChessZero RL" Fresh-Streaming Law (`+280 Elo`):**
   - Training near 1-epoch (`sample_reuse = 1.25`) on a GPU-resident `2.0M`-sample KataGo dynamic-window ring buffer completely eliminates value overfitting and halves 1-ply Bellman jitter (`0.260 -> 0.121`) compared to standard high-reuse replay (`reuse = 4–6`).
   - 100%-policy-density Gumbel MCTS (`FPU-EB completedQ`, exact Danihelka `c_scale = 0.50` fix worth `+285 Elo`) with a high-volume search schedule (`v7`: `N = 16 -> 24 -> 32 -> 48 -> 64`) dominates playout-cap randomization in 1-hour compute budgets.

2. **Exact Function-Preserving `Net2WiderNet` Mid-Run Width Growth ([net2wider.py](net2wider.py)):**
   - Small networks (`hybrid_6c2a_128`, `2.58M`) learn rapidly in minutes 0–20 (`~300k+ evals/s`) but hit a value capacity ceiling around minute 30; wider networks (`hybrid_6c2a_160`, `3.98M`) are 30% slower early on.
   - At `t = 21.6m`, `widen_hybrid_model()` zero-pads width from `C=128 -> 160` (`heads 4->5`, `ffn 256->320`, `pol_d 48->64`, `val_fc_d 128->192`) with exact `sqrt(c_old / c_new)` `RMSNorm` compensation and small incoming weights (`std=0.02`), completing in **`3.4s`** with **`0.000` WDL shift**, **`100%` top-1 policy preservation**, **`100%` non-zero step-1 gradients**, and **full `2.0M` replay buffer retention**.

3. **Zero-Overhead Blackwell Throughput Stack (`~300k+` Self-Play Evals/s):**
   - **2-Bank Ping-Pong Async Self-Play (`cpp/mcts_selfplay.cpp`):** Two independent `1,024`-game C++20/OpenMP banks (`2,048` concurrent games) overlap CPU tree selection & backprop with CUDA-Graph GPU inference on a dedicated stream.
   - **In-Place Conv+BN Fusion (`FusedInferSyncer`) + `torch.compile(mode="max-autotune")`:** Eliminates all 13 `BatchNorm2d` kernels during self-play inference with zero accuracy loss (`+20%` throughput).
   - **Shape-Grouped Batched Muon ([muon.py](muon.py)):** Batches identical-shape trunk matrices into single-launch `[K, M, N]` BF16 quintic Newton-Schulz `bmm` calls with zero CPU-GPU syncs (`5×` faster optimizer step).

4. **Calibrated Resignation + Zero-Eval-Cost Auxiliary Heads (`+170 Elo` Stacked):**
   - **Calibrated Resignation (`|Q| >= 0.93` for 5 plies after `t=9m`, `18%` disabled):** Cuts dead-won mop-up plies (`ply 90 -> 76`), boosting unique game volume to `349k/hr` (`+98 Elo` in 3m probe).
   - **Train-Only Auxiliary Heads (`--tac-aux` + `--opp-aux`):** Predicts 16 pure-rules attack/check/pin planes and the opponent's ply `t+1` reply move with `0 ms` inference cost, combined with `303,276` strictly unlabeled starting FENs (`+117 Elo` in 3m probe).

5. **Native C++20 + CUDA-Graph DAG MCTS UCI Engine ([uci_engine.py](uci_engine.py), [cpp/uci_mcts.cpp](cpp/uci_mcts.cpp)):**
   - True DAG `LowNode` transposition graph (`6M` nodes / `32M` edges / `4M` TT slots), `1M`-entry Zobrist `NNCache`, universal pre-GPU Mate-in-1 resolution + root Mate-in-2 blunder guard, forced `nm==1` zero-NN pass-through, `depth_alpha=0.35` sublinear relative-depth backup, OpenMP 4-thread parallel bitboard packing, and `SPRT-B` adaptive time management.
   - Verified **`+35 Elo` stronger per node than upstream `lc0`** at equal `2,000` nodes while running **`~4×` faster** (`172.4k` real NPS; `hybrid_6c2a_160` runs at the exact same NPS as `hybrid_6c2a_128`).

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

### 2. Run a Strict 1-Hour From-Scratch Training Session
```bash
# Reproduces Attempt 12 (~3494 CCRL 40/15 on RTX 5090 + 16-core CPU)
./scripts/run_1h_train.sh runs/my_1h_run
```
*(Adjust `--num-games`, `--threads`, or `--batch-size` if running on smaller GPUs/CPUs; `curations/positions_v2.fen.gz` is automatically decompressed on first run.)*

### 3. Play Against Your Trained Engine via UCI
`uci_engine.py` is a standard UCI chess engine compatible with Cutechess, Fastchess, Arena, BanksiaGUI, and Nibbler:
```bash
./uci_engine.py --ckpt runs/my_1h_run/final.pt --pst 1.45 --vst 0.90
```

### 4. Benchmark Against Full-Strength 1-Core Historic Stockfish
```bash
# Downloads & builds Fastchess + official Stockfish 8, 9, 10, 11, 12 (eval-only)
./scripts/setup_eval_tools.sh

# Place your strictly held-out evaluation book at books/uho_eval_2k.pgn (or pass --book)
./scripts/run_eval_ladder.sh runs/my_1h_run/final.pt 10 books/uho_eval_2k.pgn
```

### 5. Offline Policy & Value Calibration Diagnostics
```bash
python3 diagnose_models.py \
  --models runs/my_1h_run/ckpt_30m.pt runs/my_1h_run/final.pt \
  --pgns eval_logs/*.pgn
```

---

## Repository Layout

```text
nano-chesszero/
├── train.py                  # Strict 1-hour tabula rasa RL trainer
├── model.py                  # HybridConvAttnNet, BitboardUnpacker, Lc0 .pb.gz exporter
├── net2wider.py              # Exact RMSNorm-compensated Net2WiderNet width expansion
├── muon.py                   # Shape-grouped batched Newton-Schulz Muon + fused AdamW
├── fp8_utils.py              # Optional Blackwell FP8 (torch._scaled_mm) inference module
├── lc0_policy_table.py       # Lc0 1858-move policy lookup tables
├── uci_engine.py             # Native CUDA-Graph DAG MCTS UCI chess engine
├── eval_arena.py             # Portable Fastchess evaluation harness
├── diagnose_models.py        # Offline policy/value calibration & Bellman jitter diagnostics
├── cpp/
│   ├── chess.hpp             # Zero-dependency C++20 bitboard chess engine
│   ├── lc0_policy_table.hpp  # C++ 1858-move policy tables
│   ├── mcts_selfplay.cpp     # 2-bank OpenMP Gumbel MCTS self-play library
│   ├── uci_mcts.cpp          # DAG PUCT MCTS engine with OpenMP leaf packing & mate solver
│   └── test_chess.cpp        # C++ perft & move-generation test suite
├── curations/
│   ├── generate_fens.py      # Rules-only endgame/middlegame & eval-disjoint opening curator
│   └── positions_v2.fen.gz   # 303,276 strictly unlabeled starting FENs (zero metadata)
├── scripts/
│   ├── run_1h_train.sh       # One-command 1-hour training reproduction
│   ├── setup_eval_tools.sh   # Builds Fastchess + historic Stockfish 8..12 for 1-core eval
│   └── run_eval_ladder.sh    # Runs uncontended 8+0.08 1-core historic Stockfish ladder
├── tests/
│   └── test_pipeline.py      # Self-contained ABI, Conv-BN fusion & Net2WiderNet unit tests
├── EXPERIMENT_LEDGER.md      # Complete research log across Attempts 1–12 and 40+ probes
├── Makefile
├── requirements.txt
└── LICENSE                   # GNU General Public License v3.0
```

---

## License & Acknowledgments

This repository is licensed under the **GNU General Public License v3.0 (GPL-3.0)** — see [LICENSE](LICENSE).

- **Leela Chess Zero (Lc0)** (GPL-3.0): 1858-move policy table conventions (`lc0_policy_table.py`, `cpp/lc0_policy_table.hpp`), 112-plane input / WDL / MLH export compatibility, and DAG MCTS / search inspiration.
- **Stockfish** (GPL-3.0): Official historic Stockfish releases used strictly as post-training 1-core evaluation opponents.
- **KataGo / DeepMind Gumbel MuZero / Muon**: Algorithmic foundations for dynamic-window replay, auxiliary targets, Gumbel Sequential Halving, and Newton-Schulz orthogonalized momentum.
- **UHO / Lichess** (CC0): Unlabeled opening positions (strictly stripped of all metadata and disjoint from evaluation).

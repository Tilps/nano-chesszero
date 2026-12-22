# nano-chesszero

**How strong of a chess engine can you train from complete scratch in 1 hour — or 2 hours — on a single consumer GPU?**

> [!NOTE]
> **AI Agentic Development:** This project is the result of AI agentic development — its code, experiments, and documentation were not written by human hands.

`nano-chesszero` is a self-contained, high-speed tabula rasa reinforcement learning codebase — a *"NanoGPT for ChessZero RL"* — designed to maximize real chess Elo under strict constrained wall-clock budgets (**1-hour `<= 3,600s` and 2-hour `<= 7,200s` ladder rungs**) on a single workstation (**1× NVIDIA RTX 5090 + 16-core Ryzen 9 9950X3D**).

Starting from random weights with **zero external training data, zero engine labels, zero pre-trained networks, and zero handcrafted evaluation**:
- **1-Hour Rung (`Attempt 23`, `59m 46s`):** Trains our new `2.95M`-parameter bottleneck-conv → wide-attention architecture (**`hybrid_6c128_2a160`**, `C_conv=128` + `Linear(128->160)` bridge into `C_attn=160` & `160` heads, direct from step 0) with Wave 1.1 Raw Dual-Slot Self-Play `CUDAGraph` and Wave 2.2 pure-rules auxiliary heads (`--fut2-aux --tac2-aux`, `0%` UCI cost) across **396,340 self-play games and 1.148B NN evaluations (`320.3k/s` avg, `361.6k/s` late)** — **crushing previous 1h champion `Attempt 21` by `+98.1 Elo` (LOS `99.62%`)**, **setting an all-time record against full-strength 1-core Stockfish 11 (`65.00%`, `+108 Elo`, LOS `99.83%`, `20W-8L-12D`, zero 0-2 sweeps)**, and **scoring `40.00%` (`9W-17L-14D`, zero 0-2 sweeps) against 1-core Stockfish 12 NNUE** (tying all three 2-hour models in half the training time!).
- **2-Hour Rung (`run_2h_4`, `run_2h_5`, & `run_2h_6`, `1h 59m 45s`):** Trains the `3.98–3.99M` `hybrid_6c2a_128 -> 160` network across **up to 454,054 self-play games and 1.838B NN evaluations**, **tying 32-thread Stockfish 8 (`66–70M` NPS, matching AlphaZero's Stockfish 8 search speed!) at `50.00%` (`14W-14L-12D`)** with `W0.2a` UCI + `--cpuct-factor 2.0`, **crushing 1-core Stockfish 11 (`62.50%`, `+89 Elo`, LOS `99.72%`, zero 0-2 sweeps)**, and consistently scoring **`40.00–42.50%` against 1-core Stockfish 12 NNUE** across all three 2h checkpoints (`run_2h_4`: `42.50%` pre-W0.2a / `40.00%` W0.2a; `run_2h_5`: `40.00%`, `52.0%` H2H over `run_2h_4`, and **`35.00%` vs 1-core Stockfish 13 NNUE**; `run_2h_6`: **`1,838.4M` evals at `255.8k/s`**, `57.50%` vs SF11, `40.00%` vs SF12, all-time best `Top5=84.2%`). *(2-hour forward-port of `hybrid_6c128_2a160` is next!)*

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

### Training Summaries (`runs/attempt_23/final.pt`, `runs/run_2h_4/final.pt`, `runs/run_2h_5/final.pt`, & `runs/run_2h_6/final.pt`)

| Metric | 1-Hour Champ (`Attempt 23`) | 2-Hour Champ (`run_2h_4`) | 2-Hour Aux/Val (`run_2h_5`) | 2-Hour Lean+Aux (`run_2h_6`) |
|---|---|---|---|---|
| Wall-clock time | **`3,585.69 s`** (`59m 46s`) | **`7,185.86 s`** (`1h 59m 45s`) | **`7,185.66 s`** (`1h 59m 45s`) | **`7,186.03 s`** (`1h 59m 46s`) |
| Architecture | **`hybrid_6c128_2a160`** (`2.95M` direct) | `6c2a_128` → `160` (`3.98M`) | `6c2a_128_val` → `160_val` (`3.71M`) | `6c2a_128` → `160` (`3.99M`) |
| Self-play volume | **`396,340` g** / **`1,148.3M`** (`320.3k/s`, `362k` late) | **`454,054` g** / **`1,826.1M`** (`254.1k/s`) | **`429,909` g** / **`1,826.6M`** (`254.2k/s`) | **`433,918` g** / **`1,838.4M`** (`255.8k/s`) |
| Search / Aux | `v7` + `--fut2/tac2-aux`, `sp_ovh=6.09%` | `v12_2h` (`N: 16->128`) | `v12_2h` + `--fut2/tac2-aux`, `sp_ovh=3.82%` | `v12_2h` + `--fut2/tac2-aux`, `sp_ovh=3.85%` |
| Optimization | **`40,788` steps**, `wd=0.004`, **0 spikes** | `48,333` steps, `wd=0.004`, **0 spikes** | `47,108` steps, `wd=0.004`, **0 spikes** | `47,525` steps, `wd=0.004`, **0 spikes** |

### Full-Strength Historic Stockfish Ladder (`8+0.08`, `-concurrency 1`)

All historic Stockfish opponents were compiled directly from official `official-stockfish/Stockfish` release tags (`BMI2`/`AVX2`/`AVX-512` with official embedded NNUE for SF12+) and run at **full strength** (`Threads=1, Hash=64` for 1-core anchors; `Threads=32, Hash=1024` for 32-thread SF8 at `66–70M` NPS, zero `UCI_LimitStrength` handicapping), while `nano-chesszero` runs on the **RTX 5090 GPU** (`UCI v9` `W0.2a` + `--cpuct-factor 2.0` + Raw Dual-Slot `CUDAGraph` + opening time curve). Remember this RTX 5090 vs. 1-core pairing is neither a representative hardware matchup nor calibrated to CCRL standards — historic Stockfish releases are used purely as a local progress ladder:

#### 2-Hour Rung Milestones (`run_2h_4`, `run_2h_5`, & `run_2h_6`, `1h 59m 45s` From Scratch)

| Model (2h) | Opponent (Full Strength) | Games | Score (W-L-D) | Win % | Elo Δ | LOS | Ptnml (0-2) | Forfeits |
|---|---|---:|---|---:|---:|---:|---|---:|
| **`run_2h_4`** *(W0.2a+`cf=2.0`)* | **Stockfish 8 (32 Threads, 66–70M NPS)** | **40** | **`14 - 14 - 12`** | **`50.00%`** | **`±0`** | `50.0%` | **`[1, 3, 12, 3, 1]`** | `0` |
| **`run_2h_4`** | **Stockfish 11 (1 Core)** | **40** | **`20 - 10 - 10`** | **`62.50%`** | **`+89`** | **`99.72%`** | **`[0, 1, 11, 5, 3]`** (0 sweeps) | `0` |
| `run_2h_6` *(W0.2a+`cf=2.0`)* | **Stockfish 11 (1 Core)** | **40** | `15 - 9 - 16` | `57.50%` | `+53` | `93.20%` | `[1, 2, 8, 8, 1]` | `0` |
| **`run_2h_4`** | **Stockfish 12 NNUE (1 Core)** | **40** | **`9 - 15 - 16`** | **`42.50%`** | **`-53`** | `7.98%` | `[2, 7, 6, 5, 0]` | `0` |
| `run_2h_6` *(W0.2a+`cf=2.0`)* | **Stockfish 12 NNUE (1 Core)** | **40** | `9 - 17 - 14` | `40.00%` | `-70` | `2.55%` | `[1, 10, 6, 2, 1]` | `0` |
| **`run_2h_5`** *(W0.2a+`cf=2.0`)* | **Stockfish 13 NNUE (1 Core)** | **40** | **`6 - 18 - 16`** | **`35.00%`** | **`-108`** | `0.1%` | `[2, 11, 4, 3, 0]` | `0` |
| `run_2h_4` | **Stockfish 13 NNUE (1 Core)** | **40** | `4 - 17 - 19` | `33.75%` | `-117` | `0.00%` | `[0, 13, 7, 0, 0]` (0 sweeps) | `0` |
| `run_2h_6` *(W0.2a+`cf=2.0`)* | **Stockfish 13 NNUE (1 Core)** | **40** | `5 - 21 - 14` | `30.00%` | `-147` | `0.00%` | `[2, 14, 3, 0, 1]` | `0` |

*Fixed-node H2H confirmation:* `run_2h_5` beat `run_2h_4` across both node budgets (`52.0%` pooled over 100g: `21-19-20` @`2k`, `9-7-24` @`10k`), `run_2h_6` scored `47.5%` pooled over 100g vs `run_2h_4` (`19-21-20` @`2k`, `8-11-21` @`10k`, zero 0-2 sweeps at 10k; `8-20-12` = `35.0%` vs `SF8_32t`), and `run_2h_4` beat 1h `Attempt 19` by **`+98 Elo`** at `10,000n` (`15-4-21`, **LOS `99.96%`**) and prior 2h `run_2h_3` by **`+49 Elo`** over 100g. All three 2h checkpoints (`run_2h_4/5/6`) tie apples-to-apples at `40.00%` vs 1-core `SF12 NNUE` under `W0.2a + cf=2.0`, showing the `3.98M` 2-hour rung is tightly converged.

#### 1-Hour Rung Progression (`Attempt 12` → `Attempt 19` → `Attempt 21` → `Attempt 23`, `59m 46s` From Scratch)

| Model (1h) | Opponent (1 Core, Full Strength) | Games | Score (W-L-D) | Win % | Elo Δ | Ptnml (0-2) | Forfeits |
|---|---|---:|---|---:|---:|---|---:|
| **`Attempt 23`** *(`6c128_2a160` — New 1h Champ)* | **Stockfish 11** (BMI2) | **40** | **`20 - 8 - 12`** | **`65.00%`** | **`+108`** | **`[0, 2, 8, 6, 4]`** (LOS `99.83%`, 0 sweeps) | `0` |
| **`Attempt 23`** *(`6c128_2a160` — New 1h Champ)* | **Stockfish 12 NNUE** | **40** | **`9 - 17 - 14`** | **`40.00%`** | **`-70`** | **`[0, 10, 8, 2, 0]`** (0 sweeps, ties 2h!) | `0` |
| `Attempt 21` *(Prev 1h Champ)* | **Stockfish 11** (BMI2) | **40** | `18 - 10 - 12` | `60.00%` | `+70` | `[1, 2, 8, 6, 3]` (LOS `96.0%`) | `0` |
| `Attempt 21` *(Prev 1h Champ)* | **Stockfish 12 NNUE** | **40** | `4 - 19 - 17` | `31.25%` | `-137` | `[2, 11, 7, 0, 0]` | `0` |
| `Attempt 20` *(`_v2` arch)* | **Stockfish 11** (BMI2) | **40** | `19 - 12 - 9` | `58.75%` | `+61` | `[1, 2, 9, 5, 3]` (LOS `93.9%`) | `0` |
| `Attempt 19` | **Stockfish 11** (BMI2) | **40** | `17 - 12 - 11` | `56.25%` | `+44` | `[1, 2, 9, 7, 1]` (LOS `89.6%`) | `0` |
| `Attempt 19` | **Stockfish 12 NNUE** | **40** | `4 - 23 - 13` | `26.25%` | `-179` | `[5, 13, 2, 0, 0]` | `0` |
| `Attempt 12` *(Baseline 1h)* | **Stockfish 8 / 9 / 10 / 11** | 20–60 | `57.5% / 55.0% / 50.0% / 49.2%` | — | `+53 / +35 / ±0 / -6` | — | `0` |

*1-Hour Champion H2H (`4+0.04`, 40g):* `Attempt 23` beat `Attempt 21` **`16W-5L-19D` (`63.75%`, `+98.1 ± 77.4 Elo`, LOS `99.62%`, `PairsRatio 4.50`, `Ptnml [0,2,9,5,4]`, zero 0-2 sweeps)**, and pooled **`29W-25L-26D` (`52.50%`)** across 80g vs `SF11_1t + SF12_1t` (all-time best middlegame blunder rate `0.80%`, `Q_MSE_sf=0.0905`, and overall `Jitter=0.1022`).

*Ground-truth anchor calibration on this exact hardware (`8+0.08`, 60g, same UHO book):* `Stockfish 12 NNUE (1t)` beat `Stockfish 11 (1t)` **`34-2-24` (`76.67%`, `+207 Elo`, LOS `100.00%`)**, matching the ~`140–220 Elo` SF11→SF12 gap observed across our 1h and 2h models.

---

## Key Technical Breakthroughs

Every major design choice was validated through controlled RL ablations, continuation probes, 1-hour runs, and 2-hour runs (see [EXPERIMENT_LEDGER.md](EXPERIMENT_LEDGER.md) for Attempts 1–23, `run_2h_1..6`, and 70+ probes, plus [REVISITABLE_IDEAS.md](REVISITABLE_IDEAS.md) for our confidence-tracked idea log):

1. **The "NanoGPT for ChessZero RL" Fresh-Streaming Law (`+280 Elo`):**
   - Training near 1-epoch (`sample_reuse = 1.25`, gently ramping to `1.50` / `1.75` only after width growth when GPU self-play dominates wall time) on a GPU-resident `2M–3M`-sample KataGo dynamic-window ring buffer eliminates value overfitting and halves 1-ply Bellman jitter.
   - 100%-policy-density Gumbel MCTS (`FPU-EB completedQ`, exact Danihelka `c_scale = 0.50` fix worth `+285 Elo`) with scaling search schedules (`v7` for 1h, `v12_2h` up to `N=128` for 2h) dominates playout-cap randomization under constrained compute budgets.

2. **Goldilocks Moonlight Muon Stabilization ([muon.py](muon.py)):**
   - Moving tiny Squeeze-and-Excitation bottlenecks (`se1/se2`) out of Muon into AdamW, adding `0.005` label smoothing on the tactical auxiliary head, and applying Goldilocks decoupled Muon weight decay (`--wd-muon 0.004`) eliminates the 20–50× trunk weight explosions and gradient spikes seen over 2-hour runs (`1e-4` spiked 15×) without the long-horizon over-regularization of heavy decay (`0.04` cost `-53 Elo` at `10k` nodes). Result: **0 spikes across 48k steps**, bounded weights, and all-time best `WDL_NLL` (`0.679`) and `Q_MSE` (`0.2235`).

3. **Bottleneck-Conv → Wide-Attention Architecture (`hybrid_6c128_2a160`, `+98 Elo` in 1h!) & Exact `Net2WiderNet` ([model.py](model.py), [net2wider.py](net2wider.py)):**
   - A forensic autopsy of `--grow-mode pad` vs `split` revealed that every `160`-live-conv run overfit value (`+0.04–0.08` `WDL_NLL`) while `pad` accidentally kept `128` live conv channels feeding `160`-wide attention & heads — wasting `17.4%` of FLOPs on zeroed channels.
   - Making that geometry explicit in **`hybrid_6c128_2a160`** (`6×` conv blocks at `C_conv=128` + `Linear(128->160)` bridge into `2×` attention blocks & heads at `C_attn=160`, `2.95M` params, direct from step 0 with zero growth discontinuity) delivered **`+49%` late training throughput (`362k/s`, `1.148B` evals in 1h)**, **4.7× faster GPU UCI wait**, and **`+98.1 Elo` (LOS `99.62%`)** in both 10m probes and full 1-hour `Attempt 23` (`65.0%` vs SF11, `40.0%` vs SF12 NNUE).
   - For multi-stage scaling (e.g., `128 -> 160` or `128 -> hybrid_6c128_2a160`), `net2wider.py` preserves exact function equivalence (`sqrt(c_old / c_new)` `RMSNorm` compensation, `0.000` WDL shift, full VRAM replay retention).

4. **Zero-Overhead Blackwell Throughput Stack, W1.1 Self-Play Raw `CUDAGraph`, & `W0.2a` `UCI v9`:**
   - **Self-Play (`cpp/mcts_selfplay.cpp`, [train.py](train.py)):** Persistent 2-bank ping-pong `2,048`-game C++20/OpenMP self-play (with C++ tail padding, real `r0/r1` repetition planes, exact non-power-of-2 Gumbel halving `12->6->3->2->1`, and proven-terminal EB/M1 fixes) overlapped with `FusedInferSyncer` Conv+BN fusion + **W1.1 Raw Dual-Slot `torch.cuda.CUDAGraph()` replay** (slashing self-play Python overhead `sp_ovh` from **`11.2% -> 3.6%`**, recapturing cleanly after `Net2WiderNet` growth) and fused Blackwell `F.rms_norm`.
   - **Wave 2.2 Pure-Rules Train-Only Auxiliary Heads (`--fut2-aux --tac2-aux`, `0%` UCI cost):** Adds short-horizon `+2`-ply occupancy prediction and 6 pure-rules multi-attacker / hanging-piece bitboard targets (`stm/opp_atk_ge1`, `ge2`, `hanging`), worth **`+107.5 Elo` (LOS `98.5%`)** in isolated 10m probes and propelling `Attempt 21` to `60.00%` vs 1-core SF11 and `0.2268` `Q_MSE` in 1 hour.
   - **Native UCI Engine (`UCI v9` `W0.2a`, [uci_engine.py](uci_engine.py), [cpp/uci_mcts.cpp](cpp/uci_mcts.cpp)):** True DAG `LowNode` transposition graph (`6M` nodes / `32M` edges / `4M` TT slots) with **`6.3ms` bounded compaction**, reused-root M1/M2 guard, `rule50` DAG key fix, **`--cpuct-factor 2.0` default**, `1M`-entry Zobrist `NNCache`, `depth_alpha=0.35`, **Raw Dual-Slot `torch.cuda.CUDAGraph()` replay**, and default opening time curve (`+44 Elo`, LOS `96.38%`). Combined `W0.2a + cpuct_factor=2.0` jumped **`+52.5 Elo`** vs 32-thread Stockfish 8 (`42.5% -> 50.0%`, `0` forfeits). Also includes strictly opt-in, default-OFF research search/TM levers (`--puct-v-scale`, `--tm-smooth`, `--kld-min-gain`, `--prior-damp-beta`, `--fresh-visit-readout`).

5. **Zero-Overhead Telemetry, Pentanomial SPRT, & PGN Blunder Autopsy ([eval_arena.py](eval_arena.py), [scripts/analyze_games.py](scripts/analyze_games.py)):**
   - Live training telemetry tracks `false_res_pct`, `KL(pi||p)`, `dQ`, `grad_norm(clip%)`, and wall-time split (`sel/gw/bp/tr`); `--telemetry` in `uci_engine.py` reports `fill%`, `coll/b`, `depth`, `reuse%`, `cache%`, and `g/w/s ms`; `eval_arena.py` supports pentanomial SPRT (`--sprt`).
   - `scripts/analyze_games.py` runs calibrated (`atan/tan`) phase-stratified time/depth/blunder autopsies and raw NN root-cause attribution across evaluation PGNs.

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
# 1-hour rung (reproduces Attempt 23: hybrid_6c128_2a160, 65.00% / +108 Elo vs 1-core SF11, 40.00% vs 1-core SF12 NNUE)
./scripts/run_1h_train.sh runs/my_1h_run

# 2-hour rung (lean 128->160 + W1.1 Raw CUDAGraph + --fut2-aux --tac2-aux; run_2h_4 tied 32t SF8 at 50.0%)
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
│   ├── run_1h_train.sh       # One-command 1-hour champion reproduction (Attempt 23, hybrid_6c128_2a160)
│   ├── run_2h_train.sh       # One-command 2-hour champion reproduction (run_2h_4/5/6 + Wave 2.2)
│   ├── setup_eval_tools.sh   # Builds Fastchess + historic Stockfish 8..15 for 1-core eval
│   ├── run_eval_ladder.sh    # Runs uncontended 8+0.08 1-core historic Stockfish ladder
│   └── analyze_games.py      # PGN time-profile & blunder root-cause autopsy tool
├── tests/
│   └── test_pipeline.py      # Self-contained ABI, Conv-BN fusion & Net2WiderNet unit tests
├── EXPERIMENT_LEDGER.md      # Complete research log across Attempts 1–23, run_2h_1..6, 70+ probes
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

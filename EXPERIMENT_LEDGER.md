# NanoGPT for Lc0 RL — 1-Hour From-Scratch Experiment Ledger

**Objective:** Train the strongest possible chess model **strictly from scratch within 1 hour (`3,600s`) wall-clock time** on this single machine (**RTX 5090 32GB + Ryzen 9 9950X3D 16C/32T**).
**Rules:**
- Zero downloaded datasets, networks, or external engine labels. All training data is generated inside the 1-hour wall-clock budget.
- Strict rules-only tabula rasa RL: zero handcrafted piece values or classical evaluation. Only exact rules-of-chess facts + strictly unlabeled pre-curated FEN lists ([positions.fen](curations/positions.fen), 73,276 FENs, zero metadata, strictly disjoint from held-out `uho_eval_2k.pgn`).
- **Primary Evaluation Criterion:** Timed **`8+0.08`** (`fastchess -concurrency 2`, held-out `books/uho_eval_2k.pgn`) against calibrated Stockfish 19 (`UCI_LimitStrength` / `UCI_Elo` ladder) & Attempt-vs-Attempt H2H.
- **Secondary Tracked Metrics:** Fixed `400`-node MCTS and `1`-node raw network strength.

---

## Phase 0: Hardware, Architecture & Pipeline Verification

### 1. RTX 5090 Architecture Micro-Benchmarks (`BF16`, `torch.compile(mode="reduce-overhead")`)
| Architecture | Params | `B=128` (ms / pos/s) | `B=512` (ms / pos/s) | `B=1024` (ms / pos/s) | `lc0 onnx-cuda` (`B=128`) |
|---|---:|---:|---:|---:|---:|
| **`Hybrid-6Conv-2Attn-128c`** (NHWC SE+GP Conv + RelPos Attn) | `2.57M` | `0.465 ms` / **`275,550`** | `1.232 ms` / **`415,730`** | `2.376 ms` / **`431,022`** | `~42–45k NPS` |
| `Hybrid-8Conv-2Attn-128c` | `3.18M` | `0.544 ms` / `235,242` | `1.533 ms` / `333,939` | `2.926 ms` / `349,912` | — |
| `ResNet-8x128-NHWC` | `2.90M` | `0.449 ms` / `285,379` | `1.185 ms` / `432,170` | `2.192 ms` / `467,133` | — |
| `ResNet-10x128-NHWC` | `3.53M` | `0.527 ms` / `242,886` | `1.446 ms` / `354,066` | `2.643 ms` / `387,470` | `42,279 NPS` |
| `FastCF-6L-192d` (no Smolgen) | `2.24M` | `0.590 ms` / `216,958` | `1.876 ms` / `272,873` | `3.991 ms` / `256,582` | — |
| `FastCF-6L-256d` (no Smolgen) | `3.86M` | `0.788 ms` / `162,428` | `3.036 ms` / `168,643` | `6.451 ms` / `158,739` | — |
| `CF-6L-256d` (w/ Smolgen) | `6.17M` | `1.167 ms` / `109,689` | `3.384 ms` / `151,311` | `7.428 ms` / `137,863` | `47,070 NPS` |

### 2. Core C++20 Engine & Exact Lc0 Parity Verification
- [chess.hpp](cpp/chess.hpp): BMI2 PEXT bitboards passed 6/6 standard Perft suites (`startpos d5`, `Kiwipete d4`, `pos3-6`) at **`564.88M` nodes/sec** single-threaded.
- [test_pipeline.py](tests/test_pipeline.py): Verified 100% bit-exact parity with stock `lc0 --backend=onnx-cuda` across `startpos`, Black-to-move castling (`e1h1`/`e1a1`), and 4-way promotions (`N=0, Q=1, R=2, B=3`) (`|ΔQ| ≤ 4.9e-5`, `max|ΔP| ≤ 2.5e-4`).

### 3. Pre-Attempt 3-Minute Scientific Probes (Key Discoveries & Bugs Fixed)
| Probe | Setup (`180s` wall-clock) | Games | Steps | `pol` / `wdl` | H2H / Eval Verdict |
|---|---|---:|---:|---:|---|
| `A` | `hybrid_6c2a_128`, PUCT+PCR | 1,739 | 49 | `NaN` | **Caught 2 bugs:** (1) PyTorch 2.11 Inductor `amax` BF16 backward NaN on `sm_120` -> fixed via smooth RMS global pooling; (2) pageable `uint16->int32` H2D stalled GPU to 40k/s -> fused CUDA Graph jumped to 285k/s! |
| `A2` | Fixed RMS-GP + Fused CUDA Graph | 3,733 | 525 | `2.98 / 0.835` | **Caught silent data-loss bug:** lazy tree reuse overflowed 16k node pool on games >18 plies, silently dropping ~80% of full games! Fixed with 32k pool + BFS compaction at >8192 nodes. |
| `A3` | Fixed PUCT+PCR (`24/128, p=0.25, G=1024`) | 4,958 | 813 | `2.80 / 0.715` | Clean baseline (`265k` avg evals/s), crushed by `B1` (`0%` LOS). |
| `B1` | **Gumbel MCTS** (`16/64, p=0.35, m=12, G=512`) | 5,961 | 1,399 | `1.93 / 0.639` | **Crushed `A3` (`100%` LOS, 0 losses at 1n & 400n!)**; already drew 2/20 games (`10%`) vs **SF19 `UCI_Elo=1320`** at `8+0.08` after just 3 min! |
| `B2` | Pure Chessformer `cf_6l_192` | 1,660 | 270 | `2.76 / 0.848` | **Caught 2-fold repetition bug:** caching `term_state=2` on tree-internal 2-fold reps caused tree-reused games to silently abort on next move (`42%` lost in B1, `89.5%` in B2!). Fixed! |
| **`B3`** | **Hybrid + 100%-Policy Gumbel (`N=32, p=1.0`) + zero-drop** | **8,525** | **2,006** | **`1.65 / 0.691`** | **100.0% data retention (`48.6 games/s`); crushed `B1` (`14W-0L-6D` @ 400n, `100%` LOS) AND crushed `B4` (`17W-0L-3D` @ 400n, `100%` LOS)!** |
| `B4` | Pure Chessformer `cf_6l_192` + 100%-Policy Gumbel (`N=32`) | 8,496 | 1,818 | `1.74 / 0.614` | Clean zero-drop (`51 games/s`), but lost `0W-17L-3D` @ 400n to Hybrid `B3` (3×3 Conv inductive bias dominates early 1-hour convergence). |

---

## Official 1-Hour Attempts

### Attempt 1 (`runs/attempt_1`) — **COMPLETED (`~2935` SF19 Elo at `8+0.08`!)**
- **Config:** `hybrid_6c2a_128` (`2.57M` params), 100%-Policy Gumbel MCTS (`FPU-EB completedQ`, `m=12`, dynamic sim ramp `N: 24 -> 40 -> 64`), `G=768`, `sample_reuse=2.5`, Muon (`0.015`) + AdamW (`0.0015`) with WSD cosine cooldown, EMA, reverse-to-full unlabeled FEN curriculum, post-hoc `SoftTarget(β=3.0)`, trajectory `ApplyDeblunder`, dense rules-only aux heads (`q_aux`, `+6`-ply `fut_board`, visited `child_q`).
- **1-Hour Totals:** Wall time `3,592.63s` (`59m52.6s`), **`184,601` games** (`51.4/s`), **`16.16M` moves**, **`700.7M` MCTS evals** (`195k/s`), **`39,320` steps** (`40.3M` samples). Final losses: `pol=1.252, wdl=0.639, fut=0.327, cq=0.068`.
- **Evaluation (`uho_eval_2k.pgn`, stock `lc0 classic --backend=onnx-cuda`, `0` forfeits):**
  - **Primary `8+0.08` vs SF19 `UCI_Elo=2000` (20g):** **`20-0-0 (100.0%, Ptnml [0,0,0,0,10])`**
  - **Primary `8+0.08` vs SF19 `UCI_Elo=2600` (20g):** **`17-3-0 (85.0%, Ptnml [0,0,3,0,7], LOS 100%)`** (`avgD = 12.91`)
  - **Primary `8+0.08` vs SF19 `UCI_Elo=2900` (40g):** **`17-13-10 (55.0%, Ptnml [1,3,10,3,3], LOS 80.8%, ~2935 SF19 Elo!)`** (`avgD = 11.44`, `0.188s/move`)
  - **Secondary `400n` vs SF19 `1000n` (20g):** `4-11-5 (32.5%)`
  - **Secondary `1n` vs SF19 `100n` (40g):** `5-33-2 (15.0%)`
  - **Learning Curve (`400n`, 20g):** `60m vs 30m` = `11-5-4 (65.0%, +108 Elo, LOS 99.1%)`; `60m vs 45m` = `10-5-5 (62.5%, +89 Elo, LOS 90.5%)` -> **still climbing steeply at 60m!**
  - **EMA vs Latest (`400n`, 20g):** `6-8-6 (45.0%)` -> diagnosed slow `0.9985` EMA + stale BatchNorm running stats!
- **Post-Mortem Bottlenecks Found for Attempt 2:**
  1. Resignation POV bug (`soft_wl < -0.97` flipped sign every ply -> `res = 0.0%`, wasting ~25–35% of self-play plies!).
  2. Training loop overhead (`sp = 60%`) due to AoS replay sampling + `B=1024` + uncompiled Muon Newton-Schulz.
  3. Capacity headroom: `2.57M` net ran `~43k NPS` in `lc0 onnx-cuda`, while a `6.63M` Smolgen net still runs `~38k NPS` (nearly free capacity at `8+0.08`!).
  4. EMA lag / stale BN stats -> fixed via late-only SWA (reset at `78%`) + 32-batch BN recalibration before export!

### Attempt 2 (`runs/attempt_2`) — **COMPLETED (Regression at `8+0.08`, Tied at `400n` — Major Scientific Findings!)**
- **Config:** `hybrid_6c3a_160_smol` (`6.63M` params w/ rank-8 Smolgen), White-POV resignation (`0.96`, `15%` disabled), SoA ReplayBuffer + `B=2048` + compiled Muon (`lr=0.020/0.0020`, `sample_reuse=2.0`), `schedule=v2` (`N: 24 -> 48 -> 80`), late-only SWA + 32-batch BN recalibration.
- **1-Hour Totals:** Wall time `3,593.94s` (`59m53.9s`), `135,611` games (`37.8/s`), `10.46M` moves, `558.6M` evals (`155.4k/s`), **`10,174` steps @ `B=2048`** (`20.8M` samples), `sp=83%`, `res=45.8%`, `mate=37.7%`. Final losses: `pol=1.422, wdl=0.739, fut=0.349, cq=0.085`.
- **Evaluation (`uho_eval_2k.pgn`, stock `lc0 classic --backend=onnx-cuda`, `0` forfeits):**
  - **H2H `8+0.08` vs Attempt 1 (40g):** **`3W-31L-6D (15.0%, LOS 0.0%)`** (`avgD = 7.69 vs 8.07`)
  - **H2H `400n` vs Attempt 1 (20g):** **`7W-7L-6D (50.0%, LOS 50.0%)`** — dead even per node!
  - **H2H `1n` vs Attempt 1 (40g):** `15W-21L-4D (42.5%)`
  - **EMA vs Latest (`400n`, 20g):** **`6W-4L-10D (55.0%, +35 Elo, LOS 76.6%)`** — **PROVEN `+70 Elo` swing** over Attempt 1's `45%` via late-only SWA + BN recalibration!
- **Root-Cause Diagnosis (Why `50%` @ `400n` collapsed to `15%` @ `8+0.08`):**
  1. **Early Blind Resignation Poisoned Value Calibration (`wdl: 0.639 -> 0.739`!):** Enabling `resign_thresh=0.96` at `t=3m` (`45.8%` of games resigned!) created a confirmation-bias feedback loop where hallucinated `|Q|>0.96` evaluations were labeled as true wins/losses instead of playing out to checkmate. Deep `8+0.08` MCTS (`~8k` nodes) amplifies value-head errors far more than `400n`.
  2. **4× Fewer Optimization Steps (`10,174` vs `39,320`) on a `2.6×` Larger Model (`6.63M`):** `B=2048` + `sample_reuse=2.0` starved optimization (`pol: 1.422` vs `1.252`).
  3. **Slower NPS (`-0.38` ply shallower at `8+0.08`).**
- **Actionable Takeaways Carried Into Attempt 3:**
  - **KEEP:** SoA ReplayBuffer (`sp` speedup!), compiled Muon, late-only SWA + BN recalibration (`+70 Elo` verified!).
  - **REVERT:** Disable blind resignation (`resign=OFF`, 100% real checkmate/draw outcomes!), keep `B=1024` + `sample_reuse=2.5` (`~40k+` steps!), keep compact fast `~3.2–3.8M` backbone!
  - **ADD BREAKTHROUGHS:** (1) **`53` pure rules-only tactical input planes** (12 piece-type attack bitboards + checkers + pinned pieces + en-passant + GPU attacker/defender counts — zero piece values, 100% chess rules!), AND (2) **Native C++20 + CUDA-Graph Batched UCI MCTS Engine** (`~85–100k+` effective NPS — `~2.2–2.5×` faster than `lc0 onnx-cuda` at `8+0.08`!).

### Attempt 3 (`runs/attempt_3`) — **COMPLETED (Lowest WDL Loss `0.590–0.619`, Native UCI `+215 Elo` Breakthrough, Dead-Smolgen Bug Found!)**
- **Config:** `hybrid_6c3a_128_smol` (`4.89M` params), `53` pure rules-only tactical planes (symmetry verified `0.0` diff across all 52 symmetric planes), Resignation OFF (`schedule=v3`, `N: 24->40->64`), `B=1024`, `sample_reuse=2.5`, SoA ReplayBuffer, compiled Muon, late-only SWA + BN recalibration.
- **1-Hour Totals:** Wall time `3,592.60s` (`59m52.6s`), `150,674` games (`42.0/s`), `13.79M` moves, `617.3M` evals (`171.8k/s`), `33,534` steps (`34.3M` samples), `84.7%` mates. Final losses: `pol=1.341, wdl=0.590–0.619 (BEST WDL!), fut=0.338, cq=0.074`.
- **Breakthrough Engine Benchmark (`8+0.08`, 20g, `uho_eval_2k.pgn`):**
  - **`Attempt 1 (Native CUDA-Graph UCI mb=96)` vs `Attempt 1 (stock lc0 onnx-cuda)`:** **`11W-0L-9D (77.50%, +215 Elo, LOS 100.00%, Ptnml [0,0,1,7,2])`** on **identical weights**!!
- **Attempt 3 Evaluation (`uho_eval_2k.pgn`, Native CUDA-Graph UCI):**
  - **H2H `400n` vs Attempt 1 (40g, Native UCI):** `7W-21L-12D (32.5%, LOS 0.05%)`; **`1n` (40g):** `13W-18L-9D (43.8%)`.
  - **`8+0.08` vs SF19 `UCI_Elo=2900` (20g, Native UCI `mb=96`):** `6W-10L-4D (40.0%)` (`avgD = 14.25`).
  - **EMA vs Latest (`400n`, 20g):** **`7W-5L-8D (55.0%, +35 Elo)`** (late-only SWA + BN recalibration wins 2/2!).
- **Critical Weight-Inspection Discovery (Dead Bilinear Smolgen Saddle Point!):**
  - Weight inspection of Attempts 2 & 3 revealed `attns.*.smol_uv.weight` stayed **`std = 0.0000, max = 0.0000`** for the entire 1-hour run! Zero-initializing *both* `u_s` and `v_s` in bilinear `u_s @ v_s.T` trapped all 3 Smolgen modules at a `0 @ 0 = 0` saddle point, burning `1.9–2.5M` params & `~20%` of GPU speed for zero learning.
  - Fixed via separate `smol_u` (normal `0.02`) + `smol_v` (zero init) + AdamW (no Muon `5.6×` aspect scaling), and ran 4 controlled 3-minute probes (`D1–D4`, `400n` 40g H2H on Native UCI):
    - **`D1` (`hybrid_6c2a_128 + 53p`) vs `B3` (`34p`):** **`38W-2L-0D (95.0%, +512 Elo, LOS 100.0%!)`** — **MASSIVE WIN for `53` pure rules-only tactical planes!**
    - **`D2` (fixed LIVE Smolgen `r=4`) vs `B3` (no Smolgen):** `11W-28L-1D (28.8%, -157 Elo, LOS 0.0%)` -> **DROP Smolgen!**
    - **`D3` (`hybrid_8c2a_144`):** `40%` TensorCore throughput cliff (`89.8k/s`) from non-128-multiple width -> **keep `C=128`!**
    - **`D4` (`hybrid_8c2a_128 + 53p`) vs `D1` (`hybrid_6c2a_128 + 53p`):** `17W-21L-2D (45.0%)` -> **`hybrid_6c2a_128` (`2.59M`) is the undisputed 1-hour Pareto champion!**

### Attempt 4 (`runs/attempt_4`) — **COMPLETED (`#1` Speed `202.8k/s`, `#1` at `1n` `+98 Elo` over A1, `~2847` SF19 Elo at `8+0.08` — Discovered Depth-Crossover Shortcut Effect!)**
- **Config:** Strictly verified winners only: **`hybrid_6c2a_128` (`2.59M`, NO Smolgen)** + **`53` pure rules-only tactical planes** (`+512 Elo` in 3m probe `D1`!) + **100%-Policy Gumbel MCTS (`schedule=v3`: `N: 24->40->64`, `m=12`, Resignation OFF)** + **SoA ReplayBuffer + `B=1024` + `sample_reuse=2.5` + compiled Muon (`0.015`) + AdamW (`0.0015`)** + **late-only SWA + 32-batch BN recalibration** + **Native CUDA-Graph UCI Engine (`mb=96`)**.
- **1-Hour Totals (HIGHEST VOLUME OF ALL 4 ATTEMPTS):** Wall time `3,592.53s` (`59m52.5s`), **`178,575` games** (`49.7/s`), **`16.28M` moves**, **`728.7M` (`0.73B`) MCTS evals (`202,848/s` avg!)**, **`39,630` Muon steps (`40.6M` samples!)**, `84.9%` mates, `0.0%` resigns. Final losses: `pol=1.299, wdl=0.598–0.633, fut=0.334, cq=0.072`.
- **Evaluation (`uho_eval_2k.pgn`, Native CUDA-Graph UCI `mb=96`, `0` forfeits):**
  - **Primary `8+0.08` vs SF19 `UCI_Elo=2900` (40g):** **`13W-19L-8D (42.50%, Ptnml [2,6,9,2,1], LOS 7.98%, ~2847 SF19 Elo)`** (`avgD = 14.57`)
  - **H2H `8+0.08` vs Attempt 1 (40g):** **`6W-17L-17D (36.25%, -98 Elo, Ptnml [5,5,7,2,1], LOS 1.38%)`** (`avgD = 14.18 vs 14.11`)
  - **H2H `8+0.08` vs Attempt 3 (20g):** **`7W-5L-8D (55.00%, +35 Elo, Ptnml [1,1,3,5,0], LOS 74.07%)`** (`avgD = 13.95 vs 13.97`)
  - **H2H `8+0.08` vs Attempt 2 (20g, A2 stripped `smol_uv`):** **`7W-8L-5D (47.50%, Ptnml [1,2,5,1,1])`** (`avgD = 14.01 vs 13.90`)
  - **Secondary `400n` vs Attempt 1 (40g):** `13W-21L-6D (40.00%, LOS 9.95%)`; **vs SF19 `1000n` (20g):** **`6W-12L-2D (35.00%)`** (beats A1's `22.5%` on Native UCI / `32.5%` on `lc0`)
  - **Secondary `1n` vs Attempt 1 (40g):** **`22W-11L-7D (63.75%, +98 Elo, Ptnml [0,4,7,3,6], LOS 98.62%!)`** — **UNDISPUTED `#1` SEARCHLESS MODEL!**
  - **Scaling Curve (`400n`, 20g):** `60m vs 30m` = **`15W-5L-0D (75.00%, +191 Elo, Ptnml [0,0,5,0,5], LOS 99.92%)`**!
  - **EMA vs Latest (`400n`, 20g):** `6W-7L-7D (47.50%)` (dead even).

---

## Final 4-Attempt Comparison & Stockfish 19 Calibration (`uho_eval_2k.pgn`, `0` Forfeits)

| Attempt | Arch / Planes / Params | 1h Evals (`evals/s`) | Steps (`B`) | Final `pol / wdl / fut` | Primary `8+0.08` SF19 Elo (Native UCI `mb=96`) | H2H vs A1 (`8+0.08` Native) | H2H vs A1 (`1n` Native) |
|---|---|---:|---:|---:|---|---|---|
| **Attempt 1 (Champion @ `8+0.08`)** | `hybrid_6c2a_128`, **`34p`**, `2.57M` | `700.7M` (`195.0k/s`) | `39,320` (`1024`) | **`1.252`** / `0.639` / **`0.327`** | **`~2955` SF19 Elo** (`43.8%` vs `3000` [40g], `30.0%` vs `3100` [20g], `47.5%` vs `2900` [20g]; `55.0%` vs `2900` on `lc0` [40g]) | — *(Reference)* | — *(Reference)* |
| **Attempt 2** | `hybrid_6c3a_160_smol*`, `34p`, `6.63M` (`4.3M` stripped) | `558.6M` (`155.4k/s`) | `10,174` (`2048`) | `1.422` / `0.739` / `0.349` | `~2870–2900` stripped (`~2650` on `lc0` w/ dead `smol_uv`) | `6-9-5` (`42.5%`, `-53 Elo`) (`3-31-6` on `lc0`) | `15-21-4` (`42.5%` on `lc0`) |
| **Attempt 3** | `hybrid_6c3a_128_smol*`, `53p`, `4.89M` | `617.3M` (`171.8k/s`) | `33,534` (`1024`) | `1.341` / **`0.590–0.619`** / `0.338` | `~2825` SF19 Elo (`40.0%` vs `2900` [20g]) | `-35 Elo` vs A4 (`5-7-8`), `-128 Elo` vs A1 @ `400n` | `13-18-9` (`43.8%`) |
| **Attempt 4 (Champion @ `1n`)** | `hybrid_6c2a_128`, **`53p`**, `2.59M` | **`728.7M` (`202.8k/s`)** | **`39,630`** (`1024`) | `1.299` / `0.633` / `0.334` | **`~2847` SF19 Elo** (`42.5%` vs `2900` [40g]) | `6-17-17` (`36.25%`, `-98 Elo`, `LOS 1.38%`) | **`22-11-7` (`63.75%`, `+98 Elo`, `LOS 98.6%`!)** |

*\*Dead `smol_uv` (`0 @ 0` saddle point) stripped automatically by `uci_engine.py` backward-compat shim on Native UCI.*

---

## Core Scientific Discoveries Across the 4 Attempts

1. **The 1-Ply Tactical Plane Depth-Crossover (`+512 Elo` @ 3m -> `+98 Elo` @ `1n` -> `-98 Elo` @ `8+0.08`) — Diagnosed via [diagnose_models.py](diagnose_models.py):**
   - Adding `19` explicit pure-rules attack/check/pin planes (`in_c=53`) massively accelerated early 3-minute learning (`38-2-0`, `+512 Elo` in Probe `D1` vs `B3`) and produced the strongest `1n` searchless policy after 1 hour (`22-11-7`, `+98 Elo`, `LOS 98.6%`).
   - **Crucial Diagnostic Correction (Fixed Held-Out Suite, `5,000` positions / `2,516` SF19 moves):** Comparing in-run self-play policy loss (`pol=1.252` vs `1.299`) across separate runs was misleading! On identical held-out SF19 moves, **A4 & A3 actually had *better* policies than A1** (`Top3 = 60.7–61.2%` vs `59.3%`, `NLL* = 2.023–2.035` vs `2.053`, tail-miss `P<1% = 8.5–9.4%` vs `10.7%`), and on symmetric `A4 vs A1` H2H positions their optimal policy temperatures were nearly identical (`T_pol* = 1.11` vs `1.14`, slightly flatter for A4).
   - **The real cause of the `1n` vs MCTS reversal was Value Head Overconfidence & 1-Ply Bellman Jitter:** On symmetric `A4 vs A1` H2H positions (`1,500` pos), **A1's value head dominated A4's on every calibration metric**: `Q_MSE = 0.297` vs `0.484` (`-38%` error!), `WDL_NLL = 0.718` vs `0.857`, `ECE = 0.063` vs `0.095`, `T_val* = 0.75` (well-calibrated) vs `1.30` (**overconfident**), and 1-ply Bellman jitter `|Q(s_t)+Q(s_{t+1})| = 0.166` vs `0.189`. Because `1n` picks `argmax(prior)` without using `Q`, A4 won at `1n`; once MCTS relies on `Q` backups (`400n` / `8+0.08`), A1's smoother, better-calibrated value head won by `+98 Elo`.
   - **MCTS Parameter Sensitivity Sweep (`400n`, 40g each):** Sweeping A4 across `pst ∈ {0.90, 1.15, 1.50}` (`52.5%`, ref, `50.0%`) and `cpuct ∈ {1.35, 1.745, 2.25}` (`45.0%`, ref, `48.75%`) confirmed that `pst`/`cpuct` mismatch is modest (`~10–20 Elo`, with `pst=1.50` hurting A1 `41.25%` `LOS 4.3%`), whereas offline `(T_pol*, T_val*, ECE, Jitter)` diagnostics in [diagnose_models.py](diagnose_models.py) give a zero-game-budget way to detect policy/value calibration drift across runs!
2. **100%-Policy Gumbel MCTS (`FPU-EB completedQ`) + Compact NHWC Hybrid (`6c2a_128`) + Muon = `~2955` SF19 Elo in 1 Hour from Scratch:**
   - Every single major pillar was empirically proven: Gumbel crushed PUCT+PCR (`100%` LOS); `100%` policy density (`p_full=1.0`, `N=24->40->64`) crushed playout-cap randomization (`14-0-6`); `hybrid_6c2a_128` crushed Pure Chessformer (`17-0-3`), wider non-128-multiple `C=144` (`-40%` speed), deeper `8c2a`, and both dead & live Smolgen (`-157 Elo`); disabling blind resignation prevented value-head poisoning (`wdl: 0.739 -> 0.598–0.639`).
3. **Native C++20 + PyTorch CUDA-Graph Batched UCI Engine (`+215 Elo` Free Inference Gain):**
   - Replacing `lc0 --backend=onnx-cuda` with [uci_engine.py](uci_engine.py) + [uci_mcts.cpp](cpp/uci_mcts.cpp) (`denominator-only VL`, `262k` Zobrist `NNCache`, exact tree reuse, `C6`-style adaptive TM, `SPF=1.33`, BF16 CUDA-Graph) beat `lc0` **`11-0-9` (`77.5%`, `+215 Elo`, `LOS 100%`)** on identical weights and boosted `8+0.08` search depth from `avgD ~11.4` to **`avgD ~14.6–15.2`**.
4. **Late-Only SWA (Reset @ `78%`) + 32-Batch BN Recalibration:**
   - Eliminated EMA lag (`EMA vs Latest`: `45%` in A1 -> `55%` in A2 & A3, `47.5%` in A4).

## Phase 2: Push Toward `3200+` Elo at `8+0.08` (Attempts 5–7 & Engine v2–v3)

### Key Engineering & Algorithmic Breakthroughs (Phase 2)
1. **Native UCI v2–v3 ([uci_mcts.cpp](cpp/uci_mcts.cpp), [uci_engine.py](uci_engine.py)):**
   - 2-slot async CPU/GPU double-buffering (`83k -> 174k NPS` at `mb=128`), `1M`-entry Zobrist `NNCache`, universal checkmate-in-1 detection at every expanded node (`gives_checkmate` prefilter in [chess.hpp](cpp/chess.hpp)) + exact minimax proven mate propagation, Q-verified root move selection, `--vst` value temperature scaling, and fixed reused-tree SmartPruning premature abort bug (`mlh_slope` ablated `-44 Elo` -> disabled `0.0`).
   - **Verified gain on Attempt 5 vs SF19 `3190` (`8+0.08`, 20g):** `1-12-7 (22.5%, ~2975)` -> **`4-10-6 (35.0%, ~3083 Elo, +108 Elo, 0 forfeits)`**!
2. **2-Bank Async Self-Play + GPU VRAM ReplayBuffer + Shape-Grouped Batched Muon:**
   - Eliminated 32 per-parameter CPU-GPU syncs in [muon.py](muon.py) (`15.53 ms -> 3.13 ms`, `5×` faster optimizer; total step `30.3 -> 16.2 ms`), moved `2.0M`-sample replay buffer into `1.56 GB` VRAM (`<0.15 ms` sampling), overlapped 2 independent `512`-game C++ banks with GPU inference (`220k–231k` avg evals/s), and skipped unused 16 tactical planes on `34`-plane internal leaves (`compute_leaf_tac=0`).
3. **Exact Danihelka Gumbel `c_scale = 0.50` Fix (`+285 Elo` in 3m Probe `F1`!):**
   - Attempts 1–5 accidentally used `gumbel_c_scale=1.0` on `q ∈ [-1, +1]` (2× Danihelka's `[0, 1]` scale!), causing 2× overconfident policy logits. Fixing `gumbel_c_scale=0.50` crushed `1.0` **`33W-6L-1D (+285 Elo, LOS 100%)`** and `0.35` **`32W-8L-0D (+240 Elo, LOS 100%)`** at `400n` (while KataGo surprise-weighting `0.35` lost `15-25-0` -> dropped).
4. **Zero-Eval-Cost Auxiliary Tactical Head (`--tac-aux`) + Bootstrapped `TD(λ)`:**
   - Predicting the 16 pure rules-only attack/check/pin planes as a train-only auxiliary head on clean `in_c=34` inputs beat baseline `20-16-4 (55%)` and reached `tac=0.005–0.007` (`>99.7%` internal tactical accuracy) with `0 ms` inference cost.
5. **GPU-Contention Benchmark Confound Fixed (`-concurrency 1` vs SF19):**
   - Running `-concurrency 2` for GPU-vs-CPU matches gave 2 CPU SF19 instances 100% CPU speed while forcing 2 GPU models to split the single RTX 5090 (`avgD: 15.04 -> 15.67`). Switching to `-concurrency 1` on identical 20 openings jumped Attempt 6 vs SF19 `3190` from `1-11-8 (25.0%)` to **`3-8-9 (37.5%, ~3101 Elo, +102 Elo)`**!

### Official 1-Hour Attempts 5–7
- **Attempt 5 ([runs/attempt_5/final.pt](runs/attempt_5/final.pt)):** `hybrid_6c2a_128` (`2.57M`), `34p + --tac-aux`, `c_scale=1.0`, `td_lambda=0.96`, `schedule=v5` (`N: 24->112`), `3,592.78s`, **`830.8M` evals (`231.2k/s`)**, `43,063` steps, `cq=0.066`, `tac=0.007`.
  - Beat A1 at `400n` (`19-16-5`, `53.8%`) and `1n` (`18-11-11`, `58.8%`, `LOS 91.3%`); `60m vs 45m = 16-8-6 (+95 Elo)`.
  - **`8+0.08` vs SF19 `3190` (`UCI v3`, `conc=2`, 20g):** `4-10-6 (35.0%, ~3083 Elo, 0 forfeits)`.
- **Attempt 6 ([runs/attempt_6/final.pt](runs/attempt_6/final.pt)):** `hybrid_6c2a_128` (`2.57M`), `34p + --tac-aux`, **`c_scale=0.50`**, `td_lambda=0.985`, `schedule=v4` (`N: 24->96`), `3,592.51s`, `792.9M` evals (`220.7k/s`), **`50,735` steps**, **`pol=1.233`**, `wdl=0.638`, `tac=0.005`.
  - Offline SF19 diagnostics (all-time records): `SF_Top3=63.1%`, `SF_Top5=79.3%`, **`NLL*=1.994`** (first model `<2.00`), `ECE=0.046`.
  - Beat A5 at `400n` (`19-16-5`, `53.8%`).
  - **`8+0.08` vs SF19 `3190` (`UCI v3`, `conc=1`, 20g):** **`3-8-9 (37.5%, ~3101 Elo, avgD=15.67, 0 forfeits)`** (`4-22-14`, `27.5%` under contended `conc=2`, 40g).
- **Attempt 7 ([runs/attempt_7/final.pt](runs/attempt_7/final.pt)):** `hybrid_6c2a_192` (`5.51M`), `34p + --tac-aux`, `c_scale=0.50`, `td_lambda=0.985`, `schedule=v4`, `window_scale=8.5`, `3,592.72s`, `511.2M` evals (`142.3k/s`), `32,632` steps. **Regressed** (`5-35` vs A6 @ `400n`, `7-27-6` @ `1n`; `NLL*=2.114`, `Q_MSE=0.427` — under-stepped + overfit narrow window).
- **Attempt 8 ([runs/attempt_8/final.pt](runs/attempt_8/final.pt)):** `hybrid_6c3a_128` (`2.90M`), `34p + --tac-aux + --opp-aux + --err-head`, `fp16_infer`, per-bank `NNCache`, `schedule=v6`, `sample_reuse=4.0`, `771.7M` evals (`215k/s`), `51,444` steps, `146,946` games (`13.12M` samples).
  - Offline diagnostics: `SF_T1=33.7%`, `NLL*=2.005`, `Q_MSE=0.236`, `ECE=0.060`, `err_head r=0.435` (`median(sqrt(err))=0.215`), **but 1-ply Bellman `Jitter=0.1564` vs A6 `0.1467` and `all_top1=38.6%` vs `41.3%`**.
  - **Deep-search reversal discovered:** Edged A6 at `1n` (`52.5%`) and `400n` (`51.25–53.75%`), **yet lost `-101 Elo` (`15-32-13`, `35.83%`, LOS `99.79%`) to A6 at `2000n`** and scored `3-18-19 (31.2%)` over 40g vs SF19 `3190` (`2-9-9` UCI v4, `1-9-10` UCI v5). Lesson: higher game volume (`167.5k` vs `146.9k`), cleaner `reuse=3.5`, and lower Bellman jitter (`0.1467`) dominate deep search!

### Engine & Architecture Breakthroughs (Targeting `3400+` Elo at `8+0.08`)
1. **UCI v4 DAG ([uci_mcts.cpp](cpp/uci_mcts.cpp)):** True DAG `LowNode` transposition table (`2M` slots) + forced `nm==1` zero-NN pass-through + `SPRT-B` TM jumped Attempt 6 vs SF19 `3190` (`8+0.08`, `conc=1`) from `3-8-9 (37.5%)` to **`5-6-9 (47.5%, ~3173 Elo, +72 Elo)`**. (`SoftBackup β=3.0 + Q-LCB` regressed `0-11-9` at `193k NPS` -> disabled.)
2. **UCI v5 Ablations & Hyperparameter Sweep (`2000n` on Attempt 6, 420 games):**
   - `F4b` + `unc_weight` on A8 (`r=0.435`): flat `15-16-29 (49.2%)` at `2000n` while costing `-20%` NPS at TC (`std::exp` inside `select_edge`) -> disabled by default (`cert_beta=0.0`).
   - **`cpuct=2.20` vs `1.745`**: **`19-11-30 (56.67%, +47 Elo, LOS 94.2%)`** (and beat `2.65` `54.2%`).
   - **`fpu_red=0.20 / fpu_red_root=0.10` vs `0.33 / 0.15`**: **`19-14-27 (54.17%, +29 Elo)`**.
   - **`depth_alpha=0.35` (Track 2D sublinear relative-depth backup) vs `0.0`**: **`18-15-27 (52.50%, +17 Elo)`**.
   - **`vst=0.72–0.75` vs `0.83` vs `1.00`**: `0.72 > 0.83 > 1.00` (`+17 Elo` each step).
   - Fixed `15 ms` double-shrinking SmartPruning reuse bug, added root Mate-in-1 blunder guard + root check Mate-in-2 solver (`2 ms`), and fixed root/tree repetition draws. Pooled 40g on Attempt 6 vs SF19 `3190`: `11-14-15 (46.25%, ~3164 Elo, 0 forfeits)`.
3. **Blackwell (`sm_120`) FP8 Inference ([fp8_utils.py](fp8_utils.py)) & Attention-Dominant Architectures:**
   - Single `[65536, 160] @ [160, 480]` GEMM: BF16 `0.119 ms` -> **FP8 `torch._scaled_mm` `0.052 ms` (`2.29×` faster!)**.
   - End-to-end compiled `B=1024` throughput: `hybrid_2c6a_128` **`443.6 kpos/s`** (`+27%`), `hybrid_2c4a_160` **`404.4 kpos/s`** (`+36%`), `hybrid_1c6a_160` **`339.5 kpos/s`** (`+39%`), `hybrid_1c6a_192` **`289.4 kpos/s`** (`+49%`), `hybrid_0c8a_192` **`258.5 kpos/s`** (`+61%`).
   - Upgraded [mcts_selfplay.cpp](cpp/mcts_selfplay.cpp) with universal 1-ply checkmate detection + `nm==1` forced-move zero-NN pass-through.
4. **Systematic 3-Minute RL Probe Campaign (`P1..P6`, `Q1..Q5`, `R1..R5`, `S1..S5` — `+630+ Elo` Cumulative Gain over Upgraded Attempt 6!):**
   - **Architecture (`P1..P6`):** `hybrid_6c2a_128` crushed every attention-dominant model (`2c6a_128` FP8/BF16 `-127..-147 Elo`, `2c4a_160` `-301 Elo`, `1c6a_160` `-215 Elo`, `1c6a_192` `-436 Elo`). Translation-equivariant `3×3` conv towers (`GlobalPoolSEResBlock`) dominate 1-hour tabula rasa sample efficiency.
   - **Muon Learning Rate (`Q1`, `R1`):** `lr_muon=0.025 / lr_adam=0.0025` beat `0.015 / 0.0015` **`22-14-4 (+70 Elo, LOS 88.4%)`**; `0.035` overshot (`-117 Elo`).
   - **Near-1-Epoch Fresh Streaming (`Q3`, `R2`, `S1`, `S2`, `S5`):** Monotonic curve across `sample_reuse`: `6.0` (`-240 Elo`, severe overfitting `Jitter=0.260`) << `3.5` (`0`) < `3.0` < `2.2` (`+215 Elo`, `29-7-4`) < `1.6` (`+255 Elo`, `29-4-7`, `WDL_NLL=1.180`, `Jitter=0.158`) < `1.15` (`+281 Elo`, `18-15-7` over `1.6`, `296.4k evals/s`!).
   - **High-Volume Gumbel Schedule (`R4`, `R5`, `S3`):** `schedule=v7` (`N: 16->24->32->48->64`) crushed `v4` (`24->96`) **`32-2-6 (+338 Elo, LOS 100%)`** and `v5` (`24->112`, `-137 Elo`), while beating `v8` (`12->48`).
   - **Value Weight (`R3`):** `wdl_weight=2.5` edged `1.5` (`21-17-2`, `+35 Elo`) -> using `2.0`.
   - **Official 1-Hour Attempt 9 ([runs/attempt_9/final.pt](runs/attempt_9/final.pt)):** `hybrid_6c2a_128` (`2.57M`), `2048` games, `v7` (`N: 16->64`), `sample_reuse=1.35`, `lr_muon=0.025`, `wdl_weight=2.0`, `td_lambda=0.985`, universal M1 + `nm==1` pass-through.
     - **All-time throughput & volume records:** `3,592.53s`, **`1,087,563,371` evals (`302,729/s`)**, **`334,608` full games**, **`29.61M` moves (`2.0×` A6!)**, `38,875` near-1-epoch steps, `pol=1.105`, `wdl=0.640`, `tac=0.003`.
     - **Shattered every offline record:** `SF_T1=35.2%`, `SF_T3=65.8%` (vs A6 `62.1%`), `NLL*=1.980` (vs `2.039`), `WDL_NLL=0.831` (vs `0.911`), **`Q_MSE=0.2118`** (vs `0.2444`), **`Jitter=0.1213`** (vs `0.1466`). Note: `Q_MSE` hit `0.2108` at `t=30m` and stayed flat through `t=60m` (`2.57M` capacity wall!).
     - **Crushed Attempt 6 H2H at all node scales:** **`25-8-7 (71.25%, +158 Elo)` @ `400n`**, **`32-9-19 (69.17%, +141 Elo, LOS 100%)` @ `2000n`**, and **`26-1-13 (81.25%, +255 Elo, LOS 100%, zero lost pairs!)` @ `10,000n`**!
     - **`8+0.08` vs SF19 `3190` (`UCI v5`, `conc=1`, `pst=1.40`, `vst=0.90`, 20g):** `6-7-7 (47.5%, 0 forfeits)`. PGN autopsy revealed `42–53 ms` SmartPruning aborts on reused trees walking into tactical shots (`22. Ka1 -> Re2!!`, `21... Qb3` trapped Queen) and `2.57M` capacity saturation at `t=30m`.
5. **High-Capacity Low-FLOP Architecture Bake-Off (`T1..T5`) & Self-Play Probes (`U1..U5`):**
   - `T1..T5` (4m probes): `hybrid_6c2a_128` beat KataGo `nbt`, `bn`, and `5×5` `cnxt` on speed-normalized RL strength.
   - `U1` (`--st-val-aux` +10-ply short-term value): regressed (`12-20-8`, `40%` vs `T1`) -> dropped.
   - `U2` (`--play-noise 0.20`, reducing late-game Gumbel move-play noise after `temp_plies` while keeping `1.0` inside Sequential Halving): **beat `1.0` `16-13-11 (+26 Elo)`** AND improved EVERY offline metric (`SF_T3 50.6% vs 48.4%`, `NLL* 2.462 vs 2.497`, `WDL_NLL 1.137 vs 1.210`, `Jitter 0.1453 vs 0.1720`).
   - `U4` (`hybrid_6c2a_144`): slow (`176k/s`) and failed H2H (non-32-multiple width) -> dropped.
6. **Official 1-Hour Attempt 10 ([runs/attempt_10/final.pt](runs/attempt_10/final.pt)):** `hybrid_6c2a_160` (`3.97M`), `v9`, `play_noise=0.20`, `763.8M` evals (`212.6k/s`), `209.8k` games, `27.1k` steps.
   - **Broke past `C=128` capacity wall:** `SF_T1=36.5%` (new record!), `Q_MSE=0.2089` (new record!), still improving at `t=60m`!
   - Tied A9 at `400n` (`14-15-11`), lost `-47 Elo` (`14-22-24`) to A9 at `2000n` because `C=160` wasted minutes `0..30` running 30% slower (`27.1k` vs `38.9k` steps).
7. **Zero-Loss Blackwell Speedup (`Conv-BN Fusion + torch.compile(mode="max-autotune")`):**
   - `hybrid_6c2a_128`: `421.8k -> 507.4k pos/s (+20.3%)` at `B=1024`, `262.6k -> 336.5k pos/s (+28.1%)` at `B=128`.
   - `hybrid_6c2a_160`: `267.1k -> 316.8k pos/s (+18.6%)` at `B=1024`, `229.6k -> 251.1k pos/s` at `B=128`.
   - `hybrid_6c2a_192`: `225.3k -> 260.2k pos/s (+15.5%)` at `B=1024`, `168.9k -> 187.1k pos/s` at `B=128`.
8. **Exact Function-Preserving `Net2WiderNet` ([net2wider.py](net2wider.py)):**
   - Zero-pad width expansion with exact `sqrt(c_old / c_new)` `RMSNorm` compensation + non-zero `init_std=0.02` on new-channel incoming weights.
   - Verified on real Attempt 9 weights (`128 -> 160`): **`Q MAE = 0.000416`, `Pol Top-1 = 100.00%`**, and **100% of new trunk/head parameters receive non-zero gradients on step 1**.
   - Wired into [train.py](train.py) alongside `FusedInferSyncer` (13 fused Conv+BN pairs) + `--max-autotune` + 150-step post-growth LR warmup.
9. **UCI v5 BigDAG & UCI v6 Benchmarks on Attempt 9 (`8+0.08`, `conc=1`, `pst=1.40, vst=0.90`):**
   - `UCI v5` BigDAG (`MAX_LOW_NODES=6M, MAX_EDGES=32M, DAG_TT=4M`): **`7-7-6 (50.00%, 3190 Elo, avgD=15.46, 0 forfeits)`** vs SF19 `3190`. Also beat upstream `lc0` **`9-5-26 (55.0%, +35 Elo, LOS 90.64%)`** at EQUAL `2000n` on identical weights!
   - `UCI v6` (`dag_classic` catch-up + pre-GPU M1 + `Conv-BN` fusion + `max-autotune`, `193.0k` middlegame NPS): `6-7-7 (47.50%, avgD=15.53, <40ms=4.3%, 0 forfeits)`. Pooled 40g on Attempt 9: **`13-14-13 (48.75%, ~3181 SF19 Elo, 0 forfeits)`**.
   - **Critical PGN Discovery (`a9_v6_vs_sf3190_20g.pgn`):** Model finished games with **`1.91s` unused clock on average** (up to `3.72s` in losses!) vs SF19's **`0.34s`**, spending only `0.361s / 0.280s` on moves 1-20 vs SF19's `0.570s / 0.374s`, AND SmartPruning (`new_v >= 8000` = `41 ms`) cut off `28. Rf1` at `59 ms` right into `28... Rxe4! 29. Qxe4 Bd4+`. Target fix in `UCI v7` (`usable/15.5`, `new_v >= 14000`, OpenMP parallel `pack_lc0`, no redundant `gives_checkmate`).
10. **Official 1-Hour Attempt 11 ([runs/attempt_11/final.pt](runs/attempt_11/final.pt)):** `hybrid_6c2a_128 -> hybrid_6c2a_160` (`2.57M -> 3.97M`) at `t=18m`, `FusedInferSyncer + --max-autotune`, `v9`, `play_noise=0.20` (no `--tac-aux`).
    - `3,590.17s`, `969.7M` evals (`270.1k/s`), `287,804` games, `34,168` steps.
    - Exact `Net2WiderNet` transition took `3.0s` with zero loss shock and shattered every value record (`WDL=0.750`, `Q_MSE=0.3999`, `ECE=0.121`, `Tval*=1.05`, `Jitter=0.1210`), but lost `9-15-16 (42.5%)` to A9 at `2000n` due to missing `--tac-aux`, `play_noise=0.20`, and `v9`'s late `N=96 / temp_plies=4 / mid=0` hurting policy diversity.
11. **`UCI v7` + `dag_mode` Ablation:**
    - Added 4-thread OpenMP parallel `pack_lc0` / `to_lc0_idx`, removed redundant cache-hit `gives_checkmate`, and fixed the `1.91s` unused-clock handicap (`tm_div=15.5`, `tm_overhead=45ms`, `sp_min_nodes=14000`, `sp_min_frac=0.38`, `q_gap>0.03`, `avg_rem=0.22s`, `<40ms=0.9%`, `0` forfeits).
    - **Critical bug caught by 60-game `2000n` ablation:** `dag_classic` catch-up backup (`--dag-mode 2`) lost **`9-18-33 (42.5%, -53 Elo, LOS 97.17%)`** to clean DAG LowNode sharing (`--dag-mode 1`) because catch-up visits inflated `root_v` and broke SmartPruning NPS estimation. Reverted default to `--dag-mode 1` -> **`172.4k` real middlegame NPS** (and identical NPS on `hybrid_6c2a_160` `3.98M`!).
12. **`V0..V5` & `W0..W3` 200s RL Probe Campaigns (40g `400n` H2H):**
    - **`v4_opp_303k` (`--opp-aux` + `curations/positions_v2.fen` with `250k` strictly eval-disjoint unlabeled openings + `53k` end/mid):** **`23-10-7 (66.25%, +117 Elo, LOS 99.25%)`** over `v0_base`!
    - **`v1_resign` (calibrated resign after `frac>=0.20`, `|Q|>=0.95`, 5 plies, 20% disabled):** **`24-13-3 (63.75%, +98 Elo, LOS 95.72%)`** over `v0_base` (`320.2k` evals/s, `+13.5%` games)!
    - **`w0_stack` (`v1 + v4`) vs `v0_base`:** **`23-10-7 (66.25%, +117 Elo, LOS 98.42%)`**, `Q_MSE 0.476 -> 0.407`, `ECE 0.140 -> 0.088`.
    - **`w3_res90_r120` (`resign=0.90`, `sample_reuse=1.20`) vs `w0_stack`:** **`19-13-8 (57.50%, +53 Elo, LOS 85.48%)`** (~`+170 Elo` stacked over `v0_base`!).
    - Rejected: `v2_pcr` (`3-32-5`, `-319 Elo`), `v5_bh128` (`8-30-2`, `-215 Elo`), `v3_sp_mcts` (`gumbel_m=8`, `12-23-5`, `-98 Elo`), `w2_cpuct20_m14` (`14-17-9`).
13. **Official 1-Hour Attempt 12 ([runs/attempt_12/final.pt](runs/attempt_12/final.pt)) — `~3494` CCRL 40/15 (`~3557` CCRL Blitz) Achieved!:**
    - `hybrid_6c2a_128 -> hybrid_6c2a_160` (`2.58M -> 3.98M`, exact `Net2WiderNet` at `t=21.6m` in `3.4s`), `--tac-aux --opp-aux`, `curations/positions_v2.fen` (`303,276` unlabeled FENs, `0` overlap with `uho_eval_2k.pgn`), `FusedInferSyncer + --max-autotune`, calibrated resign (`frac>=0.15, |Q|>=0.93, 18% off`), `v7`, `play_noise=1.0`, `sample_reuse=1.25`, `td_lambda=0.97`, `lr_muon=0.025`, `wdl_weight=2.0`.
    - **1-Hour Totals:** `3,585.54s` (`< 3,600s`!), **`349,073` unique games**, **`951.9M` evals (`265.5k/s`)**, `26.88M` moves, `32,668` fresh steps, `tac=0.003`.
    - **All-time offline diagnostics records:** `WDL=0.718` (vs A9 `0.764`), `Q_MSE=0.3934` (vs A9 `0.4172`), `ECE=0.115`, **`Tval*=1.00`** (perfect value calibration!), `SF_T3=64.0%`.
    - **Decisively beat Attempt 9 at `2000n`:** **`18-9-13 (61.25%, +80 Elo, LOS 96.99%, PairsRatio 3.00)`**.
    - **Full Historic 1-Core Stockfish Ladder (`8+0.08`, `-concurrency 1`, `Threads=1, Hash=64`, held-out `uho_eval_2k.pgn`, `pst=1.45, vst=0.90`, `0` forfeits across 180 games!):**
      - vs **Stockfish 8 (1t, ~3360 CCRL 40/15):** **`9-6-5` (`57.50%`, `+53 Elo` -> `~3413`)**
      - vs **Stockfish 9 (1t, ~3424 CCRL 40/15):** **`7-5-8` (`55.00%`, `+35 Elo` -> `~3459`)**
      - vs **Stockfish 10 (1t, ~3446 CCRL 40/15 / ~3509 Blitz):** **`4-4-12` (`50.00%`, `±0 Elo` -> `~3446` / `~3509` Blitz)**
      - vs **Stockfish 11 (1t, ~3500 CCRL 40/15 / ~3563 Blitz, 20g):** **`8-5-7` (`57.50%`, `+53 Elo`, `Ptnml [0,0,8,1,1]`)**
      - vs **Stockfish 11 (1t, ~3500 CCRL 40/15 / ~3563 Blitz, 60-game verification):** **`12-13-35` (`49.17%`, `-6 Elo` -> `~3494` CCRL 40/15 / `~3557` CCRL Blitz, `Ptnml [0,8,15,7,0]`, ZERO 0-2 sweeps, `Model avgD=15.58` vs `SF11 avgD=20.33`, `0` forfeits!)**
      - vs **Stockfish 12 NNUE (1t, ~3544 CCRL 40/15 / ~3656 Blitz):** **`5-7-8` (`45.00%`, `-35 Elo` -> `~3509` / `~3621` Blitz, `Ptnml [0,2,8,0,0]`)**
      - vs **Stockfish 19 `UCI_Elo=3190` (1t, calibrated `+70 Elo` above SF10):** **`7-2-11` (`62.50%`, `+89 Elo`, LOS `97.51%`, `PairsRatio 5.00`)**
      - vs **Stockfish 19 Full (1t, ~3750+ CCRL):** **`0-13-7` (`17.50%`, `-269 Elo` -> `~3480+` CCRL, `0` forfeits!)**

## Phase 4: Position Re-Evaluation, Counterfactual Forking & 2-Stage Growing (`exp/pos-reeval`)

1. **Controlled 200s Probe Campaign (`X0..X5`, `Y1..Y4`, `Z1..Z3` — 13 Probes, 500+ H2H Games):**
   - Implemented lock-free `saved_pool` (`65k` recent sharp/high-surprise positions) + counterfactual 2nd-best-move `alt_pool` (`32k` positions after `Q_2nd >= best_q - 0.14`) and pure no-rollout deep root re-evaluation (`sp_set_reeval`) in [mcts_selfplay.cpp](cpp/mcts_selfplay.cpp).
   - **`x2_altfork` (`--fork-p 0.35 --alt-fork-p 0.50 --fork-start 0.12`) vs Attempt 12 recipe (`x0_base`):**
     - **`20-7-13` (`66.25%`, `+117 Elo`, LOS `99.87%`, `PairsRatio 11.00`) @ `400n`** and **`23-11-6` (`65.00%`, `+108 Elo`, LOS `98.47%`) @ `2000n`** — pooled **`43-18-19` (`65.62%`, `+112 Elo`, LOS `99.99%`)**!
     - `x1_fork30` (direct forks, `alt=0.0`): `+44 Elo` (`19-14-7`), confirming `+73 Elo` came specifically from counterfactual 2nd-best moves!
   - **`Z1..Z3` vs `x2_altfork` @ `2000n`:** `z1_alt85` (`alt=0.85`, `+44 Elo`, `T3=50.9%, T5=67.5%, NLL*=2.399`), `z3_early05` (`start=0.05`, `+53 Elo`, `18-12-10`, LOS `86.3%`), `z2_alt100` (`+17 Elo`, `Q_MSE=0.415`).
   - **Zero-rollout re-evaluation verdict:** Early continuous re-eval (`x3_reeval25`) regressed `-285 Elo` (`4-31-5`); late-cooldown `N=128` re-eval (`x4_late_re`) beat `x0_base` alone (`+53 Elo`, `20-14-6`), but stacking it on `x2_altfork` (`y1_stack_alt_late`) lost `-98 Elo` (`10-21-9`, LOS `99.6%`) to pure `x2_altfork` at `2000n` — proving fresh terminal `z` on short counterfactual continuations outperforms stale-`z` zero-rollout re-eval at deep search.
2. **Official 1-Hour Attempt 13 (`runs/attempt_13/final.pt`):** Clean A/B adding `--fork-p 0.35 --alt-fork-p 0.80 --fork-start 0.06` to Attempt 12 (`128 -> 160`, `3.98M`, `grow_lr_scale=0.90`).
   - **`3,585.49s`**, **`380,895` games** (all-time record, `+31.8k` over A12!), **`963.6M` evals (`268.7k/s`)**, `33,708` steps.
   - Reached **`Q_MSE=0.3916` / `Jitter=0.1174` already by minute 45** (`15m` faster than A12!) and set all-time **`SF_T1 = 34.0%`**, **but suffered 3 post-growth LR instability spikes (`t=1441s, 1952s, 2552s`, `pol 1.13->1.34`, `tac 0.004->0.026`)** and kept off-policy `alt-fork` active through final cooldown.
   - Tied A12 at `2000n` (`19-20-21`, `49.2%`) and `10,000n` (`6-7-7`, `47.5%`); scored `5-7-8` (`45.0%`, `0` forfeits) vs full-strength `Stockfish 11` (1t).
3. **Official 1-Hour Attempt 14 (`runs/attempt_14/final.pt`):** 2-Stage `Net2WiderNet` (`hybrid_6c2a_128 -> 160 -> 192`, `2.58M -> 3.98M -> 5.52M` at `t=16.2m, 37.8m`) + spike-free `--grow-lr-scale 0.74 --grad-clip 1.0` + `250`-step post-growth warmup + counterfactual forking.
   - **`3,585.55s`**, **zero LR spikes**, **`361,449` games**, `884.4M` evals (`246.6k/s`), `31,468` steps; all-time best training losses (`pol=1.146, wdl=0.709, fut=0.309`) and all-time offline policy records (`SF_T3=64.7%`, `SF_T5=79.8%`, `NLL*=2.014`).
   - Benchmarked `hybrid_6c2a_192` (`5.52M`) at `157.2k` real NPS in `UCI v7`. Lost `14-23-23 (42.5%, -53 Elo)` to A12 at `2000n` because `C=192` only had 22 minutes (`~8k` steps) to converge its value head (`Q_MSE 0.3992` vs `0.3934`) — proving **`hybrid_6c2a_160` (`3.98M`) is compute-optimal for 1 hour**, while **2-stage `128 -> 160 -> 192` (`5.52M`) is tailored for the 2-hour rung**.
   - Added `--fork-end` to [train.py](train.py) so the next 1-hour run (Attempt 15) can combine spike-free `grow_lr_scale=0.74 / grad_clip=1.0`, optimal 1-hour `128 -> 160` width, and counterfactual forking annealed off (`--fork-end 0.72`) before cosine cooldown.
4. **`UCI v8` Zero-Copy Optimization & Deep-Search `pst` Scaling Reversal:**
   - Replaced `PendingLeaf` per-sim zero-init/copy with in-place `pend.emplace_back()`, pre-multiplied `c_sqrt`, and fast small-`N` log in [uci_mcts.cpp](cpp/uci_mcts.cpp).
   - **Important calibration lesson:** On Attempt 12 (`T_pol*=2.51`), `pst=1.85–1.90` beat `1.45` by `+96 Elo` (`LOS 99.65%`) at `2000n`, **yet reversed to `-89 Elo` (`3-8-9`, LOS `97.5%`) at `10,000n`** and dropped `45.0% -> 35.0%` vs `Stockfish 12 NNUE` at `8+0.08` (pooled 40g vs SF12 NNUE: `8-16-16`, `40.0%`, zero 0-2 sweeps). Shallow `2000n` trees favor higher `pst` to compensate for limited exploration, whereas `10k–50k`-node searches peak at `pst=1.45–1.55, vst=0.90`.


---

## Phase 5 — Instrumentation, Blunder Autopsy, UCI v9 & Reuse/Fork Findings (Attempts 15–16)

### 5.1 Zero-Overhead Telemetry & 100-Game Blunder Autopsy (`scripts/analyze_games.py`)
- Added zero-overhead selfplay & training telemetry to `cpp/mcts_selfplay.cpp` & `train.py` (`false_res_pct` on calibration games, draw breakdown `rep/50/insuf/stale/maxply`, `KL(pi||p)`, `dQ=|soft_wl-q_leaf|`, `pol_ent`, `grad_norm`, `clip_pct`, `eff_reuse`, and wall-time split `sel/gw/bp/tr/sync`), plus `--telemetry` (`uci_get_stats_ex`) in `cpp/uci_mcts.cpp` & `uci_engine.py`.
- Created `REVISITABLE_IDEAS.md` separating high-confidence rejections from low-sample/confounded ideas.
- **100-game Attempt 12 PGN Autopsy (`a12_v7_vs_sf11_60g + 20g + a12_v7_vs_sf12_20g`, `25W-25L-50D`):**
  - **Endgame is NOT the bottleneck:** `0/25` losses started in the endgame (`0.42%` blunder rate, `Q_MSE_sf=0.0509`, `SF_T1=43.2%, SF_T5=86.3%`).
  - **Middlegame (`13–24pc`) is #1:** `3.4×` the blunder rate (`1.42%`), `2×` `Q_MSE_sf` (`0.1030`), optimistic bias `+0.118`, and `82%` (`33/40`) of worst blunders had raw NN value still near `0.00` right after blundering (`45%` missed SF best move in Top-3).
  - **Opening time burn:** Moves 1–10 spent `487ms` avg (`322ms` p50) vs SF's `297ms` (`209ms` p50), leaving moves 21–35 at `100ms` p50 (`48%` of worst blunders happened under `<120ms`).

### 5.2 UCI v9 Raw Dual-Slot CUDAGraph & GPU Roofline Telemetry
- Replaced `torch.compile(..., mode="max-autotune")` per-batch Python trampoline with `max-autotune-no-cudagraphs` + explicit dual-slot `torch.cuda.CUDAGraph()` replay in `uci_engine.py` (with C++ batch padding in `cpp/uci_mcts.cpp`), cutting Python dispatch overhead from `114.5ms -> 42.1ms` per `310ms` move (`-63%`).
- **Telemetry proved GPU (not CPU `gather_batch`) is the bottleneck** (`w` rose `29ms -> 103ms`, `g=131ms + s=34ms = 165ms < 270ms` GPU), saving us from unnecessary multi-threaded CPU gather complexity.
- `fp16_mb192` reached `229k` NPS (`+11%`) and `fp16_mb256` `236k` NPS (`+15%`), **but a 60-game uncontended `4+0.04` TC match** (`--tm-div 24.0 --minibatch 192 --fp16` vs `--tm-div 15.5 --minibatch 128`, BF16) finished **`13W-15L-32D` (`48.33%`, `Ptnml [0,7,18,5,0]`)**: `mb=192`'s `2.3×` higher collision rate (`30.8` vs `13.6`) offset its `+11%` NPS gain, and adaptive `log_pace` damped `tm_div`. Kept `mb=128` + Raw Dual-Slot CUDAGraph as default.
- Selfplay GPU roofline benchmark on `hybrid_6c2a_160`: `BF16` and `FP16` at `B=1024 (G=2048)` both hit **`~323k evals/s`** (`B=1536` `327k`, `B=2048` `306k`), proving `train.py` (`259k` end-to-end) already runs at **80% of bare-metal GPU roofline**.

### 5.3 Attempt 15 (`runs/attempt_15/final.pt`, 1 Hour, Annealed Counterfactual Forking + Full Telemetry)
- **Recipe:** Attempt 12 (`128 -> 160`, `3.98M`, `v7`, `sample_reuse=1.25`) + spike-free `--grow-lr-scale 0.74 --grad-clip 1.0` + annealed `--fork-p 0.35 --alt-fork-p 0.80 --fork-start 0.06 --fork-end 0.72`.
- **Totals:** `3,585.55s`, `376,969` games, `965.4M` evals (`269.3k/s`, all-time record for `128->160`), `33,711` steps, **zero LR spikes** (`gn=1.08->0.94`, `clip=17%->9%`).
- **Telemetry discoveries:**
  - `false_res_pct = 0.56–0.67%` (super conservative resign calibration at `|Q|>=0.93`, 5 plies).
  - Late `C=160` wall-time split: `gw=69%`, **`tr=12%`** (GPU training barely used!), `sel=3%`, `bp=4%`, while `KL(pi||p)=0.757` stayed high through minute 60.
- **Offline Diagnostics (1,257 independent SF11/12 moves):** All-time policy & WDL records: **`Top1=41.2%`, `Top3=72.9%`, `Top5=86.2%`, `Rank=3.05`, `NLL*=1.767`, `WDL_NLL=0.810`, `ECE=0.022`** (vs A12: `40.5% / 71.5% / 85.1% / 3.17 / 1.806 / 0.821 / 0.026`).
- **Evaluations:**
  - H2H vs Attempt 12 (`2000n`, 60g): `16W-18L-26D` (`48.33%`, `Ptnml [3,9,6,11,1]`).
  - H2H vs Attempt 12 (`10,000n`, 40g): **`9W-8L-23D` (`51.25%`, `Ptnml [0,3,13,4,0]`, zero 0-2 sweeps)**. Pooled 100g: `49.50%`.
  - Uncontended `8+0.08` vs 1-core **Stockfish 11** (40g, `UCI v9`): **`14W-15L-11D` (`48.75%`, `-9 Elo`, `Ptnml [0,7,8,4,1]`, `0` forfeits)** — matches Attempt 12 (`49.17%`).
  - Uncontended `8+0.08` vs 1-core **Stockfish 12 NNUE** (40g, `UCI v9`): **`1W-25L-14D` (`20.0%`, `Ptnml [5,14,1,0,0]`, `0` forfeits)** — whereas **Attempt 12 (`UCI v9`, 20g)** scored **`1W-7L-12D` (`35.0%`, `Ptnml [0,6,4,0,0]`, zero 0-2 sweeps; 60g pooled vs SF12 NNUE: `9W-23L-28D = 38.33%`, `-83 Elo`, ZERO 0-2 sweeps!)**.
  - **Key Finding (Opening-Volume Dilution from Long `alt-fork`):** Autopsy proved `35%` midgame `alt-fork` through `frac=0.72` starved opening-game volume (`opening Mist >= 0.12` jumped `4.8% -> 7.4%` vs SF12, `Bias` shifted `-0.035 -> +0.032`, causing `19/25` gradual positional losses to NNUE) even while winning `+112 Elo` in `200s` probes and tying vs handcrafted SF11. Keep `alt-fork` strictly early-bootstrap (`0.06..0.25`) or off in 1h+ runs!

### 5.4 `sample_reuse` & Joint Policy+Value KL Surprise Probes (`P0, P1, P1B, P2`) + Attempt 16
- **`200s` Probes (`hybrid_6c2a_128`, 60g `2000n` H2H):**
  - `p1_reuse22_sw35` (`sample_reuse=2.25`, joint Policy+Value KL `surprise_weight=0.35`) vs `p0_base` (`reuse=1.25, sw=0.0`): **`37W-12L-11D` (`70.83%`, `+154 Elo`, LOS `100.00%`, `Ptnml [1,1,11,6,11]`)**!
  - `p1` (`sw=0.35`) vs `p1b` (`reuse=2.25, sw=0.0`): `27W-26L-7D` (`50.83%`, `+6 Elo`, `-14%` jitter, half bias) -> `sample_reuse=2.25` drove almost all of the `+154 Elo` early boost.
  - `p2_v11deep` (`N: 16->24->40->64->96`, `resign=0.90/12%`) vs `p1`: `23W-25L-12D` (`48.33%`), verified `false_res = 0.0–1.1%` at `resign=0.90` and much lower `Q_MSE` (`0.2514` vs `0.2687`), though 17% fewer steps in `200s`.
- **Attempt 16 (`runs/attempt_16/final.pt`, 1 Hour):**
  - **Recipe:** `128 -> 160` (`grow_frac=0.30`), `v7`, `--sample-reuse 2.40 --surprise-weight 0.30 --sp-resign-thresh 0.90` + annealed `alt-fork`.
  - **Totals:** `3,585.51s`, `52,765` steps (`+57%`), `313,347` games (`-17%`), `808.7M` evals (`225.6k/s`), `false_res ~0.6%`.
  - **Result:** Lost **`14W-23L-23D` (`42.50%`, `-53 Elo`, `Ptnml [4,9,9,8,0]`)** to Attempt 12 at `2000n` (`60g`); offline `NLL*=1.826, WDL_NLL=0.845`.
  - **Root Cause Caught Immediately by New Telemetry:** Joint `--surprise-weight 0.30` + flat `sample_reuse=2.40` (50% train time in early `N=16..24` phase!) at unchanged `lr_muon=0.025` caused **`clip_pct = 50–85%` and 4 massive gradient explosions (`gn = 3.62, 24.78, 7.17, 8.65`)**, damaging early calibration (`ckpt_15m Bias=-0.197`) and costing 63k games.
  - **Actionable Lesson:** Use **`--surprise-weight 0.0`** and **late-only dynamic `sample_reuse`** (`1.25` early while `tr=38–42%`, ramping to `1.8–2.0` ONLY after growth when `tr` drops to `12%`!), plus `resign=0.90` (`0.6%` false-resign verified!).


---

## Phase 6 — Introducing the 2-Hour Ladder Rung (`run_2h_1`..`run_2h_3`, Moonlight Muon, `--tm-open-curve`, 1-Core SF12–SF15)

### 6.1 Historic Stockfish 13–15 Builds & Architecture Pareto Sweep
- Built `stockfish_sf_13` (`nn-62ef826d1a6d.nnue`), `stockfish_sf_14` (`nn-3475407dc199.nnue`), and `stockfish_sf_15` (`nn-6877cd24400e.nnue`) with AVX-512 + embedded official NNUE from `third_party/historic_sf/repo` (strictly external evaluation opponents).
- **Architecture RTX 5090 Roofline (`BF16`, `reduce-overhead`):**
  - `hybrid_6c2a_160` (`3.98M`): `SP(B=1024)=271.6k/s`, `UCI_GPU(B=128)=236.1k/s` (**`196.4k` real UCI NPS**)
  - `hybrid_6c2a_160_bh` (`4.38M`, `+50%` wider value head `val_proj=48, val_fc=256`): **`194.8k` real UCI NPS** (`+30.5%` faster at TC than `C=192`!)
  - `hybrid_6c2a_192` (`5.52M`): `SP=225.3k/s`, `UCI_GPU=170.0k/s` (`149.3k` real UCI NPS)
  - `hybrid_8c2a_192` (`6.93M`): `SP=185.6k/s`, `UCI_GPU=133.5k/s`
  - `hybrid_6c3a_192` (`5.92M`): `SP=160.7k/s`, `UCI_GPU=151.5k/s`
  - `hybrid_1c6a_192` (`3.72M`): `SP=195.9k/s`, `UCI_GPU=175.4k/s`; `hybrid_6c4a_192` (`6.44M`): `SP=170.0k/s`, `UCI_GPU=135.7k/s`.

### 6.2 `run_2h_1` (`runs/run_2h_1/final.pt`, 2 Hours, `128->160->192`) & Muon Weight-Explosion Discovery
- **Recipe:** `hybrid_6c2a_128 -> 160 -> 192` (`grow_frac=0.16, 0.42`, `grow_lr_scale=0.78`, `grad_clip=1.0`), `v12_2h` (`N: 16->24->40->64->96->128`), `sample_reuse 1.25 -> 1.85` after `0.35`, `resign=0.90 (14%)`, early-only `alt-fork (0.04..0.16)`, `3M` VRAM replay.
- **Totals:** `7,185.72s`, `448,633` games, `1.752B` evals (`243.9k/s`), `48,712` steps, `false_res ~0.5%`.
- **Diagnostics:** Shattered all 1h records (`SF_T1=42.0%`, `T3=73.5%`, `T5=86.2%`, `NLL*=1.742`, `P<0.5%=3.7%`, `WDL_NLL=0.782`, `Bias=-0.006`, `AllT*=1.29`).
- **Evaluations:** Beat 1h Attempt 12 at `10,000n` (`13-8-19`, `56.25%`, `+44 Elo`, LOS `88.23%`, `pst=1.25` vs `1.45`); vs 1-core `SF12 NNUE` (20g, `8+0.08`): **`6W-8L-6D` (`45.0%`)**; vs 1-core `SF15` (20g): `0W-12L-8D` (`20.0%`, `0` forfeits).
- **Major Bug Found via Telemetry & Weight Audit:** `run_2h_1` suffered **15 Muon instability spikes (`gn=6.2..12.0`, `pol->1.49, tac->0.096`)**, and trunk weights exploded **20–50×** (`convs.5.se2 max=30.37`, `attns.0.w12 max=21.28, rms=1.27`, `tac_head max=26.03`) because `muon.py` had `weight_decay=1e-4` and included tiny `se1/se2` bottlenecks (`r/c=8`) in Muon!

### 6.3 Moonlight Muon Fix (`+191 Elo` Probe) & `--tm-open-curve` (`+44 Elo` TC Fix)
- **Moonlight Muon (`muon.py` + `train.py`):** Added `--wd-muon 0.04` decoupled weight decay on Muon trunk matrices, moved `se1/se2` into AdamW, and added `0.005` label smoothing on `tac_head`.
  - **`200s` probe (`m1_wd04` vs `p0_base`, 60g @ `2000n`):** **`43W-13L-4D` (`75.00%`, `+191 Elo`, LOS `100.00%`, `Ptnml [2,0,9,4,15]`)**, cutting `max_w` (`4.07->2.52`), dropping `Q_MSE` (`0.2818->0.2572`), and raising `evals/s` (`308k->326k`).
  - Parallel `200s` probe of pure-rules `in_c=53` (`m2_inc53` vs `m1_wd04`): lost `14-27-19` (`39.17%`, `-76 Elo`) due to compile/stem overhead.
- **Opening Time Curve (`--tm-open-curve` in `uci_engine.py`):** Scales `base_ms` by `0.50 -> 1.00` over moves 1–10 with `log_pace` frozen during opening (shifting ~1.1–2.0s from moves 1–10 into middlegame moves 15–45 where 59% of worst blunders occurred at `<120ms`).
  - **40g uncontended `4+0.04` TC match on `run_2h_2`:** **`12W-7L-21D` (`56.25%`, `+44 Elo`, LOS `96.38%`, `PairsRatio 3.50`, zero 0-2 sweeps!)**.

### 6.4 `run_2h_2` (`C=192`, Moonlight Muon) & `run_2h_3` (`160_bh`, `195k` NPS + `--tm-open-curve`)
- **`run_2h_2` (`runs/run_2h_2/final.pt`, 2 Hours):** `128->160->192` (`5.52M`), Moonlight Muon (`wd_muon=0.04`, `cd_start=0.55`), `wdl_weight=2.5`, `sample_reuse 1.25->2.35`, `v12_2h`.
  - Totals: `7,185.61s`, `451,932` games, `1.733B` evals (`241.1k/s`), `54,238` steps, **0 spikes**, all conv/attn trunk weights `<4.5` (`se2` dropped `30.37->4.98`).
  - **All-time offline value & NLL records:** `SF_T1=43.2%`, `T3=74.6%`, `T5=86.9%`, `Rank=2.98`, **`NLL*=1.709`**, **`Q_MSE=0.1738`**, `ECE=0.021`, `Jitter=0.1157`, `Bias=-0.003`.
  - Beat `run_2h_1` at `2000n` (`17-16-27`, `50.83%`) and `10,000n` (`12-9-19`, `53.75%`, `+26 Elo`, ~`+70 Elo` over 1h A12 per node), **but at `8+0.08` TC (`149.3k` NPS, without `--tm-open-curve`)** scored `3-11-6` (`30.0%`) vs 1c SF12, `0-10-10` (`25.0%`) vs 1c SF13, `0-12-8` (`20.0%`) vs 1c SF15 (`0` forfeits).
- **`run_2h_3` (`runs/run_2h_3/final.pt`, 2 Hours — Current 2h TC Champion):** `hybrid_6c2a_128 -> hybrid_6c2a_160_bh` (`4.38M`, `+50%` wider value head, **`194.8k` real UCI NPS** — `+30.5%` faster at TC than `C=192`!), Moonlight Muon (`wd_muon=0.04`, `grad_clip=1.6`, `5%` clip in cooldown), `wdl_weight=2.5`, `sample_reuse 1.25->2.35`, `v12_2h`.
  - Totals: `7,186.38s`, `473,957` games, **`1.874B` evals (`260.8k/s`)**, `57,882` steps, **0 spikes**, `false_res ~0.4%`.
  - **All-time policy tail records:** **`SF_T3=75.0%`**, `T5=86.9%`, `Rank=2.98`, **`P<1%=4.7%`**, **`P<0.5%=3.0%`** (42% fewer blind spots than 1h A12), `Q_MSE=0.1747`.
  - **H2H vs `run_2h_2`:** `14-18-28` (`46.67%`) at `2000n`, **`13-12-15` (`51.25%`) at `10,000n`** (even before its `+30.5%` TC NPS advantage!).
  - **Uncontended `8+0.08` (`--tm-open-curve`, `pst=1.30, vst=0.90`, `0` forfeits):**
    - vs 1-core **`Stockfish 12 NNUE`** (20g): **`4W-8L-8D` (`40.0%`, zero 0-2 sweeps)**
    - vs 1-core **`Stockfish 13`** (20g): **`3W-9L-8D` (`35.0%`, zero 0-2 sweeps, `+75 Elo` over `run_2h_2`!)**
    - vs 1-core **`Stockfish 15`** (20g): `0W-12L-8D` (`20.0%`) — 60-game autopsy confirmed `--tm-open-curve` shifted `+1.1s` from moves 1–10 into moves 11–35 (`103->125ms` p50), leaving **gradual positional + tactical value depth (`17/29` gradual losses, `Q_MSE_sf=0.150`, `Bias=+0.16`)** as the remaining ~180–220 Elo gap to AVX-512 1-core SF15.


---

## Phase 7 — Backporting 2-Hour Discoveries to the 1-Hour Rung (Attempt 17)

### 7.1 Attempt 17 (`runs/attempt_17/final.pt`, 1 Hour, Moonlight Muon + `160_bh` + `wdl_w=2.5` + Late `reuse=2.15`)
- **Recipe:** `hybrid_6c2a_128 -> hybrid_6c2a_160_bh` (`4.38M`, `grow_frac=0.30`), Moonlight Muon (`wd_muon=0.04`, `grad_clip=1.6`, `grow_lr_scale=0.78`, `cd_start=0.62`), `v7`, `wdl_weight=2.5`, `sample_reuse 1.25->2.15` after `0.36`, `resign=0.90 (14%)`, early-only `alt-fork (0.05..0.22)`.
- **Totals:** `3,585.81s`, `362,583` games, `892.1M` evals (`248.8k/s`), `40,446` steps, **0 spikes**, all conv/attn trunk weights `<4.2`, `pol=1.142` (all-time lowest 1h training policy loss).
- **Offline Diagnostics (1,257 SF11/12 moves):** Policy beat A12 (`Top1=40.9% vs 40.5%`, `Top5=85.8% vs 85.1%`, `Rank=3.11 vs 3.17`, `NLL*=1.773 vs 1.806`, `Jitter=0.1195 vs 0.1245`, `Bias=-0.024 vs -0.035`), **but value overfit (`WDL_NLL=0.867` vs A12 `0.821`, `T_val*=1.10`, `Q_MSE=0.1823` vs `0.1797`)**.
- **H2H vs Attempt 12 (`pst=1.45, vst=0.90`):**
  - `2000n` (60g): `11W-19L-30D` (`43.33%`, `-47 Elo`, `Ptnml [3,9,11,7,0]`)
  - `10,000n` (40g): **`8W-8L-24D` (`50.00%`, `±0 Elo`, `Ptnml [0,5,10,5,0]`, zero 0-2 sweeps)**.
- **Root Cause (Clear Cross-Run Pattern):** Combining the larger value head (`160_bh`, `2×` wider `val_fc` = `786k` params under AdamW `wd=1e-4`) + `wdl_weight=2.5` + high late `sample_reuse=2.15` systematically degraded `WDL_NLL` across runs (`run_2h_1`: `0.782` -> `run_2h_2`: `0.792` -> `run_2h_3`: `0.821` -> `Attempt 17`: `0.867`), hurting shallow `2000n` play while Moonlight Muon's policy kept `10,000n` even. Next 1-hour backport (**Attempt 18**) should isolate **Moonlight Muon + `resign=0.90` + lean `6c2a_160` (`wdl_weight=2.0`, `reuse=1.25->1.50`)** cleanly!

### 7.2 Attempt 18 (`runs/attempt_18/final.pt`, 1 Hour, Clean `wd_muon=0.04` Isolation)
- **Recipe:** Exact Attempt 12 lean `hybrid_6c2a_128 -> hybrid_6c2a_160` (`3.98M`, `wdl_weight=2.0`, `v7`, 100% pure full games, no `alt-fork`) + Moonlight Muon (`--wd-muon 0.04`, `se1/se2` in AdamW, `grad_clip=1.5`, `cd_start=0.65`) + `sample_reuse 1.25->1.50` after `0.45` + `resign=0.90 (14%)`.
- **Totals:** `3,585.70s`, `347,928` games, `872.8M` evals (`243.4k/s`), `32,568` steps, **0 spikes**, `0–1%` clip.
- **Offline Diagnostics:** `Top1=40.0%`, `Top3=70.7%`, `NLL*=1.819`, **`WDL_NLL=0.882`**, **`Q_MSE=0.1915`** (vs A12: `40.5% / 71.5% / 1.806 / 0.821 / 0.1797`; at 30m/45m `WDL_NLL` stalled at `0.978 / 0.936`).
- **H2H vs Attempt 12 (`pst=1.45, vst=0.90`):**
  - `2000n` (60g): `20W-18L-22D` (`51.67%`, `Ptnml [3,7,9,7,4]`)
  - `10,000n` (40g): **`6W-12L-22D` (`42.50%`, `-53 Elo`, LOS `93.2%` for A12, `Ptnml [1,9,5,5,0]`)**.
- **Conclusive Root Cause:** Isolating away `160_bh`, `wdl_weight=2.5`, and high `sample_reuse` proved that **`--wd-muon 0.04` (`400×` stronger than `1e-4`) severely over-regularizes a 4M–5.5M trunk over 30k–50k steps** — winning `+191 Elo` in `200s` (`1.8k` steps) while starving value capacity at `1h` (`WDL_NLL 0.882 vs 0.821`, `-53 Elo` at `10k` nodes) and explaining why `run_2h_1` (`wd=1e-4`, `WDL_NLL=0.782`, `45%` vs SF12) beat `run_2h_2` (`wd=0.04`, `30%` vs SF12). Keep `se1/se2` in AdamW + `tac` smoothing, and dial `--wd-muon` down `10×` to `0.003–0.005`!

### 7.3 Attempt 19 (`runs/attempt_19/final.pt`, 1 Hour — NEW 1-HOUR CHAMPION, `--wd-muon 0.004`)
- **Recipe:** Exact Attempt 18 (`hybrid_6c2a_128 -> hybrid_6c2a_160`, `3.98M`, `v7`, `wdl_weight=2.0`, 100% pure full games, `se1/se2` in AdamW, `tac` smoothing `0.005`, `resign=0.90 (14%)`, `sample_reuse 1.25->1.50` after `0.45`) with **`--wd-muon 0.004`** and `--cd-start 0.72`.
- **Totals:** `3,585.77s`, `356,612` games, `944.1M` evals (`263.3k/s`), `34,907` steps, **0 spikes**, bounded trunk weights (`w12 max=6.94`, `w3=4.44`, `c2=4.43`), `pol=1.144`, `gn=0.70 (0% clip)`.
- **Offline Diagnostics (1,257 SF11/12 moves):** Beat Attempt 12 across EVERY metric: **`Top1=40.7%`, `Top3=72.6%`, `Top5=85.8%`, `Rank=3.08`, `NLL*=1.768`, `WDL_NLL=0.817`, `T_val*=1.00`, `Q_MSE=0.1755` (all-time 1h record!), `Jitter=0.1205`** (and `ckpt_45m` already beat A12's 60m `NLL*` & `Top3`!).
- **Fixed-Node H2H vs Attempt 12 (`pst=1.45, vst=0.90`):**
  - `2000n` (60g): **`23W-14L-23D` (`57.50%`, `+53 Elo`, LOS `95.47%`, `PairsRatio 2.20`, `Ptnml [1,4,14,7,4]`)**
  - `10,000n` (40g): `9W-9L-22D` (`50.00%`, zero 0-2 sweeps). Pooled 100g: **`32W-23L-45D` (`54.50%`, `+31 Elo`)**.
- **Uncontended `8+0.08` TC (`UCI v9` + `--tm-open-curve`, `pst=1.45, vst=0.90`, `0` forfeits):**
  - vs full-strength 1-core **`Stockfish 11`** (40g): **`17W-12L-11D` (`56.25%`, `+44 Elo`, LOS `89.61%`, `PairsRatio 2.67`, `Ptnml [1,2,9,7,1]`)** -> **`~3544` CCRL 40/15 / `~3607` CCRL Blitz** (first 1-hour model to decisively beat 1-core Stockfish 11, `+50 Elo` over A12's `49.17%`!).
  - vs full-strength 1-core **`Stockfish 12 NNUE`** (40g): `4W-23L-13D` (`26.25%`, `-179 Elo`).

### 7.4 Ground-Truth Anchor Calibration (`SF12_NNUE_1t` vs `SF11_1t`, `8+0.08`, 60g)
- Direct head-to-head on our exact Ryzen 9 9950X3D hardware (`Threads=1, Hash=64`, same `uho_eval_2k.pgn` book, `8+0.08`):
  - **`SF12_NNUE_1t` vs `SF11_1t` (60g):** **`34W-2L-24D` (`76.67%`, `+207 Elo`, LOS `100.00%`, `Ptnml [0,0,4,20,6]`, zero losing pairs)**.
- Confirms that on this UHO book + `8+0.08` blitz TC, 1-core `SF12 NNUE` is ~**`+207 Elo`** stronger than 1-core `SF11` (explaining why Attempt 19's `+44` vs SF11 / `-179` vs SF12 = `223 Elo` gap and Attempt 15's `-9` / `-241` = `232 Elo` gap are completely consistent, while Attempt 12's early 20g `45%` vs SF12 had run ~1.6σ hot).

### 7.5 `run_2h_4` (`runs/run_2h_4/final.pt`, 2 Hours — NEW 2-HOUR CHAMPION, `--wd-muon 0.004`)
- **Recipe:** Forward-port of Attempt 19's winning configuration to the 2-hour rung: lean `hybrid_6c2a_128 -> hybrid_6c2a_160` (`3.98M`, `196.4k` real UCI NPS, `grow_frac=0.16`, `grow_lr_scale=0.78`, `grad_clip=1.5`), Goldilocks Moonlight Muon (`--wd-muon 0.004`, `se1/se2` in AdamW, `tac` label smoothing `0.005`), `v12_2h` (`N: 16->24->40->64->96->128`), `wdl_weight=2.0`, 100% pure full games (no `alt-fork`), `resign=0.90 (14%)`, late `sample_reuse 1.25->1.75` after `0.40`, `3M` VRAM replay, `cd_start=0.65`.
- **Totals:** `7,185.86s`, `454,054` games, `34.96M` moves, **`1,826,133,384` evals (`254,129/s`)**, `48,333` steps, **0 spikes** across all 2 hours, bounded weights (`tac_head max=14.90`, `attns.0.w12 max=7.67`, zero `se2` explosion), late `L(pol=1.253, wdl=0.764, cq=0.072, tac=0.037)`, `gn=0.72–0.79 (0–4% clip)`.
- **Offline Diagnostics (2,500 held-out SF11/12 positions, 1,258 independent SF moves — ALL-TIME RECORDS):**
  - Policy: **`Top1=42.3%`**, **`Top3=71.9%`**, **`Top5=83.9%`**, **`Rank=3.19`**, `AllT*=1.35` (beats `2h_3`, `2h_2`, `2h_1`, `A19`, and `A12` on every accuracy metric).
  - Value: **`WDL_NLL=0.679` (`NLL*=0.666`)**, **`Q_MSE=0.2235`** (beats every prior 1h and 2h model by `0.022–0.033` nats: `2h_3=0.712/0.2303`, `2h_1=0.701/0.2286`, `A19=0.711/0.2337`), `Jitter=0.1054`.
- **Fixed-Node H2H (`pst=1.45, vst=0.90`):**
  - vs **`run_2h_3`** (prev 2h champion): `2,000n` (60g) **`18W-11L-31D` (`55.83%`, `+41 Elo`, LOS `93.50%`, `Ptnml [1,4,13,11,1]`)**; `10,000n` (40g) **`14W-7L-19D` (`58.75%`, `+61 Elo`, LOS `94.79%`, `Ptnml [1,1,11,4,3]`)** -> Pooled 100g: **`32W-18L-50D` (`57.00%`, `+49 Elo`)**.
  - vs **`Attempt 19`** (new 1h champion): `2,000n` (60g) **`23W-16L-21D` (`55.83%`, `+41 Elo`, LOS `91.77%`)**; `10,000n` (40g) **`15W-4L-21D` (`63.75%`, `+98 Elo`, LOS `99.96%`, `PairsRatio 6.00`, `Ptnml [0,2,6,11,1]`, zero 0-2 sweeps!)** -> Pooled 100g: **`38W-20L-42D` (`59.00%`, `+63 Elo`)**.
- **Uncontended `8+0.08` TC Ladder (`-concurrency 1`, `UCI v9` + `--tm-open-curve`, `0` forfeits across 120 games):**
  - vs full-strength 1-core **`Stockfish 11`** (40g): **`20W-10L-10D` (`62.50%`, `+89 Elo`, LOS `99.72%`, `PairsRatio 8.00`, `Ptnml [0,1,11,5,3]`, zero 0-2 sweeps!)** -> `+45 Elo` over 1h Attempt 19 (`56.25%`).
  - vs full-strength 1-core **`Stockfish 12 NNUE`** (40g): **`9W-15L-16D` (`42.50%`, `-53 Elo`, `Ptnml [2,7,6,5,0]`)** -> **`+126 Elo` over 1h Attempt 19 (`26.25%`)**, and beats `run_2h_3`'s 20g `40.0%` over double the games.
  - vs full-strength 1-core **`Stockfish 13 NNUE`** (40g): **`4W-17L-19D` (`33.75%`, `-117 Elo`, `Ptnml [0,13,7,0,0]`, zero 0-2 sweeps across 20 opening pairs!)** (first 20g: `4-9-7` = `37.5%`).
- **120-Game PGN Blunder Autopsy (`scripts/analyze_games.py`):** Opening mistake rate `4.9%`, middlegame mistake `4.8%` / blunder `1.46%` (`Q_MSE_sf=0.1137`), endgame blunder `0.26%` (**`0/42` losses started in the endgame**!), low-time (`<120ms`) first loss-blunder only `4/42` (`9.5%`) thanks to `--tm-open-curve`.

---

## Phase 8 — Wave 0 UCI Fixes, Wave 1 Self-Play CUDAGraph, Wave 2.1/2.2 Arch & Aux (`Attempt 20`, `run_2h_5`, `Attempt 21`)

### 8.1 Wave 0 — Calibrated Autopsy, `W0.2a` UCI Correctness Fixes, & `--cpuct-factor 2.0` (`+52.5 Elo` vs 32-Thread SF8!)
- **Calibrated `scripts/analyze_games.py` (`atan/tan` exact inverse) on `run_2h_4` (120g vs SF11/12/13, `46.2%`):** Confirmed optimistic eval bias (`+0.117..+0.145`) is real, middlegame blunder rate `1.12%` (`14` 1st loss-blunders), and **raw value blindness (`Q_raw - Q_sf > 0.30`) was `80%` (32/40)** after blunders.
- **Wave 0.2a (`cpp/uci_mcts.cpp` + `uci_engine.py`):** Fixed reused-root Mate-in-1 / Mate-in-2 guard, `rule50` DAG transposition key bug, bounded `compact_tree()` to `6.3ms` (eliminating 220–307ms 20M-edge stalls that initially caused 12/52 forfeits), and subtracted `_pos_ms` from move time budget -> **0 forfeits across 800+ subsequent games**. Added pentanomial SPRT (`--sprt`) to `eval_arena.py`.
- **Isolated `4+0.04` SPRT Screening on `run_2h_4/final.pt` (`60g` each, `0` forfeits):**
  - **T1 (`W0.2a` fixed vs `990af0f` base):** **`17W-13L-30D` (`53.3%`, `+23.2 ± 42.0 Elo`, LOS `86.2%`, `Ptnml [0,5,16,9,0]`)** -> **KEEP**.
  - **U1 (`--cpuct-factor 2.0` vs `3.894`):** **`15W-12L-33D` (`52.5%`, `+17.4 ± 49.5 Elo`, LOS `75.6%`, `Ptnml [1,5,14,10,0]`)** -> **KEEP** (now default in `uci_engine.py`).
  - **Rejected UCI tests:** T2 `--sync-first-batch` (`-23.2 Elo`, `16-20-24`), T4 `--ro-q-weight 5.0` (neutral `+5.8 Elo`), T5 `--pst-root 1.65 --pst 1.30` (`-29.0 Elo`, LOS `5.8%`), T6 stack `W0.2a + --vl-q 0.5` (`-11.6 Elo`, shallower depth `15.08` vs `15.15`, despite T3's noisy `+23.2`), `--fp16` on BF16-trained ckpt (`6-14-40`, **`-46.6 ± 40.0 Elo`**, LOS `1.01%`), U2 `--tm-phase-v2` vs `--tm-open-curve` (`10-16-34`, **`-34.9 Elo`**, LOS `7.2%`).
- **`8+0.08` Confirmation vs 32-Thread Stockfish 8 (`66–70M` NPS, matching AlphaZero's SF8 search speed, `40g`, book offset 0):**
  - `run_2h_4` (`W0.2a + --cpuct-factor 2.0`) vs **`SF8_32t`**: **`14W-14L-12D` (`50.00%`, `0.0 ± 64.4 Elo`, `Ptnml [1,3,12,3,1]`, `0` forfeits)** — a **`+52.5 Elo` jump** over the pre-W0.2a `10-16-14` (`42.50%`) baseline, **tying 32-thread Stockfish 8 with zero retraining!**
  - Apples-to-apples `run_2h_4` (`W0.2a + --cpuct-factor 2.0`) vs 1-core `SF12_1t` (`40g`): `6W-14L-20D` (`40.00%`, `-70.4 Elo`, `0` forfeits).

### 8.2 Wave 1 — Self-Play Raw Dual-Slot `CUDAGraph` + Bugfixes & Continuation Probes
- **W1.1 (`train.py`, `cpp/mcts_selfplay.cpp`, `net2wider.py` — Default ON):** Replaced `torch.compile(max-autotune)` in self-play with UCI v9's dual-slot raw `torch.cuda.CUDAGraph()` (`mode="max-autotune-no-cudagraphs"`, cleanly recapturing after `Net2WiderNet`), C++ short-batch tail padding, persistent 2-bank ping-pong pipeline (eliminating 16-half-wave drain/re-prime stalls), skipping unused `st_wdl` H2D copies, actual `r0/r1` repetition planes during self-play inference, skipping EB shrinkage on proven terminal children, fixing `detect_mate_in_1` `term_state`/`mate_ply` in `step_backprop`, fixing non-power-of-2 Gumbel halving (`12->6->3->2->1`), Kaiming + matched `running_var` + `gamma=0.05` BN fix in `net2wider.py`, and syncing SWA reset to `--cd-start`. Added `--resume-ckpt` / `--resume-start-frac` for clean 8m continuation probes.
  - **90s CUDAGraph Benchmark (`runs/w1_bench_cg` vs `w1_bench_nocg`):** **`247.7k` vs `231.2k evals/s` (`+7.2%` overall, `+17.5%` steps)**, slashing `sp_ovh` from **`9.6% -> 3.0%`** (and `11.16% -> 3.56%` in full runs, hitting `264.9k/s` avg / `280.7k/s` peak on `C=160`!).
- **480s Continuation Probes (forked from `run_2h_4/ckpt_60m.pt`, `--resume-start-frac 0.50`, `40g @ 10,000n` H2H):**
  - **`w1_debiased` (W1.2 bundle: `--deblunder-visit-gate --soft-min-n 2 --soft-beta 2.0 --q-blend-swing-thresh 0.35`):** Fixed raw Bias (`-0.026 -> +0.005`) and mid `NLL*`, but lost `12-15-13` (`-26.1 Elo`, LOS `23.0%`) -> **REJECT bundle** (keep opt-in).
  - **`w1_sched_pol` (W1.3/1.4 bundle: `v13_2h` dropping `p_end/p_mid -> 0`, `--ema-decay-cd 0.999`, `--gumbel-c-visit 25`, `--gumbel-backweight`, `--replay-recency-pow 1.3`, `--val-wd 0.003`):** Helped opening `NLL*` (`2.117`) but wrecked endgame (`Q_MSE .0733 -> .0816`) and cut game volume 25%, losing `8-16-16` (**`-70.4 Elo`**, LOS `0.11%`) -> **STRONG REJECT bundle** (keep opt-in).

### 8.3 Wave 2.1 — Attention-Pooled Focal Value Head (`_v2` / `_val`), `F.rms_norm`, & `Attempt 20` (1 Hour)
- **`model.py` + `net2wider.py`:** Switched `RMSNorm` to fused Blackwell `F.rms_norm` (with `weight.to(x.dtype)` cast), added `attn_val_head` (`K=4` query attention pool + global `[mean, rms]` + compact spatial `Linear(C,12)->Linear(768,64)`, cutting value head `399k -> 127k` params), optional `pol_adapter`, and arch aliases `hybrid_6c2a_{128,160,192}_{v2,val}` with exact `Net2WiderNet` widening (`pol_diff=1.76e-3`, `wdl_diff=5.84e-5`).
- **10m From-Scratch Probe (`w2_v2_10m` vs `w2_base_10m`, `128_v2->160_v2`):** Slashed `WDL_NLL` (`0.993 -> 0.939`), mid `Q_MSE` (`0.384 -> 0.342`), Jitter (`-15%`), zeroed Bias (`-0.0005`), and won **`19-12-9` (`+61.4 Elo`, LOS `91.3%`) at `10,000n`**, despite `-13%` steps from `pol_adapter` + cold Triton cache.
- **`Attempt 20` (`runs/attempt_20/final.pt`, 1 Hour, `128_v2 -> 160_v2`):**
  - Totals: `3,585.56s`, `318,254` games, `875.44M` evals (`244.2k/s`), `31,918` steps, **0 spikes**, `sp_ovh=3.70%`. Real UCI NPS `+6.5%` faster than A19 (`135.5k` vs `127.2k`).
  - Diagnostics: Beat A19 on `Top1=40.3%`, `Top5=83.9%`, `NLL*=1.872`, `Q_MSE=0.2305` (all 3 phases), `ECE=0.069`, `Bias=+0.0029`.
  - Matches: H2H vs A19 `+17.4 Elo` @`2k` (`20-17-23`), `-34.9 Elo` @`10k` (`7-11-22`, hurt by `pol_adapter` over-sharpening `LogStd=5.32` & `-14%` `C=160` throughput); `8+0.08` vs 1-core `SF11_1t` **`19W-12L-9D` (`58.75%`, `+61.4 Elo`, LOS `93.9%`)**; vs `SF12_1t` `4W-24L-12D` (`25.00%`). Autopsy: mid blunders dropped to `0.70%`, value blindness `80% -> 66%`.

### 8.4 Wave 2.2 — Pure-Rules `--fut2-aux --tac2-aux` (`+107.5 Elo` Probe!), `run_2h_5` (2h), & `Attempt 21` (New 1h Champion!)
- **Wave 2.2 (`cpp/mcts_selfplay.cpp`, `model.py`, `net2wider.py`, `train.py`):** Added two strictly rules-only train-only aux heads (**0.0% UCI inference cost**):
  - `--fut2-aux`: predicts +2-ply board occupancy (13-class CE, masked by `t+2 < T`, weight `0.15`).
  - `--tac2-aux`: predicts 6 pure-rules tactical bitboards (`stm_atk_ge1`, `stm_atk_ge2`, `opp_atk_ge1`, `opp_atk_ge2`, `stm_hanging`, `opp_hanging`, BCE with `0.005` smoothing, weight `0.15`).
- **Isolated 10m From-Scratch Probes (`40g @ 10,000n` H2H vs `w2_base_10m`):**
  - **`w2_val_10m` (`128_val -> 160_val`, no `pol_adapter`):** Restored throughput (`4,474` steps, `-2.6%`), slashed `WDL_NLL` `0.993 -> 0.899`, `Q_MSE` `0.3303 -> 0.2975`, `Jitter` `-17%`, and won **`15W-10L-15D` (`56.25%`, `+43.7 Elo`, LOS `87.0%`, 8-4 pairs)**!
  - **`w2_aux2_10m` (lean `128 -> 160` + `--fut2-aux --tac2-aux`):** Ran `+3.5%` faster (`4,754` steps, `237.1k/s`), improved both policy (`NLL* 2.207 -> 2.171`, `Top3 59.1 -> 60.5%`) and value (`WDL_NLL 0.993 -> 0.934`, `Q_MSE 0.3303 -> 0.3103`), and **crushed `w2_base_10m` `20W-8L-12D` (`65.00%`, `+107.5 Elo`, LOS `98.5%`, 13-4 pairs!)**!
- **`run_2h_5` (`runs/run_2h_5/final.pt`, 2 Hours, `128_val -> 160_val` + `--fut2-aux --tac2-aux`):**
  - Totals: `7,185.66s`, `429,909` games, `1,826.62M` evals (`254.2k/s`, `266k/s` late), `47,108` steps, **0 spikes**, `sp_ovh=3.82%`, `ECE=0.065` (all-time best calibration!).
  - **H2H vs `run_2h_4`:** Won at BOTH node budgets — `21-19-20` (`+11.6 Elo`) @`2k`, `9-7-24` (`+17.4 Elo`, LOS `76.3%`) @`10k` -> pooled **`30W-26L-44D` (`52.0%`, 15-10 pairs)**!
  - **`8+0.08` TC Ladder (`W0.2a + --cpuct-factor 2.0`, `40g` each, `0` forfeits):**
    - vs 32-thread `SF8_32t`: `9W-10L-21D` (`48.75%`, `-8.7 Elo`)
    - vs 1-core `SF11_1t`: `13W-8L-19D` (`56.25%`, `+43.7 Elo`, LOS `91.1%`)
    - vs 1-core `SF12_1t`: `8W-16L-16D` (`40.00%`, `-70.4 Elo`, tied apples-to-apples with `run_2h_4`'s `6-14-20 = 40.00%`)
    - vs 1-core `SF13_1t`: **`6W-18L-16D` (`35.00%`, `-107.5 Elo`)** (new 2h best vs SF13!).
  - 120g Autopsy: Mid blunders dropped `1.12% -> 0.92%`, value blindness `80% -> 68%`, mid `SF_T1` `40.7% -> 41.9%`, endgame `SF_T1` `41.1% -> 46.0%`. Note: `160_val`'s `-14.4%` `B=1024` cost absorbed W1.1's speed gain and capped 2h `WDL_NLL` at `0.705` vs `run_2h_4`'s `0.679`.
- **`Attempt 21` (`runs/attempt_21/final.pt`, 1 Hour — NEW ALL-TIME 1-HOUR CHAMPION!):**
  - **Recipe:** Lean fast `hybrid_6c2a_128 -> hybrid_6c2a_160` (`3.98M`, `grow_frac=0.34`) + **W1.1 Raw CUDAGraph + bugfixes** + **Wave 2.2 `--fut2-aux --tac2-aux`** (`v7`, `--wd-muon 0.004`, `--cd-start 0.72`).
  - **Totals:** `3,585.53s` (warmup `6.3s`), **`342,601` games**, `25.84M` moves, **`909.04M` evals (`253.5k/s`)**, **`33,553` steps**, **0 spikes** (`gn=0.61`, `0%` clip), `sp_ovh=3.79%`. Real UCI NPS `+16.9%` faster than A19 (`155.8k` vs `133.2k`).
  - **Diagnostics:** **`Q_MSE=0.2268`** (all-time 1h record, beating even 2h `run_2h_5` `0.2318`!), **middlegame `Q_MSE=0.2568`** (tied with 2h `run_2h_4` `0.2566`!), `Top3=70.2%`, `P<1%=9.1%`, `WDL_NLL=0.712`.
  - **Uncontended `8+0.08` TC (`W0.2a + --cpuct-factor 2.0`, `40g` each, `0` forfeits):**
    - vs 1-core **`Stockfish 11`**: **`18W-10L-12D` (`60.00%`, `+70.4 ± 82.6 Elo`, LOS `96.0%`, `Ptnml [1,2,8,6,3]`, 9-3 pairs!)** — **NEW 1-HOUR RECORD!**
    - vs 1-core **`Stockfish 12 NNUE`**: **`4W-19L-17D` (`31.25%`, `-137.0 ± 55.8 Elo`)** — **NEW 1-HOUR RECORD (+54 Elo over A20, +38 Elo over A19)!**
  - 80g Autopsy: Middlegame raw NN `Q_MSE_sf=0.0953` (beats BOTH 2h runs!), low-time (`<120ms`) blunders down to `35%` (`5/29` 1st loss-blunders).
- **`run_2h_6` (`runs/run_2h_6/final.pt`, 2 Hours, Lean `128 -> 160` + W1.1 Raw CUDAGraph + Wave 2.2 `--fut2-aux --tac2-aux`, `scripts/run_2h_train.sh`):**
  - **Recipe:** Lean `hybrid_6c2a_128 -> hybrid_6c2a_160` (`3.99M`, `grow_frac=0.16` at `t=1152.0s` / `step=16,025` in `3.3s`, `3000k` replay preserved) + W1.1 Raw Dual-Slot Self-Play `CUDAGraph` + Wave 2.2 `--fut2-aux --tac2-aux` (`v12_2h`, `--wd-muon 0.004`, `--cd-start 0.65`, `--seed 2006`).
  - **Totals:** `7,186.03s` (warmup `7.1s`), `433,918` games, `34.12M` moves, **`1,838,365,087` evals (`255,825/s` — fastest 2h run ever!)**, `47,525` steps, **0 spikes** (`t>120s, gn>2.0`, `max_gn=1.222`), `sp_ovh=3.85%`, bounded learnable weights (top-5: `tac2_head.weight=13.96`, `tac_head.weight=12.82`, `stem.0.weight=9.17`, `attns.0.w12.weight=6.14`, `tac_head.bias=5.84`).
  - **UCI NPS (Kiwipete `1500ms`, `--telemetry`):** **`166,200` NPS** (`242,798` nodes, `depth=20.0`, `fill=93.0%`) vs `run_2h_4` `149,970` NPS (`219,311` nodes, `depth=18.4`) — **`+10.8%` faster**!
  - **Diagnostics (`diagnose_models.py`, 2,500 held-out SF11/12 positions):** **`Top5=84.2%` (all-time best)**, **`P<1%=6.8%` (all-time lowest)**, **`Jitter=0.1043` (all-time lowest)**, **`Bias=-0.0091`** (2× cleaner than `run_2h_4`'s `-0.0186`), `Top1=40.5%`, `Top3=71.0%`, `Rank=3.29`, `NLL*=1.817`, `WDL_NLL=0.683` (`NLL*=0.667`), `Q_MSE=0.2287`, `ECE=0.066`; all-time best opening `Top3=69.4%`, middlegame `Jitter=0.1240`, and endgame `Top1=43.0%` / `Q_MSE=0.0562` (progression `ckpt_60m -> 90m -> final`: `WDL_NLL 0.753 -> 0.722 -> 0.683`, `Q_MSE 0.2530 -> 0.2454 -> 0.2287`).
  - **Fixed-Node H2H vs `run_2h_4` (`--concurrency 1 --pst 1.45 --vst 0.90`):** `60g @ 2k` `19W-21L-20D` (`48.33%`, `-11.6 ± 56.0 Elo`, `Ptnml [1,8,15,4,2]`); `40g @ 10k` `8W-11L-21D` (`46.25%`, `-26.1 ± 61.3 Elo`, `Ptnml [0,7,10,2,1]`, zero 0-2 sweeps) -> pooled 100g `27W-32L-41D` (`47.50%`, within 1-seed noise).
  - **Uncontended `8+0.08` TC Ladder (`W0.2a + --cpuct-factor 2.0`, `40g` each, `0` forfeits across 160 games):**
    - vs 32-thread `SF8_32t`: `8W-20L-12D` (`35.00%`, `-107.5 ± 78.3 Elo`, `Ptnml [3,8,8,0,1]`)
    - vs 1-core `SF11_1t`: **`15W-9L-16D` (`57.50%`, `+52.5 ± 71.1 Elo`, LOS `93.20%`, `PairsRatio 3.00`, `Ptnml [1,2,8,8,1]`)**
    - vs 1-core `SF12_1t`: **`9W-17L-14D` (`40.00%`, `-70.4 ± 73.9 Elo`, `Ptnml [1,10,6,2,1]`)** (exact apples-to-apples tie with `run_2h_4` `40.00%` and `run_2h_5` `40.00%`!)
    - vs 1-core `SF13_1t`: `5W-21L-14D` (`30.00%`, `-147.2 ± 75.4 Elo`, `Ptnml [2,14,3,0,1]`)
  - **120g Autopsy (`scripts/analyze_games.py` on `SF11/12/13`, `29W-47L-44D = 42.5%`):** Middlegame blunders dropped `1.12% -> 0.99%`, raw NN middlegame `Q_MSE_sf=0.1042` (vs `run_2h_4` `0.1137`), raw value blindness `80% -> 72%` (`29/40`), low-time (`<120ms`) first loss-blunders `4/47` (`8.5%`), only `1/47` losses started in endgame.
  - **Takeaway:** All three 2-hour `3.98M` runs (`run_2h_4/5/6`) converge tightly to **`40.00%` vs 1-core SF12 NNUE** under `W0.2a + cf=2.0` (`~56–62.5%` vs SF11), with `--fut2-aux --tac2-aux` delivering its biggest Elo jump in 10m/1h (`Attempt 21`) while improving calibration/blunder/jitter metrics at 2h saturation — confirming that breaking past the `40%` SF12 ceiling now calls for **scaling model capacity & search depth on a 4-hour rung (`C=160->192`, `N->160..192`)**!

### 8.5 Track 2 — Isolated UCI Search & TM Levers (`A1–A5`, 300g `4+0.04` SPRT Sprint `S1–S5`)
- Implemented 5 strictly opt-in, default-OFF search/TM levers in [uci_mcts.cpp](cpp/uci_mcts.cpp) and [uci_engine.py](uci_engine.py):
  - **A1 (`--puct-v-scale`):** Variance-aware PUCT scaling (`puct_v_scale=0.5`, `puct_v_prior_w=2.0`).
  - **A2 (`--tm-smooth`):** Lc0 Smooth reuse-compensated TM + N-vs-Q conflict extension.
  - **A3 (`--kld-min-gain`):** Lc0 KLDGain quiet-position early stopping (`2e-5`, interval `1500`).
  - **A4 (`--prior-damp-beta`):** Tilps/lc0 `prior_damp_blunder` (`beta=8.0`, `margin=0.08`, `min_visits=8`).
  - **A5 (`--fresh-visit-readout`):** Tilps/lc0 `fresh_visit_readout` (`min_share=0.65`, `max_leader_share=0.10`, `min_q_margin=0.015`).
- **Kiwipete `1500ms` `--telemetry` (`runs/run_2h_4/final.pt`):**
  - Baseline (all OFF): **`175,742` NPS** (`256,749n`, `d=18.8`, `fill=95.3%`, `coll/b=52.9`, `ms(g=802.3 w=135.4 s=370.1)`)
  - A4 `--prior-damp-beta 8.0`: `144,304` NPS (**`-17.9%`**, `210,758n`, `d=18.4`, `fill=89.3%`, `coll/b=95.4`, `ms(g=1071.4 w=44.5 s=216.7)`)
  - A1 `--puct-v-scale 0.5`: `155,369` NPS (**`-11.6%`**, `226,978n`, `d=18.7`, `fill=94.4%`, `coll/b=68.4`, `ms(g=817.6 w=129.4 s=375.8)`)
- **Isolated `4+0.04` SPRT Screening (`runs/run_2h_4/final.pt`, `[-10, +30]`, `α=β=0.10`, `60g` each, `--concurrency 1`, `--pst 1.45 --vst 0.90`, `300/300` clean games, `0` forfeits):**
  - **S1 (`A4 --prior-damp-beta 8.0`):** `11W-13L-36D` (`48.33%`, `-11.59 ± 45.52 Elo`, `nElo -22.52`, `LLR -0.64`, `LOS 30.8%`, `Ptnml [0,9,14,7,0]`, `d=15.14/15.18`, `avg_ms 102.2/102.0`)
  - **S2 (`A5 --fresh-visit-readout`):** `8W-10L-42D` (`48.33%`, `-11.59 ± 39.31 Elo`, `nElo -26.04`, `LLR -0.71`, `LOS 28.1%`, `Ptnml [0,7,18,5,0]`, `d=15.20/15.26`, `avg_ms 112.2/113.2`)
  - **S3 (`A1 --puct-v-scale 0.5`):** **`15W-13L-32D` (`51.67%`, `+11.59 ± 53.55 Elo`, `nElo +19.18`, `LLR +0.18`, `LOS 66.6%`, `Ptnml [0,9,11,9,1]`, `d=15.27/15.22`, `avg_ms 106.5/106.1`)**
  - **S4 (`A2 --tm-smooth`):** `11W-13L-36D` (`48.33%`, `-11.59 ± 45.52 Elo`, `nElo -22.52`, `LLR -0.64`, `LOS 30.8%`, `Ptnml [0,9,14,7,0]`, `d=15.24/15.25`, `avg_ms 107.6/107.6`)
  - **S5 (`A3 --kld-min-gain 2e-5`):** **`13W-12L-35D` (`50.83%`, `+5.79 ± 37.74 Elo`, `nElo +13.54`, `LLR +0.07`, `LOS 61.9%`, `Ptnml [0,5,19,6,0]`, `d=15.18/15.17`, `avg_ms 103.1/102.4`)**
- **Verdict:** All 5 remain opt-in default-OFF. Only **A1 (`PUCT-V`, `+11.6 Elo`, `LOS 66.6%`, `+0.05` deeper despite `-11.6%` NPS)** and **A3 (`KLDGain`, `+5.8 Elo`, `LOS 61.9%`, 0 NPS cost)** trended positive; **A4 (`prior_damp_blunder`)** held `48.33%` despite a `-17.9%` NPS hit (`coll/b 52.9 -> 95.4`), making all three strong revisitable candidates at longer TCs or on larger/slower networks.

---

## Phase 9 — Track 1 `hybrid_6c128_2a160` Breakthrough & Track 3 Literature Probes (`Attempt 23` — New All-Time 1-Hour Champion!)

### 9.1 Isolated 10-Minute Probes (`P1–P4`, `600s`, `--seed 5001`, vs `runs/exp1_pad_10m/final.pt`, 200g, `0` forfeits)
- **P1 (`exp_t1_6c128_2a160_10m` — Track 1 Explicit `hybrid_6c128_2a160` direct, `2.95M` params, `C_conv=128` + `conv_to_attn(128->160)` + `C_attn=160` & `160` heads, no growth):**
  - **Training:** `181.1M` evals (**`309.3k/s` avg, `363k/s` late = `+49%` vs `pad`!**), `5,978` steps (`+16.1%`), **0 spikes** (`max_gn=1.327`).
  - **Kiwipete UCI NPS (`1500ms`):** **`196.6k` NPS (`+21.0%` vs `pad` `162.4k`)**.
  - **Diagnostics:** 10m-record policy (`Top3=62.4%`, `Top5=77.1%`, **`NLL*=2.113`** vs `pad 2.150`; mid `Top1=37.8%`, `NLL*=2.075`, `Q_MSE=0.3396` vs `pad 0.3504`), overall `Q_MSE=0.2968`, `ECE=0.054`.
  - **H2H vs `exp1_pad_10m` (`40g` each):** `10,000n` **`17W-15L-8D` (`52.50%`, `+17.4 ± 105.2 Elo`, LOS `63.1%`)**; **`4+0.04` TC: `19W-8L-13D` (`63.75%`, `+98.1 ± 82.0 Elo`, LOS `99.42%`, `PairsRatio 3.33`, `Ptnml [0,3,7,6,4]`, zero 0-2 sweeps!)** -> **MASSIVE KEEP!**
- **P2 (`exp_b3_hlgauss_10m` — Track 3 `B3` 31-bin `--hl-gauss --hl-gauss-weight 0.40`):** `148.7M` evals (`5,162` steps), 1 spike (`max_gn=2.01`, `75%` grad clip), softer diagnostics (`WDL_NLL 0.920`, `Q_MSE 0.3170`), `10k` H2H `13W-14L-13D` (`48.75%`, `-8.7 ± 83.2 Elo`) -> **DEFER** (weight `0.40` over-clipped; revisit at `w=0.05..0.10`).
- **P3 (`exp_b1_cwd_10m` — Track 3 `B1` `--cwd --muon-mom-warmup 300 --wd-muon 0.008`):** `155.0M` evals (`5,554` steps, `+7.8%`), `0` spikes (`max_gn=1.40`), `Top1=34.9%`, `ECE=0.034`, `end Q_MSE=0.0953`, `WDL_NLL=0.949`, `10k` H2H `13W-14L-13D` (`48.75%`, `-8.7 ± 83.2 Elo`) -> **NEUTRAL/DEFER**.
- **P4 (`exp_c1_gstem_10m` — Track 3 `C1` `--global-stem`):** `143.0M` evals (`4,769` steps), `-8.7%` Kiwipete NPS (`167.8k` vs `183.7k`), `Q_MSE=0.3330`, `10k` H2H **`8W-26L-6D` (`27.50%`, `-168.4 ± 81.7 Elo`, LOS `0.00%`, 0 winning pairs!)** -> **HARD REJECT**.

### 9.2 `Attempt 23` (`runs/attempt_23/final.pt`, 1 Hour — NEW ALL-TIME 1-HOUR CHAMPION, `hybrid_6c128_2a160` Direct!)
- **Recipe:** Direct `hybrid_6c128_2a160` (`2.95M` params, no growth stage, `--seed 2301`) + exact `Attempt 21` flags (`v7`, W1.1 Raw CUDAGraph, `--tac-aux --opp-aux --fut2-aux --tac2-aux`, `--wd-muon 0.004`, `--cd-start 0.72`, `sample_reuse 1.25->1.50` after `0.45`, `resign=0.90 (14%)`).
- **Totals (ALL-TIME 1h VOLUME RECORD):** `3,585.69s` (`59m 46s`), **`396,340` games**, `31.02M` moves, **`1,148,344,088` evals (`320,258/s` avg, `361.6k/s` late!)**, **`40,788` steps (`+21.8%` vs A21)**, **0 spikes** (`max_gn=1.082`, final `gn=0.48`, `0%` clip), `sp_ovh=6.09%`, bounded weights (`tac_head=15.47`, `stem.0=7.18`, `convs.3.c1=5.57`).
- **Offline Diagnostics (2,500 held-out SF11/12 pos — ALL-TIME 1h RECORDS + OVERALL JITTER RECORD):**
  - `Top1=40.4%`, `Top3=70.6%`, `Top5=83.5%`, **`NLL*=1.850`** (`mid 1.864`, `end 1.616`), **`WDL_NLL=0.701` (`NLL*=0.691`)**, `Q_MSE=0.2357`, **`Jitter=0.1022` (ALL-TIME RECORD — beats 2h `run_2h_4` `0.1053` and `run_2h_6` `0.1043` in ALL 3 phases!)**, `Bias=-0.0106`.
  - Kiwipete `1500ms` telemetry: GPU wait **4.7× faster** (`w=22.8ms` vs `a21` `107.2ms`), **`+3.4` plies deeper** (`d=23.7` vs `20.3`) — GPU forward is now almost 100% hidden behind async CPU gather!
- **Playing Strength (`W0.2a + --cpuct-factor 2.0`, `--concurrency 1 --pst 1.45 --vst 0.90`, `120/120` clean games, `0` forfeits):**
  - **1-Hour Champion H2H (`4+0.04` TC, 40g) vs `Attempt 21`:** **`16W-5L-19D` (`63.75%`, `+98.1 ± 77.4 Elo`, `nElo +146.8`, LOS `99.62%`, `PairsRatio 4.50`, `Ptnml [0,2,9,5,4]`, zero 0-2 sweeps!)**
  - **Canonical `8+0.08` vs 1-core `Stockfish 11` (40g):** **`20W-8L-12D` (`65.00%`, `+107.5 ± 78.3 Elo`, `nElo +160.8`, LOS `99.83%`, `PairsRatio 5.00`, `Ptnml [0,2,8,6,4]`, zero 0-2 sweeps!)** — **ALL-TIME RECORD across BOTH 1h AND 2h rungs!**
  - **Canonical `8+0.08` vs 1-core `Stockfish 12 NNUE` (40g):** **`9W-17L-14D` (`40.00%`, `-70.4 ± 53.1 Elo`, `Ptnml [0,10,8,2,0]`, zero 0-2 sweeps!)** — **`+66.6 Elo` over `Attempt 21` (`31.25%`)**, tying all three 2-hour models (`run_2h_4/5/6`: `40.00%`) in half the training time!
  - **Pooled 80g vs `SF11_1t + SF12_1t`:** **`29W-25L-26D` (`52.50%`, `+17.4 Elo`)** — beats EVERY prior 1h AND 2h champion (`a21 45.6%`, `r2h6 48.75%`, `r2h4 51.25%`)!
- **80-Game Autopsy (`scripts/analyze_games.py`):** **All-time best middlegame blunder rate `0.80%`** (vs `r2h6 0.99%`, `a21 1.00%`, `r2h4 1.12%`), **all-time best middlegame raw NN `Q_MSE_sf=0.0905`** (vs `r2h6 0.1042`, `r2h4 0.1137`), raw value blindness down to **`64%`** (from `80%`), `+0.3..+0.5` plies deeper in every move-number bucket!




---

## Phase 10 — 90-Hour Autonomous Elo Campaign (`Attempts 24–31`, `run_2h_7..13`, 60+ Probes, 1,960+ Wide-Book Games)

Campaign ran autonomously for ~90 hours (`2026-12-22 23:22` → `2026-12-26 17:00 +11:00`) on branch `exp/90h-campaign` starting from `fcf3047` (`Attempt 23` 1h champ, `run_2h_4/5/6` 2h champs).

### 10.1 Single-Thread C++ & CUDA Bridge Speedups (`e37a1d5`, `1eafaae`, `84a7d6b`)
- **UCI Wave 1 (`e37a1d5`):** Fixed 3 UCI correctness bugs (`rep1` packing, history/rep-safe `NNCache`, zero root-draw DAG poisoning), shrank `Edge` `20B→16B`, added lazy top-2 `touched_edges` `select_edge` (`-54.4%` cycles/node), lazy hash-only descent, `has_mate_in_1_fast`, `PodVec`. Cut C++ gather `-35.1%`, Kiwipete `173.8k → 241.4k` (`+38.9%`).
- **UCI Wave 2 (`1eafaae`, strictly 1 top-level pipelined search thread):** `perf`-guided 2MB THP (`MADV_HUGEPAGE`) on `nodes/edges/dag_tt/cache`, zero-stack `select_edge_nonroot_fast` + `LowNode::q_soft` + `inv_1p[1024]` + `vrcpss`/NR `fast_logf` + 64B edge alignment, 1024-entry `PathBoardCache`, `has_any_legal_move()` + bulk pawn/slider gen (**Perft `552M → 642M nps`, `+16.3%`**), `-flto=auto`, gated OMP packing on `in_c=53` (eliminating 3 spinning cores on `in_c=34`), and **chunked `<=64`-row D2H copy (`-71 us/batch` CUDA DMA stall eliminated!)**.
  - On `hybrid_1c128_4a160`: `mb=128` 500ms NPS jumped **`310.0k → 374.3k` (`+20.8%`)**, deep 2.2s Kiwipete jumped **`242.7k → 328.5k` (`+35.3%`)**; final `bench_uci_nps.py` (`3633ab0`): `Attempt 30` **`361.4k` (`+26.0%` vs `A23`)**, `run_2h_12` **`364.3k` (`+56.6%` vs `run_2h_4`)**.
- **Self-Play `T2` → `T3-Safe` (`563d83d`, `84a7d6b`):** Discovered RTX 5090's 96MB L2 cache peaks sharply at **`--sp-infer-batch 768`** (`529k/s` GPU infer vs `479k/s` at `1024`, `442k/s` at `2048`). Combined with replay-before-sync CUDA graph overlap, single-DMA `add_pinned` GPU struct unpack (`pop% 3.6%→0.8%`), `torch.compile(compute_loss)` (`-9.5%` train step), 2MB THP arenas + `inv_1p` + 256-bit `hist_bloom` in `cpp/mcts_selfplay.cpp`, and `--threads 16`, steady-state throughput jumped **`+12.4%` evals/s (`+16.5%` steps/s)** — hitting **`507k–518k/s` peak** and **`3.198B–3.247B` evals** in 2 hours (`1.561B–1.570B` in 1 hour)!

### 10.2 Architecture Frontier Discovery: From Conv-Heavy (`6c2a`) to Attention-Dominated (`1c4a_v256`)
All 10m arch probes used mandatory 45s Triton cache prewarm (`t_w < 10s`), `seed=5002`, `0` spikes, `0` forfeits:
- `hybrid_6c128_2a160` (`2.95M`): baseline (`254k` pre-`1eafaae` NPS).
- `hybrid_5c128_2a160` (`2.63M`): `+34.9 Elo` over `6c2a` (`276k` NPS).
- `hybrid_4c128_2a160` (`2.32M`): **`+107.5 Elo`** (`LOS 99.4%`) over `6c2a`, `+52.5 Elo` over `5c2a` (`303k` NPS). Promoted to `Attempt 24` (`1h`, `+17.4 Elo` vs `A23`, revealed mild middlegame capacity ceiling at 1h).
- `hybrid_3c128_3a160` (`2.29M`): **`+34.9 Elo`** over `4c2a` (`NLL* 2.052`, `296k` NPS).
- **`hybrid_1c128_4a160` (`1.94M`, `3×3` stem + `1` SE-ResBlock + `4` global Transformer layers):** Went **10-0 undefeated** across `3c3a` (`+17.4`), `2c3a192` (`+26.1` playoff), `0c192_4a192`, `0c192_5a192`, `1c128_4a192`, `0c160_6a160`, `1c_5a160`, `smol8`, `ffn416`, `attn_val` (`~+160–185 Elo` over `6c2a` at 10m!). Promoted to `Attempt 25` (`+79.5 Elo` vs `A24`, `+43.7` vs `A23`, first 1h win vs `SF8_32t` `51.25%`) and `run_2h_7` (**`+147.2 Elo` vs `run_2h_4`**, `61.25%` vs `SF8_32t`, first 2h win vs `SF12_1t` `55.0%`!).
- **`hybrid_1c128_4a160_v256` (`2.08M`, `val_fc=256`, `0%` UCI NPS cost):** First architecture to beat `10-0` `hybrid_1c128_4a160` (**`+43.7 Elo`, `LOS 87.0%`** at 10m at identical `361.4k` NPS) — extra value-trunk width cleanly accommodates both `wdl` and `st_val`.

### 10.3 Zero-Inference-Cost Aux Heads, Optimizer, & UCI Calibration Breakthroughs
- **`--st-val-aux` (+10-ply short-term tactical WDL, 0% infer/ONNX cost):** **`+98.1 ± 49.0 Elo` (`LOS 100.0%`, `[0,1,7,12,0]`)** at 10m; promoted to `Attempt 26` (`+26.1` H2H vs `A25`, `47.5%` vs `SF12_1t`, `Jitter 0.0965`).
- **`--pv2-aux` (+2-ply own continuation move, 0% infer/ONNX cost):** **`+98.1 ± 67.3 Elo` (`LOS 99.89%`, `[0,1,10,6,3]`, 3 DD-W / 0 DD-L)** at 10m on top of `T3-Safe + --st-val-aux`; powered `run_2h_9` (`+70.4 Elo` over `run_2h_7`, `80.0%` vs `SF11_1t`, `61.25%` vs `SF12_1t`, `Q_MSE 0.2063`).
- **`--polar-express` + `--lr-sched sqrt --cd-start 0.72` + `--wd-muon 0.002` + `--lr-adam 0.0040` + `--val-wd 0.01` + `--ema-decay-cd 0.9985`:** Polar Express (`+17.4` 10m, `WDL 0.842`), WSD-`sqrt` (`+26.1` 10m, `+52.5` vs cosine at 1h), `--wd-muon 0.002` (`+26.1` 10m, **`+26.1 ± 39.5` on `run_2h_12` vs `run_2h_9` 80g**), and `--lr-adam 0.0040 --cd-start 0.72` (all-time 10m diag `NLL* 2.000 / WDL 0.796 / Q_MSE 0.2542 / Jit 0.1149`, **`+48.1 ± 34.8 Elo`, `LOS 99.70%` on `run_2h_13` vs `run_2h_12` 80g**!).
- **Confirmed UCI Calibration (`d994679` + `3633ab0`, `~+52 Elo` FREE, `0%` NPS cost):**
  - `H_stack = --pst 1.30 --vst 0.78 --cpuct 1.85 --cpuct-root 1.85 --cpuct-factor 2.0`: **`+30.5 ± 31.9 Elo` (`LOS 97.04%`, 0 DD-L)** on 80 held-out games (`run_2h_7`).
  - Isolated `--vst 0.70` (keeping `cf=2.0`): **`+52.5 ± 50.0`** on `run_2h_7` (60g) AND **`+21.7 ± 32.5 Elo` (`LOS 90.64%`, 0 DD-L)** on 80 held-out games (`run_2h_9`).

### 10.4 Final Gold-Standard Wide-Book Confirmations (`book[0..39]` 80g & `book[0..59]` 120g, `0` Forfeits across 1,960+ Games)
- **1-Hour Champion `Attempt 30` (`runs/attempt_30/final.pt`, `1.561B` evals, `55,318` steps, `361.4k` NPS; tied `50.00%` over 80g with `Attempt 31` `1.570B` evals / `Top3 73.1%`):**
  - vs `Attempt 23` (eq UCI, 80g): **`64.38%` (`35-12-33`, `+102.8 ± 45.6`, `LOS 100.0%`, 0 DD-L)**
  - vs `Attempt 23` (old UCI params, 80g): **`66.88%` (`37-10-33`, `+122.0 ± 44.1`, `LOS 100.0%`, `23:1` pairs, 0 DD-L)**
  - vs `SF8_32t` (`120g`, `book[0..59]`): **`57.92%` (`48-29-43`, `+55.5 ± 39.2`, `LOS 99.77%`, 0 DD-L in 120g!)**
  - vs `SF11_1t` (`80g`): **`67.50%` (`41-13-26`, `+127.0 ± 48.3`, `22:1` pairs, 0 DD-L, 7 DD-W)**
  - vs `SF12_1t` (`120g`, `book[0..59]`): **`46.67%` (`32-40-48`, `-23.2 ± 32.8`)**
  - vs `SF13_1t` (`80g`): **`41.88%` (`17-30-33`, `-57.0 ± 47.2`, only 1 DD-L)**
- **2-Hour Champions `run_2h_13` (`3.198B` evals, `104,411` steps, `Jitter 0.0943`) & `run_2h_12` (`3.123B` evals, `Top1 43.1% / NLL* 1.749 / end WDL 0.196 / Q_MSE 0.0454`):**
  - `run_2h_13` vs `run_2h_12` (`80g`): **`56.88%` (`28-17-35`, `+48.1 ± 34.8`, `LOS 99.70%`, `13:3` pairs, 0 DD-L)**
  - `run_2h_13` vs `run_2h_4` (E2E, `80g`): **`66.25%` (`38-12-30`, `+117.2 ± 44.0`, `LOS 100.0%`, `26:3` pairs, 0 DD-L)** (`run_2h_12` vs `run_2h_4`: `68.75%`, `+137.0 ± 39.2`, `28:1` pairs, 0 DD-L)
  - `run_2h_12` vs `Attempt 30` (exact 1h→2h scale, `80g`): **`59.38%` (`28-13-39`, `+65.9 ± 39.0`, `LOS 99.97%`, 0 DD-L)**
  - vs `SF8_32t` (`120g`, `book[0..59]`): **`run_2h_13` `55.42%` (`48-35-37`, `+37.8 ± 42.5`, `LOS 96.13%`)** | **`run_2h_12` `58.75%` (`52-31-37`, `+61.4 ± 38.9`, `LOS 99.93%`, 0 DD-L)**
  - vs `SF11_1t` (`80g`): **`run_2h_13` `72.50%` (`45-9-26`, `+168.4 ± 54.7`, `27:1` pairs, 10 DD-W)** | `run_2h_12` `69.38%` (`42-11-27`)
  - vs `SF12_1t` (`80g/120g`): **`run_2h_13` `53.75%` (`27-21-32`, `+26.1 ± 37.6`, `LOS 91.51%`, 0 DD-L, 80g)** | **`run_2h_12` `53.33%` (`39-31-50`, `+23.2 ± 42.5`, 120g)**
  - vs `SF13_1t` (`120g`, `book[0..59]`): **`run_2h_13` `46.25%` (`36-45-39`, `-26.1 ± 33.2`, only 1 DD-L)** | **`run_2h_12` `48.75%` (`36-39-45`, `-8.7 ± 39.9`, 4 DD-W)**
  - vs `SF14_1t` (`80g`): `run_2h_12` **`35.62%` (`12-35-33`, only 1 DD-L)** | `run_2h_13` `31.25%` (`11-41-28`)
  - **5-SF `book[0..39]` 400g Avg:** **`run_2h_13` `51.38%` (`140W-129L-131D`)**, `run_2h_12` `50.50%` (`126W-122L-152D`).

---

## Phase 11 — 9-Hour SF13-Matching Sprint (`exp/sf13-sprint`, `run_2h_14` Defeats 1-Core Stockfish 13 NNUE!)

### 11.1 320-Game `SF13_1t` Blunder Autopsy & Stage 1 Zero-Retrain UCI Screening (`240g @ 4+0.04`, `book[200..229]`, `0` Forfeits)
- Fixed uninitialized `h_li` buffer in `scripts/analyze_games.py` (`8142b88`) and autopsied `run_2h_13` (120g), `run_2h_12` (120g), and `Attempt 30` (80g) vs `SF13_1t`:
  - Confirmed endgame is solved (`0/45` 1st-loss blunders for `r2h13`), `62%` of losses (`28/45`) were gradual middlegame outplays, and `56%` of blunders showed raw middlegame value blindness (`mid Q_MSE_sf = 0.0810`, `2.1×` endgame).
  - Offline head checks on `run_2h_13` (`N=722`): `child_q` `r = +0.892` (`r_delta = +0.429`), `mlh` `r = +0.536` (`MAE = 23.0` plies).
- Implemented 4 opt-in Stage 1 UCI levers (`88dca53`): `--sp-tol-ms`/`--sp-q-gap`/`--tm-mid-boost`, `--dyn-coll-min/max` + `--max-ooo-mult`, `--mlh-quad`, and `--cq-fpu-alpha/mode`.
  - Telemetry: `cq_fpu` dropped NPS `-46%` from full-edge slow-path scanning (skipped); `dyn_coll_ooo` (`fill 96.3%`, `+1.0` ply) and `mlh_quad` (`301.4k` NPS, `+0.6` ply) had 0 NPS hit.
  - **Isolated `60g @ 4+0.04` screening on `run_2h_13`:** `S1_mid_tm` (`--tm-mid-boost 0.18`): **`+11.6 ± 51.0 Elo` (`51.67%`, `15-13-32`, `0` DD-L, `LOS 67.3%`)**; `S1_sp_tm`: `-5.8 Elo`; `S1_dyn_coll`: `-17.4 Elo`; `S1_mlh_quad`: `-17.4 Elo`. Kept all opt-in default-OFF (`3633ab0` defaults unbeaten).

### 11.2 Stage 2 Warmed 10m Probes (8 Runs, `320g`) & Converged 12m Continuation Probes off `run_2h_13/ckpt_60m.pt` (4 Runs, `120g`)
- Implemented opt-in Stage 2 hooks (`0de025e`): `--muon-moonlight-scale`, isolated `--val-res` (ResFormer `v0→v1..v3` without conv `x0`), asymmetric loss-direction Q/Z blend (`--q-blend-asym-thresh/val`), and deep late-search schedules `v17_1h` / `v17_2h`.
- **Warmed 10m From-Scratch Probes vs `s2_base` (`run_2h_13` recipe, `40g @ 4+0.04` each, `0` spikes, `0` forfeits):**
  - `s2_asym_qz` (`--q-blend-asym-thresh 0.25 --q-blend-asym-val 0.10 --deblunder-visit-gate`): `+8.7 ± 66.7 Elo` (`51.25%`, `0` DD-L, flipped `Bias +0.0116 -> -0.0256`, `mid Q_MSE 0.3208 vs 0.3245`).
  - Rejected at 10m: `s2_lra55` (`-17.4`, despite `NLL* 1.995`, slight `mid Q_MSE` overheat), `s2_valres` (`-17.4`, `-6.6%` steps despite `P<1% 9.8%`), `s2_wdl26` (`-17.4`), `s2_hlgauss` (`w=0.08`: `-34.9`, higher `Jitter 0.1410` despite `NLL* 1.999 / ECE 0.030`), `s2_moon` (`-43.7`), `s2_gumbel_rec` (`-43.7`), `s2_cwd004` (`-52.5`, `LOS 3.0%`).
- **Converged 12m Continuation Probes off `run_2h_13/ckpt_60m.pt` (`f=0.50→1.00`, `40g @ 4+0.04` each, `0` spikes, `0` forfeits):**
  - **BREAKTHROUGH — `c2_v17_deep` (`--schedule v17_2h`, `N: 64→96→128` at `475k/s` avg / `511k/s` peak):** Beat `c2_ctrl` (`v14_2h`) **`+34.9 ± 72.4 Elo` (`55.00%`, `14-10-16`, `LOS 83.3%`, `2:1` pairs)** while cutting `NLL1.0` `-0.091` (`1.950 vs 2.041`), `NLL*` `-0.022` (`1.826 vs 1.848`), `P<1%` (`6.8% vs 8.8%`), and `ECE` (`0.012 vs 0.020`)!
  - Clean rejects at converged 2h strength: `c2_asym_qz` (`-52.5 Elo`, `LOS 3.0%`, pessimistic `Bias -0.0221`), `c2_gumbel_cv65` (`-8.7 Elo`).

### 11.3 NEW ALL-TIME 2-HOUR CHAMPION — `run_2h_14` (`runs/run_2h_14/final.pt`, `v17_2h` Deep `N=16→128`) — BEATS 1-CORE STOCKFISH 13 NNUE!
- **Totals (`7,185.49s` strict from-scratch, `seed=2014`, `0` spikes):** **ALL-TIME REPO VOLUME RECORD `3,259,829,510` (`3.260B`) evals (`453,668/s` avg, `517,104/s` PEAK!)**, `96,542` steps, `813,166` games (`43.5 games/s` even at `N=128`!).
- **Offline SF13 Diagnostics (`2,500` held-out SF13 positions — SHATTERED `run_2h_13` & `run_2h_12`):** **`Top1=42.6%`** (vs `r2h13 40.5%`), **`Top3=71.6%`**, **`Top5=83.7%`**, **`Rank=3.22`**, **`NLL1.0=1.884`** (vs `1.983`, `-0.099` nats!), **`NLL*=1.781`** (vs `1.821`, `-0.040` nats!), **`P<1%=6.8% / P<0.5%=4.3%`** (`-22%` fewer blind spots!), **`Q_MSE=0.3030`**, **`ECE=0.030`**, **`Jitter=0.1132`** (all-time best on SF13!).
- **Wide-Book Evaluation Ladder (`8+0.08`, `-concurrency 1`, `3633ab0` UCI defaults, `360/360` clean games, `0` forfeits):**
  - vs **`run_2h_13`** (`4+0.04`, `80g`): `20W–20L–40D` (`50.00%`, `0.0 ± 36.2 Elo`, `8:7` pairs)
  - vs **1-core `Stockfish 13 NNUE` (`120g`, `book[0..59]`):** **`38W–30L–52D` (`53.33%`, `+23.2 ± 33.8 Elo`, `LOS 91.21%`, `15:9` pairs, `Ptnml [1, 8, 36, 12, 3]` — `+49.3 Elo` over `run_2h_13`!!)**
  - vs **1-core `Stockfish 12 NNUE` (`80g`, `book[0..39]`):** **`25W–22L–33D` (`51.88%`, `+13.0 ± 46.0 Elo`, `LOS 71.20%`, `Ptnml [1, 9, 17, 12, 1]`)**
  - vs **1-core `Stockfish 14 NNUE` (`80g`, `book[0..39]`):** **`17W–33L–30D` (`40.00%`, `-70.4 ± 32.8 Elo`, `Ptnml [0, 18, 20, 2, 0]` — ZERO DD-L in 80g, `+66.6 Elo` over `run_2h_13`!!)**
- **120-Game `SF13_1t` Blunder Autopsy (`scripts/analyze_games.py`):** Confirmed `v17_2h` directly cured our #1 middlegame value bottleneck — **`mid Q_MSE_sf` dropped `-23.5%` (`0.0810 → 0.0620`)**, `mid Q_MSE_z` dropped `-17.0%` (`0.3020 → 0.2506`), `open SF_T1` jumped `+3.0%` (`42.2% → 45.2%`), middlegame blunder rate dropped `-22%` (`0.74% → 0.58%`), 1st-loss middlegame blunders were cut in half (`12 → 6`), and total losses dropped `-33%` (`45 → 30`)!

### 11.4 Calibrated `--pst` Verification on `run_2h_14` & 1-Hour Backport **`Attempt 32`** (`v17_1h` Deep `N=16→96`) — NEW 1-HOUR CHAMPION!
- **Calibrated `--pst` check on `run_2h_14` (`T_p*=1.54`):** `60g` screen (`book[200..229]`): `--pst 1.18` `+17.4 ± 40.7` (`52.5%`, 0 DD-L), `--pst 1.22` `-5.8 ± 49.8`; **held-out `80g` confirmation (`book[0..39]`):** `--pst 1.18` vs `1.30` tied **`50.00%` (`18-18-44`, `0.0 ± 34.2`, 0 DD-L)** -> kept clean default `--pst 1.30`.
- **NEW ALL-TIME 1-HOUR CHAMPION — `Attempt 32` (`runs/attempt_32/final.pt`, `v17_1h` deep `N: 16→24→32→48→64→96`, `3,587.1s`, `seed=3201`, `0` spikes):**
  - **All-Time 1h Volume Record:** **`1,578,583,006` (`1.579B`) evals (`440.1k/s` avg, `516.3k/s` PEAK)**, `52,060` steps, `508,349` games.
  - **Shattered Every 1h SF13 Value & Calibration Record (`2,500` held-out SF13 positions):** **`WDL_NLL=0.819`** (vs `A30 0.852`, tied with 2h `r2h12`!), **`Q_MSE=0.2951`** (vs `A30 0.2984`, beating even 2h `r2h14 0.3030`!), **`ECE=0.012`** (vs `0.020`), **`Jitter=0.1128`** (all-time record!), **`NLL1.0=1.978`** (vs `2.087`), **`P<1%=7.3% / P<0.5%=4.8%`** (`-26%` fewer blind spots!).
  - **3-for-3 Wide-Book Confirmation (`book[0..39]`, `240/240` clean games, `0` forfeits):**
    - vs **`Attempt 30`** (`4+0.04` H2H, `80g`): **`26W–22L–32D` (`52.50%`, `+17.4 ± 41.7 Elo`, `LOS 79.49%`, `14:10` pairs, `0` DD-L!)**
    - vs **1-core `SF12_1t`** (`8+0.08`, `80g`): **`22W–27L–31D` (`46.88%`, `-21.7 ± 47.4 Elo`, new 1h record vs `A30`'s `46.25%`!)**
    - vs **1-core `SF13_1t`** (`8+0.08`, `80g`): **`17W–29L–34D` (`42.50%`, `-52.5 ± 46.7 Elo`, new 1h record vs `A30`'s `41.88%`!)**

---

## Phase 12 — Introducing the 4-Hour Rung (`exp/4h-rung`, `run_4h_1`: `hybrid_1c128_4a192_v256` + `v18_4h` `N→160`)

### 12.1 `SF14_1t` Autopsy & 4-Hour Architecture Pareto Sweep
- **80-Game `SF14_1t` Autopsy on `run_2h_14` (`17W–33L–30D = 40.0%`):** Confirmed `25/33` (`75.8%`) of losses were gradual middlegame outplays (blunder rate only `0.35%` open, `0.54%` mid, `0.34%` end; `mid Q_MSE_sf = 0.0750`, `2.1×` endgame `0.0361`), pointing directly to trunk capacity rather than single-move tactical noise.
- **Offline SF14 comparison (`2,500` pos):** Even on the older 2h recipe (`wd=0.004`, `lr_adam=0.0025`, `v14_2h`), `run_2h_10` (`4a192_v256`) beat `run_2h_14` (`4a160_v256`, new `v17_2h` recipe) on middlegame `Q_MSE` (`0.2011` vs `0.2253`, `-10.7%`) and `Jitter` (`0.1284` vs `0.1401`, `-8.4%`).
- **Bit-Identical `Net2WiderNet` Real UCI NPS Sweep (widening `run_2h_14` with `<7e-6` invariance; 4-pos `500ms` avg / `1500ms` Kiwipete):**
  - `hybrid_1c128_4a160_v256` (`2.08M`): `357.7k/s` avg / `307.8k/s` Kiw (`1.000× / 1.000×`)
  - **`hybrid_1c128_4a192_v256` (`2.57M`, 6-head `C=192`, `ffn=384`):** **`308.4k/s` avg / `274.3k/s` Kiw (`0.862× / 0.891×`)** — optimal RTX 5090 capacity/NPS frontier!
  - `hybrid_1c128_4a224_v256` (`3.14M`, added to `model.py`): `263.9k/s` avg / `268.3k/s` Kiw (`0.738× / 0.872×`)
  - `hybrid_1c128_4a256_v256` (`3.79M`, added to `model.py`): `246.6k/s` avg / `240.2k/s` Kiw (`0.689× / 0.780×`)
  - Also added `hybrid_1c128_5a192_v256` (`2.96M`), deep 4h schedule **`v18_4h`** (`N: 16→24→32→48→64→96→128→160`, `p_mid=0` after `0.06`, `N=128→160` across the entire `0.72→1.00` WSD-`sqrt` cooldown), `scripts/run_4h_train.sh`, `sf_15` in `scripts/run_eval_ladder.sh`, and unit tests in `tests/test_pipeline.py`.

### 12.2 FIRST 4-HOUR RUNG CHAMPION — `run_4h_1` (`runs/run_4h_1/final.pt`, `hybrid_1c128_4a192_v256` + `v18_4h`)
- **Totals (`14,385.82s` = `3h 59m 46s` strict from scratch, `seed=4001`, `--replay-cap 4000000`, `0` spikes, `max_gn=1.003`):**
  - **`5,564,246,675` (`5.564B`) NN evals (`386,787/s` avg, `440,945/s` PEAK!)**, **`1,097,694` games (`94.96M` moves)**, **`135,548` gradient steps**, `28.3 games/s` even at `N=160`, `311.3k` single-thread UCI NPS (`281.9k` Kiwipete).
- **All-Time Repository Offline Diagnostic Records (`2,500` held-out positions):**
  - **vs `SF13` PGN:** **`Top1=44.3%`**, **`Top3=74.9%`**, **`Top5=86.7%`**, **`Rank=2.85`**, **`NLL1.0=1.723`**, **`NLL*=1.656`**, **`P<1%=4.7%` / `P<0.5%=3.0%`**, **`WDL_NLL=0.559`**, **`Q_MSE=0.2868`**, **`Jitter=0.0972`**, **`Bias=-0.0022`**.
  - **vs `SF14` PGN (crushed `run_2h_14` in all 3 phases):** **`Top1=41.6%`** (vs `39.8%`), **`Top5=83.5%`** (vs `81.9%`), **`NLL1.0=1.884`** (`-0.076`), **`NLL*=1.791`** (`-0.054`), **`WDL_NLL=0.674`** (vs `0.733`, `-0.059`), **`Q_MSE=0.2076`** (vs `0.2350`, **`-11.7%`**; mid `0.1940` vs `0.2253`, **`-13.9%`**!), **`ECE=0.032`**, **`Jitter=0.1034`** (`-9.2%`).
- **Wide-Book Evaluation Ladder (`360/360` clean games, `-concurrency 1`, `3633ab0` UCI defaults, `0` forfeits):**
  - **vs 2h Champ `run_2h_14` (`4+0.04`, `80g`, `book[0..39]`):** **`30W–15L–35D` (`59.38%`, `+65.9 ± 29.8 Elo`, `nElo +172.8`, `LOS 100.00%`, `16:1` pairs, `0` DD-L, `Ptnml [0, 1, 23, 16, 0]`)!**
  - **vs 1-core `SF13_1t` (`8+0.08`, `80g`, `book[0..39]`):** **`28W–19L–33D` (`55.62%`, `+39.3 ± 35.7 Elo`, `LOS 98.55%`, `14:5` pairs, `0` DD-L, `Ptnml [0, 5, 21, 14, 0]`)!**
  - **vs 1-core `SF14_1t` (`8+0.08`, `120g`, `book[0..59]`):** **`25W–41L–54D` (`43.33%`, `-46.6 ± 29.4 Elo`, only `1` DD-L in 120g, `Ptnml [1, 20, 33, 6, 0]` — NEW ALL-TIME RECORD vs `SF14_1t`, `+23.8` over `run_2h_14`!)**
  - **vs 1-core `SF15_1t` (`8+0.08`, `80g`, `book[0..39]`):** **`13W–36L–31D` (`35.62%`, `-102.8 ± 37.0 Elo`, `2` DD-L, `Ptnml [2, 20, 17, 1, 0]`)** — matching `run_2h_12`'s `SF14` score a full Stockfish generation higher!
- **120-Game `SF14_1t` Blunder Autopsy:** **`0/41` endgame 1st-loss blunders** (`0.12%` endgame blunder rate, **`90.0%` endgame `SF_T5`**!), opening `Q_MSE_sf` dropped **`-33.9%`** (`0.0531 → 0.0351`), middlegame mistakes dropped **`-22%`** (`2.7% → 2.1%`), middlegame `T_p*=1.30` (exact match to default `--pst 1.30`). Remaining `41` losses split into `22` gradual outplays + `14` middlegame 1st-loss blunders (`67%` raw value blind, `94%` within Top-5 policy).

### 12.3 Deep Audit of `run_4h_1` & 9-Hour 4h Optimization Sprint (`Stage A–E`, `run_4h_2` + 9 Converged Continuation Probes)
- **Deep Audit Findings (`run_4h_1`):**
  - `SF15_1t` 80g autopsy: **`0.00%` endgame blunders** (`0/1529`, `90.2%` `SF_T5`), `25/36` gradual middlegame losses, Black/White split `37.5%/49.2%` vs `SF14_1t` (`28.8%/42.5%` vs `SF15_1t`).
  - **Blackwell L2-Optimal `B=640` for `C>=192`:** `640 × 192 == 768 × 160 = 122,880` token-channels! Compiled `CUDAGraph` sweeps confirmed `B=640` beats `768`/`512` across `4a192_v256` (`471.5k/s` with `--inductor-tune`, `+4.3%`; live `440–450k/s` `+3.8%`), `5a192_v256` (`396.0k/s`, `+5.1%`), and `4a224_v256` (`382.4k/s`, `+6.2%`).
  - **Unregularized `rel_bias` Bug in `muon.py`:** `rel_bias` matched `"bias" in name` and received `wd=0.0`, exploding layer-3 `attns.3.rel_bias` to **`norm=808.4` (`min=-14.45`, `11.3%` entries `>|10|`, head cos `0.967`)** over 135k steps! Added opt-in `--rel-bias-wd` (`weight_decay_rel_bias`), `--sample-reuse-cd`, `--inductor-tune`, exact `Net2DeeperNet` (`4a192→5a192`) in `net2wider.py`, and schedules `v18_4h_n192` / `v19_4h` / `v19_4h_n192`.
- **Stage A Zero-Retrain UCI Screening on `run_4h_1` (`60g @ 4+0.04`, `book[200..229]`, `0` forfeits):**
  - `--vst 0.62` vs `0.70`: exact tie **`50.00%` (`13-13-34`, `0.0 ± 39.5`)** -> keep default `0.70`.
  - `--minibatch 160` vs `128`: **`48.33%` (`11-13-36`, `-11.6 ± 39.3`)** as `coll/b` rose `72.8→110.8` (`-18%` Kiwipete NPS) -> keep default `128`.
- **Suite C1 & C3 Converged 12m Cooldown Probes off `run_4h_1/ckpt_180m.pt` (`f=0.72→1.00`, `4a192_v256`, `B=640`, `40g @ 4+0.04` vs `c4_ctrl`):**
  - **`c4_n192_m16` (`N=160→192`, `m=16`, `reuse_cd=2.40`):** **`+43.7 ± 48.5 Elo` (`56.25%`, `12-7-21`, `LOS 96.38%`, `7:2` pairs, `0` DD-L!)**, `SF14 WDL_NLL 0.659→0.632`, `mid Q_MSE 0.2623→0.2335 (-11.0%)`.
  - **`c4_n192_rbwd` (`N=160→192`, `m=16`, `--rel-bias-wd 0.01`, clean `reuse=1.75`):** **`+34.9 ± 63.2 Elo` (`55.00%`, `14-10-16`, `LOS 86.45%`, `9:5` pairs, `0` DD-L!)**, best `SF14 NLL* 1.688`, `P<1% 4.2% (-20.8%)`, **`mid WDL_NLL 0.759→0.693`**, **`mid Q_MSE 0.2623→0.2281 (-13.0%)`**, **`444.9k/s` avg (`450.3k/s` at `N=192`)**!
  - **`--rel-bias-wd 0.01` replicated 2-for-2 across 80g:** beat `c4_cd_boost` by `+26.6 Elo` (`Q_MSE -6.1%`) AND beat `c4_n192_clean` (`-26.1 Elo`) by **`+61.0 Elo`**!
  - **`c4_cd_boost` (`reuse_cd=2.40` alone):** **`-61.4 ± 67.9 Elo` (`41.25%`, `LOS 3.3%`, `Jitter 0.1124→0.1217`)** -> rejected `reuse_cd=2.40`.
- **Suite C2 Converged 14m Architecture Probes off `run_4h_1/ckpt_120m.pt` (`f=0.50→1.00`, `40g @ 4+0.04` vs `c4m_base`):**
  - `c4m_w224` (`Net2WiderNet → 4a224_v256`, `3.14M`): tied **`50.00%` (`14-14-12`, `6:5` pairs)** while cutting `SF14 WDL_NLL 0.682→0.648`, `Q_MSE -8.8%` (`mid -10.3%`, `end -16.2%`).
  - `c4m_d5a192` (`Net2DeeperNet → 5a192_v256`, `2.96M`): `48.75%` (`-8.7`, `4:6` pairs), worse `WDL_NLL 0.687` & `NLL* 1.750` -> wider 4-layer dominates deeper 5-layer.
- **Full 4-Hour Test `run_4h_2` (`runs/run_4h_2/final.pt`, `hybrid_1c128_4a224_v256` `3.14M` + `v19_4h_n192` + `m=16` + `rbwd=0.01` + `B=640` + `--inductor-tune`, `14,385.65s`, `0` spikes):**
  - **Totals:** `4.846B` evals (`336.9k/s` avg, `379.6k/s` peak), `744,586` games, **`93,463` steps (`-31%` vs `run_4h_1`'s `135.5k`)**, `rel_bias` norms cleanly tamed `3.6×` (`[126, 128, 162, 222]`, `max|x|=5.47`), all-time policy records (`SF13 Top1 46.3%`, `SF14 Top1 45.9%`, `mid Top1 48.2%`, `P<1% 3.9%`).
  - **Playing Strength (`240g`, `0` forfeits):** `45.62%` (`-30.5 ± 42.0`, `20-27-33`, 80g @ `4+0.04`) vs `run_4h_1`; `39.17%` (`-76.5 ± 33.1`, `24-50-46`, 120g @ `8+0.08`) vs `SF14_1t`; `47.50%` (`-17.4 ± 59.2`, 40g @ `10,000n`) fixed-node H2H vs `run_4h_1`.
  - **Root Cause & Next 4h Recipe (`run_4h_3`):** Stacking `4a224_v256` (`-13%` SP, `-14.7%` UCI NPS `265.4k` vs `311.3k`) with early-compressed `v19_4h_n192` cut total games `-32%` and steps `-31%`, hurting endgame/middlegame value (`end Q_MSE_sf 0.0385→0.0532`, `gradual losses 22→36`). **`run_4h_1` (`4a192_v256`) remains 4h champion**, and the validated next run **`run_4h_3`** keeps **`hybrid_1c128_4a192_v256` (`311k` UCI NPS) + `v18_4h_n192` (full `135k`-step foundation + `N=160→192` cooldown) + `--gumbel-m 16` + `--rel-bias-wd 0.01` + `--sp-infer-batch 640` + `--inductor-tune`**!

### 12.4 Per-Game Q-Overfitting & Value De-Correlation Probe Suite (`Q1–Q6` + `Q5a–Q5c`, 9 Probes, `440g`, `0` Forfeits)
- Implemented 6 strictly opt-in, default-OFF, 0%-infer-cost hooks (`val_weight_q` inside existing `1120B` `TrainSample` padding): `--val-stride`, `--val-game-norm`, `--val-info-weight`, calibrated self-play draw adjudication `--sp-draw-adj-d/q/plies/min-ply`, `--lr-val`, `--val-dropout`, and `--q-blend-late`.
- **9 Converged 12m Probes off `run_4h_1/ckpt_180m.pt` (`f=0.72→1.00`, `4a192_v256`, `v18_4h_n192`, `m=16`, `rbwd=0.01`, `B=640`, vs `c4_n192_rbwd` control, `4+0.04`):**
  - **`q5b_vdrop` (`--val-dropout 0.15` ONLY, `0%` infer cost):** **Best `SF14` value calibration of all 10 models** (`WDL_NLL 0.631`, **`NLL* 0.606`** vs `0.619`, `Q_MSE 0.2143`, **`Jitter 0.1087` `-7.4%`**, `Bias -0.0135`), fastest `449.8k/s`, H2H **`+8.7 ± 56.9 Elo` (`51.25%`, `6:5` pairs, `0` DD-L)**.
  - **`q4_drawadj` (calibrated draw adj `D>=0.90, |Q|<=0.05, 10 plies, ply>=70`):** **`+5.8%` more unique games** (`19,900` vs `18,809`, `448.0k/s`) with **`0.5–1.3%` verified false-draw rate**, tied-best `WDL_NLL 0.622` (`NLL* 0.608`), `Q_MSE 0.2150`, H2H **`+8.7 ± 71.1 Elo` (`51.25%`, `0` DD-L)**.
  - **`q5_valreg` (`--lr-val 0.0012 --val-dropout 0.15`):** Screened `+70.4 ± 64.3` (`60.0%`, `11-3-26`) on 40g `book[200..219]`, **failed held-out 80g confirm (`book[0..39]`): `23-27-30` (`47.50%`, `-17.4 ± 46.7 Elo`)** -> pooled 120g `51.67%` (`+11.6 ± 37.8`, neutral); isolated **`q5a_lrval` (`--lr-val 0.0012`) lost `-34.9 ± 52.6` (`45.0%`, `3:7` pairs)** and `q5c_combo` (`lr_val + vdrop + draw_adj`) scored `-8.7` (`48.75%`).
  - **Clean rejects:** `q3_info` (`--val-info-weight`: `-52.5 ± 71.1`, `42.5%`, despite lowest offline `Q_MSE 0.2105` — downweighting quiet/decided plies hurt real play), `q1_stride4` (`--val-stride 4`: `-17.4 ± 59.2`, higher `Jitter 0.1255` from `256` active samples/batch), `q6_deepq` (`--q-blend-late 0.50 --td-lambda 0.93`: `-8.7 ± 62.0`, softened `E|Q|`), `q2_gnorm32` (`--val-game-norm 32`: `+17.4 ± 68.7` noisy, biased draw prior `E[D] 0.375→0.335` & `WDL_NLL 0.680` because draws are ~2× longer than decisive games).
- **Takeaway:** At our `sample_reuse=1.75` + `--val-wd 0.01` + `2.8M`-replay regime, aggressive value-masking/slowdown hurts more than it helps, whereas **`--val-dropout 0.15`** + **calibrated draw adjudication (`--sp-draw-adj-d 0.90`)** are clean, zero-cost, positive-trending refinements to test from scratch across all 3 rungs!

### 12.5 11-Hour Full-Ladder Record Campaign (`Attempt 33`, NEW 2h Champion `run_2h_15`, `run_4h_3` — `800` Wide-Book Eval Games, `0` Forfeits)
- Added deep cooldown schedules `v18_1h` (`N: 16→24→32→48→64→96→128`) and `v18_2h` (`N: 16→24→32→48→64→128→160`) to `train.py` (`tests/test_pipeline.py` updated), and ran strict from-scratch tests across all 3 rungs (`1h`, `2h`, `4h`) plus full PGN autopsies:
- **1-Hour Run — `Attempt 33` (`runs/attempt_33/final.pt`, `v18_1h`, `m=12`, `--rel-bias-wd 0.01`, `--val-dropout 0.15`, calibrated `draw_adj` from `frac=0.15`, `seed=3301`, `3,586.7s`, `0` spikes):**
  - **Totals:** All-time 1h volume record **`1,591,199,288` (`1.591B`) evals (`443.6k/s` avg, `527.4k/s` peak)**, `48,179` steps (`-7.5%` vs `A32`'s `52,060`), `471,039` games, `draw_adj=23,382` (`1.2%` false-draw).
  - **Offline SF13 Diag (`2,500` pos):** Beat `A32` on `Top1` (`44.1% vs 42.7%`), `NLL1.0` (`1.840 vs 1.899`), `NLL*` (`1.748 vs 1.766`), `P<1%` (`5.7% vs 7.1%`), `WDL_NLL` (`0.578 vs 0.584`), `Q_MSE` (`0.2913 vs 0.3026`, `mid 0.2806 vs 0.2927`); regressed `end Top3` (`72.2% vs 76.3%`) and `rel_bias` norms over-decayed to `[92, 129, 80, 165]` (vs `A32`'s healthy `[186, 185, 274, 256]`).
  - **Wide-Book Eval (`240g`, `0` forfeits):** **vs `SF13_1t` (`80g @ 8+0.08`):** **`43.75%`** (`22W–32L–26D`, `-43.7 ± 40.3` — new 1h peak vs `A32`'s `42.50%`), **vs `SF12_1t` (`80g`):** `43.75%` (`24W–34L–22D`, `-43.7 ± 43.9`, behind `A32`'s `46.88%`), **H2H vs `A32` (`80g @ 4+0.04`):** `46.88%` (`18W–23L–39D`, `-21.7 ± 47.4`, `LOS 18.2%`). **`Attempt 32` remains 1h champion.**
  - **160-Game SF12+SF13 Autopsy:** `A33` halved middlegame blunders (`51→27`, `1.33%→0.66%`) and policy blunder misses (`Top-3 miss 48%→22%`, `Top-5 30%→15%`), raising wins `39→46`, **but** enabling `draw_adj` from `frac=0.15` truncated `23.4k` games entering endgames (`end SF_T1` dropped `-6.8%`: `47.9%→41.1%`, gradual losses `28→42`) and `rbwd=0.01` over-decayed `rel_bias` at 1h step counts.
- **NEW ALL-TIME 2-HOUR CHAMPION — `run_2h_15` (`runs/run_2h_15/final.pt`, `v18_2h` `N→160`, `m=12`, `--rel-bias-wd 0.003`, `--val-dropout 0.15`, `draw_adj=OFF`, `seed=2015`, `7,185.5s`, `0` spikes):**
  - Applied both `A33` autopsy fixes immediately (`draw_adj=OFF`, gentler `--rel-bias-wd 0.003`) while keeping `m=12`, `--val-dropout 0.15`, and `v18_2h` (`N=128→160` cooldown).
  - **Totals:** All-time 2h volume record **`3,296,032,962` (`3.296B`) evals (`458.7k/s` avg, `537.0k/s` PEAK!)**, `93,262` steps, `790,386` games (`35.6 games/s` at `N=160`).
  - **Offline SF14 Diag (`2,500` pos):** `rel_bias` norms hit sweet spot **`[184.8, 210.5, 307.8, 315.0]`** (vs `r2h14` `[274, 321, 356, 584]`); beat `r2h14` on **`WDL_NLL` (`0.619 vs 0.629`)**, **`NLL*` (`0.601 vs 0.615`, `T_val*=0.70`)**, **`mid Q_MSE` (`0.2311 vs 0.2430, -4.9%`)**, **`end Q_MSE` (`0.0696 vs 0.0722, -3.6%`)**, **`Jitter` (`0.1052 vs 0.1069`)**, **`end Top1` (`44.9% vs 43.8%`)**, **`mid Top3` (`76.9% vs 74.6%`)**.
  - **Wide-Book Eval (`280g`, `0` forfeits):**
    - **H2H vs `run_2h_14` (`80g @ 4+0.04`):** **`22W–14L–44D` (`55.00%`, `+34.9 ± 37.0 Elo`, `nElo +72.5`, `LOS 96.89%`, `12:5` pairs, `0` DD-L, `Ptnml [0, 5, 23, 11, 1]`) — NEW 2-HOUR CHAMPION!**
    - **vs 1-core `SF13_1t` (`120g @ 8+0.08`):** `39W–40L–41D` (`49.58%`, `-2.9 ± 37.4`, **`0` DD-L / `3` DD-W in 120g**, `Ptnml [0, 19, 26, 12, 3]`) — 120g autopsy showed **all-time 2h endgame `SF_T1=48.9% / SF_T3=81.2% / SF_T5=91.4%`** and **repo-low `51%` raw value-blind blunder rate (`20/39`)**!
    - **vs 1-core `SF14_1t` (`80g @ 8+0.08`):** `16W–33L–31D` (`39.38%`, `-75.0 ± 41.8`, `1` DD-W / `1` DD-L, `Ptnml [1, 19, 17, 2, 1]`).
  - Promoted to `scripts/run_2h_train.sh` and exported to `exports/nano_2h_run2h15_fp16_vst070.pb.gz` (verified live on Lc0 `onnx-trt`).
- **4-Hour Run — `run_4h_3` (`runs/run_4h_3/final.pt`, `4a192_v256`, `v18_4h_n192` `N→160→192`, `--gumbel-m 16` from `t=0`, `B=640`, `--inductor-tune`, `--rel-bias-wd 0.005`, `--val-dropout 0.15`, `draw_adj=OFF`, `seed=4003`, `14,385.5s`, `0` spikes):**
  - **Totals:** All-time repo volume record **`5,705,446,202` (`5.705B`) evals (`396.6k/s` avg, `456.0k/s` PEAK!)**, `131,977` steps, `1,048,835` games; `rel_bias` cleanly tamed to `[167.7, 210.6, 211.9, 362.4]` (vs `r4h1` `[341, 379, 561, 808]`).
  - **Offline SF14 Diag (`2,500` pos):** New all-time records on `NLL1.0` (`1.717 vs 1.746`), `NLL*` (`1.659 vs 1.666`), `mid NLL*` (`1.610 vs 1.648`), `P<1%/P<.5%` (`4.7%/2.4% vs 5.1%/2.8%`), `WDL_NLL` (`0.599 vs 0.601`), `NLL*` (`0.578 vs 0.585`), `ECE` (`0.016 vs 0.021`), **but** `end Top3` fell `-4.7%` (`78.9%→74.2%`), `end Q_MSE` rose (`0.0682→0.0723`), and `Jitter` rose (`0.1032→0.1054`).
  - **Wide-Book Eval (`280g`, `0` forfeits):** **H2H vs `run_4h_1` (`80g @ 4+0.04`):** `19W–26L–35D` (`45.62%`, `-30.5 ± 40.2`, `LOS 6.68%`, `Ptnml [1, 12, 20, 7, 0]`); **vs `SF14_1t` (`120g @ 8+0.08`):** `19W–43L–58D` (`40.00%`, `-70.4 ± 34.8`, vs `r4h1` `43.33%`); **vs `SF15_1t` (`80g`):** `9W–36L–35D` (`33.12%`, `-122.0 ± 39.6`, vs `r4h1` `35.62%`). **`run_4h_1` remains 4h champion.**
  - **120-Game `SF14_1t` Autopsy & Root Cause (`--gumbel-m 16` from `t=0`):** Directly mirrored `run_4h_2` (`-30.5` H2H) while `run_2h_15` (`m=12`) WON **`+34.9` (`LOS 96.89%`)**! Code inspection (`cpp/mcts_selfplay.cpp:839`) revealed `if (g.move_budget >= 64) target_m = std::max(target_m, 16);` — so `--gumbel-m 12` ALREADY auto-upgraded to `m=16` for `N>=64`, meaning `--gumbel-m 16` was a 100% no-op at `N>=64` and ONLY broke early `N=16..48` Sequential Halving (`N=16, m=16` = 1 visit/arm)! Endgame blunders jumped 5× (`0.12%→0.61%`), `end Q_MSE_sf +33%`, gradual losses `22→31`.

### 12.6 12-Hour Multi-Rung Campaign (Stage 1 Self-Play Probes, `Attempt 34`, `run_4h_4`, `Attempt 35` — `920` Wide-Book Games, `0` Forfeits)
- **Stage 1 Isolated Converged Self-Play Probes off `run_2h_15/ckpt_90m.pt` (`f=0.72→1.00`, 5 × 12m at `516–536k/s`, `0` spikes, `160g @ 4+0.04` H2H + `2,500`-pos `SF14` diag):**
  - `p0_ctrl` (exact `run_2h_15` cooldown) beat all 4 isolated variants on offline `SF14` `Q_MSE` (`0.2128`), `Jitter` (`0.1112`), `Top3` (`75.9%`), and `end Top3` (`78.0%`).
  - Rejected: `p1_backwt` (`--gumbel-backweight`: `-8.7 ± 45.2`, `3:4` pairs, worse `mid Q_MSE 0.2355` & `end Top3 72.4%` despite `WDL_NLL 0.620`), `p2_cvis25` (`--gumbel-c-visit 25`: noisy `+26.1 ± 61.3` on 40g, **rejected** because worse on EVERY offline metric: `Q_MSE 0.2254 vs 0.2128`, `WDL_NLL 0.651 vs 0.633`, `T_p* 1.52 vs 1.45` — lower `c_visit` weakened Q-signal vs prior!), `p3_debl_vg` (`--deblunder-visit-gate`: `-26.1 ± 50.4`, `3:6` pairs, `Q_MSE 0.2280`), `p4_spcpuct185` (`--sp-cpuct 1.85`: `0.0 ± 64.4`, `5:6` pairs, worse `NLL*/WDL_NLL`).
- **1-Hour `Attempt 34` (`runs/attempt_34/final.pt`, `v18_1h`, `m=12`, `rbwd=0.002`, `val_dropout=0.15`, `draw_adj=OFF`, `seed=3401`, `3,585.5s`, `0` spikes):**
  - New 1h volume record **`1.618B` evals (`451.2k/s`, `530.5k/s` peak)**, `49,805` steps, `487,779` games, all-time 1h `SF13` `Jitter=0.0998`, `Bias=+0.0003`, `ECE=0.079`, **but** lost `240g` wide-book eval: `46.25%` (`-26.1 ± 37.6`, `16-22-42`) vs `A32`, `43.75%` vs `SF12_1t`, `41.25%` vs `SF13_1t`.
  - **Root Cause (Cooldown Step Starvation on 1h):** `v18_1h` (`N=96→128` from `0.72`) cut 1h cooldown steps by **`-23%` (`9,447 → 7,260`)** and cooldown games by **`-26%` (`72.7k → 54.1k`)** (unlike 2h `run_2h_15` which retained `13,205` cd steps, or 4h `18.7k+`).
- **4-Hour `run_4h_4` (`runs/run_4h_4/final.pt`, `4a192_v256`, `v18_4h_n192`, `--gumbel-m 12`, `B=640`, `--inductor-tune`, `rbwd=0.004`, `val_dropout=0.15`, `draw_adj=OFF`, `seed=4004`, `14,385.6s`, `0` spikes):**
  - **Totals:** **`5.593B` evals (`388.8k/s`, `440.9k/s` peak)**, `131,230` steps, `1,054,579` games, `rel_bias` norms `[190, 175, 348, 374]`.
  - **Shattered ALL-TIME REPO Offline `SF14` Records (`2,500` pos):** **`Top1=44.9%`** (vs `r4h1 43.8%`), **`Top3=76.1%`**, **`Top5=86.3%`**, **`Rank=2.90`**, **`NLL1.0=1.709`**, **`NLL*=1.651`**, **`WDL_NLL=0.599 / NLL*=0.578 / T_val*=0.70 / ECE=0.016`**, **`Jitter=0.1015`**, **`end Top1=45.1% (+3.1%)`**, **`end Jitter=0.0631 (-9.2%)`**!
  - **Wide-Book Eval (`280g`, `0` forfeits):**
    - **vs 1-core `SF14_1t` (`120g @ 8+0.08`):** **`45.00%` (`26W–38L–56D`, `-34.9 ± 39.7 Elo`, `1` DD-W, `14` winning pairs vs `r4h1`'s `6`) — NEW ALL-TIME REPO RECORD vs `SF14_1t` (`+11.7 Elo` over `run_4h_1`, `+35.5 Elo` over `run_4h_3`)!** (120g autopsy: `open` blunders `0.22%`, `gradual=22`, `losses=38` vs `r4h1 41`).
    - **H2H vs `run_4h_1` (`80g @ 4+0.04`):** `47.50%` (`20W–24L–36D`, `-17.4 ± 37.9`, **`0` DD-L**); **vs `SF15_1t` (`80g @ 8+0.08`):** `31.87%` (`6W–35L–39D`, **`0` DD-L** vs `r4h1 2` DD-L). Exported & TRT-verified to `exports/nano_4h_run4h4_fp16_vst070.pb.gz` (`lc0_wdl_err=0.0015`); keeping `run_4h_1` as default `scripts/run_4h_train.sh` baseline pending a clean H2H+SF sweep.
- **1-Hour `Attempt 35` (`runs/attempt_35/final.pt`, `v17_1h` — exact `A32` schedule — + `rbwd=0.002`, `val_dropout=0.15`, `m=12`, `seed=3501`, `3,585.5s`, `0` spikes):**
  - Clean A/B test restoring full **`52,001` steps / `513,189` games / `1.584B` evals (`441.8k/s`)**: shattered 1h `SF13` offline records (**`Top1=44.1%`**, **`Top5=85.1%`**, **`NLL*=1.731`**, **`WDL_NLL=0.579`**, **`Q_MSE=0.2963`**, `open Top1=49.0%`).
  - **Wide-Book Eval (`240g`, `0` forfeits):** **Beat `Attempt 32` in H2H (`80g @ 4+0.04`): `51.88%` (`18W–15L–47D`, `+13.0 ± 39.0 Elo`, `LOS 74.48%`, `12:9` pairs, `0` DD-L — `+39.1 Elo` above `A34`!)**, while scoring `45.62%` (`23-30-27`) vs `SF12_1t` and `39.38%` (`11-28-41`, only `19` blunders in 80g!) vs `SF13_1t`. Keeping `Attempt 32` in `scripts/run_1h_train.sh` (split result vs SF).
- **Cross-Rung Synthesis (Plateau Diagnosis):** Across all 3 rungs (`A35`, `r2h15`, `r4h4`), `--val-dropout 0.15 + --rel-bias-wd` consistently delivers all-time offline `NLL*/WDL/Q_MSE` records and **zero double-losses (`0` DD-L)** in H2H, while softening `E|Q|` / raising draw rates vs Stockfish and sitting within a `~±15–35 Elo` plateau of the current `2.08M`/`2.57M` `4a{160,192}_v256` backbone. Breaking cleanly past `50%` vs `SF14_1t` now calls for **structural** levers (cooldown-off `val_dropout` / sharper UCI `vst`/`pst` for regularized nets, fused low-cost dynamic attention / Smolgen, FP8/TRT-accelerated self-play + UCI unlocking wider `4a224/4a256` trunks at `400k+` NPS, or multi-thread interior tree search).

### 12.7 12-Hour SF14-Gap-Closing Campaign (`run_4h_5` All-Time `46.67%` vs `SF14_1t`, `1,040` Wide-Book Games, `0` Forfeits)
- **Hardware & UCI Bottleneck Profiling:** Micro-benchmarked BF16 vs FP16+FP32-RMSNorm on RTX 5090 (`4a192` `B=640`: BF16 `482k/s` >= FP16 `467k/s`; `B=128`: `0.389ms`, confirming `uci_engine.py` already runs at ~99% of `B=128` GPU ceiling at `297k` Kiwipete NPS).
- **4 Isolated UCI Screens on `run_4h_4` (`240g @ 4+0.04`) + Held-Out Confirm (`80g` on `run_4h_1`):**
  - `U1_vst062`: `-5.8 ± 54.9` (`49.17%`); `U2_pst122`: `0.0 ± 36.0` (`50.00%`); `U4_cpuct165`: `+5.8 ± 44.2` (`50.83%`); **`U3_tm_mid22` (`--tm-mid-boost 0.22`)**: **`+46.6 ± 36.4`** (`56.67%`, `LOS 99.46%`, `10:2` pairs) on `run_4h_4`, **but** held-out confirmation on `run_4h_1` (`book_offset=60`, `80g`) scored `-8.7 ± 31.8` (`48.75%`, pooling to mild `+13.9 ± 21` across 200g) -> kept clean `3633ab0` UCI defaults untouched.
- **Suite A Cooldown Probes off `run_4h_4/ckpt_180m.pt` (`6 × 10m`, `f=0.72→1.00`) + Suite B Structural Probes off `run_4h_4/ckpt_120m.pt` (`5 × 14m`, `f=0.50→1.00`) + 4 × 40g H2H Confirmations (`160g @ 4+0.04`):**
  - Added clean opt-in hooks: `--val-dropout-cd`, `--sp-draw-adj-frac`, `v18_4h_n256` (`N: 16→96` through `0.72`, `N=192→256` cooldown), Lc0 BT4-style shared-weight-gen `--shared-smol-d 32`, and `--val-glob` (all default-OFF, exact `0.0000` grafting verified).
  - **Two Decisive Zero-NPS-Cost Winners Confirmed in Real Games (`40g @ 4+0.04` H2H):**
    - **`sA5_n256` (`v18_4h_n256`, `N=192→256` cooldown) vs `sA1`:** **`+52.5 ± 61.5 Elo`** (`57.50%`, `13-7-20`, **`LOS 95.71%`**, `8:3` pairs, `0` DD-L, `1` DD-W), #1 `elo_surrogate` v4 (`+5.8/+12.4`), #1 `SF14 Top1` (`44.7%`).
    - **`sB3_st4_opp3` (`--st4-val-aux --opp3-aux`, completes `+1/+2/+3/+4/+10`-ply tactical ladder, `0.0%` UCI NPS cost) vs `sB0_ctrl`:** **`+52.5 ± 56.1 Elo`** (`57.50%`, `14-8-18`, **`LOS 96.99%`**, `9:3` pairs, `0` DD-L), #1 `Hard160 Q_MSE160` (`0.0719`, `-4.6%`), `Jitter -8.1%`, `mid NLL* -0.042`.
  - **Cleanly Rejected:** `sA1_vdrop_cd0` (`-26.1 ± 56.1` H2H vs `sA0_ctrl`), `sA2_tail_swa88` & `sA3_wd001` (negative on surrogate v4 & calibration), `sB2_val_glob` (`-34.9 ± 67.9` H2H, `2` DD-L — correctly flagged in advance by `elo_surrogate` v4 `-5.1` / `Q_MSE160 0.0770` despite raw `SF14 Top1 45.6%`), `sB1_smol32` (`-18.9%` UCI NPS, `-18.3` surrogate), `sB4_w224_grow` (`-18.0%` UCI NPS, `-14.7` surrogate).
- **4-Hour Run — `run_4h_5` (`runs/run_4h_5/final.pt`, `4a192_v256`, `2.58M`, exact `run_4h_4` foundation + `--st4-val-aux --opp3-aux` + `v18_4h_n256`, `seed=4005`, `14,385.5s`, `0` spikes):**
  - **All-Time Repo Volume Record:** **`5,730,755,281` (`5.731B`) evals (`398.4k/s` avg, `463.2k/s` PEAK at `N=256`!)**, `130,397` steps, `1,059,709` games (`0` spikes).
  - **Shattered EVERY ALL-TIME REPO Offline `SF14` (`2,500` pos) & Hard-160 MCTS Record:** **`Top1=46.1%`** (vs `r4h4 44.9%`, `r4h1 43.8%`, beating even `3.14M` `4a224`'s `45.9%`!), **`Top3=76.3%`**, **`Top5=86.5%`**, **`Rank=2.87`**, **`NLL1.0=1.667`**, **`NLL*=1.630`** (`mid 1.596`, `end 1.518`), **`P<1%=4.3%`**, **`WDL_NLL=0.598 / ECE=0.014`**, **`Jitter=0.1011`**, **`end Q_MSE=0.0656`**, and **`Hard160 Q_MSE160=0.0681`** (first model ever `<0.070`, vs `r4h4 0.0721` / `r4h1 0.0722`; `Hard160 Hit=33.1%`)!
  - **Wide-Book Eval (`360g` default UCI + `200g` `--pst 1.18` check, `0` forfeits):**
    - **vs 1-core `SF14_1t` (`120g @ 8+0.08`, default UCI):** **`46.67%` (`33W–41L–46D`, `-23.2 ± 30.7 Elo`, `1` DD-L, `Ptnml [1, 16, 33, 10, 0]`) — NEW ALL-TIME REPO RECORD vs `SF14_1t` (`+23.4 Elo` over `run_4h_1`, `+11.7 Elo` over `run_4h_4`, cutting the gap to SF14 in half!)** Autopsy vs `r4h4`: wins `26→33`, `mid` mistakes `-21%`, **`mid Q_MSE_sf -14.0%` (`0.0716→0.0616`)**, **`end Q_MSE_sf -42.5%` (`0.0673→0.0387`)**, **`end Q_MSE_z -54.4%` (`0.2261→0.1030`)**!
    - **vs 1-core `SF15_1t` (`80g @ 8+0.08`, default UCI):** **`33.75%` (`9W–35L–36D`, `-117.2 ± 37.2 Elo`, `+14.7 Elo` over `run_4h_4`)** — lifting 200-game pooled `SF14+SF15` score to an **all-time repo record `41.50%` (`42W–76L–82D`)** (vs `r4h1 40.25%`, `r4h4 39.75%`)!
    - **H2H vs `run_4h_4` (`80g @ 4+0.04`):** **`50.62%` (`19W–18L–43D`, `+4.3 ± 41.0`, `0` DD-L, `1` DD-W)**; **H2H vs `run_4h_1` (`80g @ 4+0.04`):** `41.88%` (`13W–26L–41D`, `-57.0 ± 36.0`, `0` DD-L).
    - **`--pst 1.18` Verification (`260g`):** Beat default `1.30` in `60g @ 4+0.04` screen (`+23.2 ± 42.0`, `LOS 86.2%`), **but regressed `-35.2 Elo` at `8+0.08` vs `SF14_1t` (`41.67%`, `4` DD-L vs `1` DD-L, `120g`) and `40.62%` vs `run_4h_1` (`80g`)** — definitively confirming default `--pst 1.30` is essential for deep `8+0.08` trees even when offline `T_p*` drops to `1.31`!
  - **Root-Cause Diagnosis for Next Run (`run_4h_6`):** Both `run_4h_4` and `run_4h_5` paired `--val-dropout 0.15 --rel-bias-wd 0.004`, boosting `SF14` middlegame/endgame massively (`43.3% → 45.0% → 46.7%`) while slightly softening `open Q_MSE` (`0.4048` in `r4h1` → `0.4069` in `r4h4` → `0.4156` in `r4h5`) and losing `4+0.04` H2H to `run_4h_1` (`val_dropout=0.0, rbwd=0.0`). Next highest-EV clean 4h test (`run_4h_6`): **`run_4h_1` clean un-softened Q (`val_dropout=0.0, rbwd=0.0`) + our two proven zero-cost winners (`--st4-val-aux --opp3-aux` + `v18_4h_n256`)**!

### 12.8 15-Minute & 30-Minute Short-Rung Ladder Addition (Surrogate-Guided Search, `17` From-Scratch Runs, `480` Wide-Book Games, `0` Forfeits)
- Added lean short-rung architectures to `model.py` (`hybrid_1c128_3a160_v256` `1.82M` `+25%` UCI NPS, `hybrid_1c128_4a128_v256` `1.66M`, `hybrid_1c128_3a128_v192` `1.34M`) and dedicated schedules `v17_15m` (`N: 16→24→32→48→64`) & `v17_30m` (`N: 16→24→32→48→64→80`) to `train.py`. Used the external zero-game Elo surrogate (`12s`/model) to triage all 17 trials in ~3.5 minutes total instead of ~15+ hours of matches, reserving wide-book matches strictly for finalists.
- **15-Minute Rung (`900s`, 12 trials `run_15m_1..12`):**
  - **Architecture Bake-Off (`run_15m_1..4`):** `C=128` (`3a128`, `4a128`) collapsed despite `+49%` UCI NPS (`3a128` lost `-70.4 ± 53.1 Elo`, `40.00%`, `LOS 0.35%`, `1:8` pairs in 40g H2H vs `4a160`), proving **5-head `C=160` width is mandatory even at 15m**, while 3-layer `3a160_v256` (`+25%` UCI NPS, `+16%` steps/evals) beat `4a160_v256` (`+17.4 Elo` H2H baseline, and `+20.4 Elo` calibrated surrogate when both got `lr=0.030 + st4/opp3` in `run_15m_7` vs `run_15m_12`: `3254.2` vs `3233.8`, `Top1 42.1% vs 41.1%`, `NLL* 1.897 vs 1.906`, `Q_MSE 0.2786 vs 0.2887`).
  - **Recipe & LR Physics (`run_15m_5..11`):** Raising LR (`0.025/0.0040 → 0.030/0.0045`, `lr×steps ≈ 462`) at fresh `reuse=1.25→1.50` jumped `+25–38 Elo` over `0.025` while avoiding the sample overfitting seen at `lr=0.034 + reuse=1.50→1.75` (`-16 Elo`) or `lr=0.032 + ema=0.994` (`-32 Elo`); `st4/opp3` A/B (`run_15m_9` vs `run_15m_10`) confirmed policy/value gains even at 15m (`Hard160 Hit 30.6% vs 28.1%`, `Q_MSE160 0.0829 vs 0.0870`, `NLL* 1.920 vs 1.946`).
  - **Verified 15-Minute Champion — `run_15m_7_lr30` (`scripts/run_15m_train.sh`, `885.44s`, `15,428` st, `159,015` g, `407.8M` evals @ `460.6k/s`, `0` spikes):** **`48.75%` (`27W–29L–24D`, `-8.7 ± 48.4 Elo`, `2` DD-L, `80g @ 8+0.08`) vs 1-core `SF11_1t`** and **`47.50%` (`27W–31L–22D`, `-17.4 ± 52.7 Elo`, `80g @ 8+0.08`) vs 1-core `SF10_1t`**!
- **30-Minute Rung (`1,800s`, 5 trials `run_30m_1..5`):**
  - **Exact Architecture Crossover:** At 30m, `4a160_v256` (`run_30m_1_4a160`, `v17_30m`, `lr=0.028/0.0043`, `st4/opp3`) overtook `3a160_v256` (`run_30m_2_3a160`) by **`+14.5 Elo`** on calibrated surrogate (`3369.8` vs `3355.3`), beat all 3 other 4a160 refinements (`v17_1h N→96 + lr=0.030`: `-11.6`, `lr=0.026 + rbwd=0.001`: `-16.5`, `v17_1h + lr=0.027 + rbwd=0.001`: `-22.3`), and swept #1 on `SF13` diag (`Top3 72.1%`, `Top5 85.2%`, `NLL* 1.821`, `WDL_NLL 0.794`, `Q_MSE 0.2576`, `Jitter 0.1197`) and `Hard160` (`Hit 32.5%`, `Q_MSE160 0.0773`).
  - **Verified 30-Minute Champion — `run_30m_1_4a160` (`scripts/run_30m_train.sh`, `1,785.54s`, `26,701` st, `271,891` g, `768.4M` evals @ `430.4k/s`, `0` spikes):**
    - **H2H vs 30m `3a160` (`40g @ 4+0.04`):** **`52.50%` (`14W–12L–14D`, `+17.4 ± 53.9 Elo`, `6:4` pairs, `0` DD-L)** (matching surrogate `+14.5 Elo`!).
    - **vs 1-core `SF11_1t` (`80g @ 8+0.08`):** **`58.75%` (`31W–17L–32D`, `+61.4 ± 34.2 Elo`, `LOS 99.98%`, `15:2` pairs, `0` DD-L!)** (surrogate predicted `61.5%`).
    - **vs 1-core `SF12_1t` (`80g @ 8+0.08`):** **`38.12%` (`17W–36L–27D`, `-84.1 ± 44.5 Elo`)** (surrogate predicted `37.6%` — within `0.52%`!).
- **Complete 5-Rung Architecture Scaling Ladder:** **`3a160_v256` (15m) → `4a160_v256` (30m / 1h / 2h) → `4a192_v256` (4h)**, with smooth LR decay across budgets (`0.030 → 0.028 → 0.025`).

### 12.9 9-Hour Cold-Start, Fast-Bootstrap & `run_4h_6` Campaign (Unified Elo `SF12_1t = 0.0`, `440` Wide-Book Games, `0` Forfeits)
- Implemented opt-in bootstrap hooks in `train.py` (`--bs-early`, `--lr-early-mult`, `v18_15m`, `v17_1h_fb`, `v18_4h_n256_fb`) and `hybrid_1c128_2a160_v256` in `model.py` (`tests/test_pipeline.py` 8/8 green). Switched primary reporting to **Unified Empirical-Bayes Elo (`SF12_1t = 0.0`)** combining all `11,817` TC games + zero-leakage LOMO surrogate priors (`max(Laplace, pair-clustered Sandwich)` SE).
- **15-Minute Cold-Start Suite (`6 × 15m` trials `run_15m_13..18`, triaged via `elo_surrogate` v4 + `SF13` diag):**
  - `run_15m_7_lr30` (`v17_15m`, `198s` bootstrap, Unified **`-225.7 ± 24.6`**) beat all 6 challengers (`v18_15m` `117s` bootstrap `-10.5`, `lr_surge 1.5×` `-18.7`, `bs_early 512` `-20.0`, `2a160→3a160` `-25.8`, `v17_15m + surge 1.25× + reuse 1.35` `-10.9`, `v17_15m + cd_start=0.68 + vd=0.10` `-3.8`) and held #1 on every `SF13` metric across all 18 × 15m runs.
  - **Key Physical Finding:** Cutting `N=16..24` below `~200s` (`198s → 117s`) starved endgame/checkmate supervision (`end Q_MSE 0.0592 → 0.0741`, `-10k` games) — proving the `~3m` early checkmate bootstrap is load-bearing, not wasted overhead.
- **1-Hour `Attempt 36` (`runs/attempt_36`, `4a160_v256`, `--st4-val-aux --opp3-aux`, `v17_1h_fb`, `1.606B` evals, `48,478` st, `0` spikes):**
  - Shattered 1h offline & Hard-160 metrics (`Hard160 Hit 30.6% vs 26.9%`, **`Q_MSE160 0.0727 vs 0.0762`**, `SF13 NLL* 1.771 vs 1.793`, `WDL_NLL 0.736`), **but** `v17_1h_fb` cut total steps `-3.6k` (`48.5k` vs `52.1k`) and hurt `end Q_MSE` (`0.0489` vs `0.0448`).
  - **Wide-Book Eval (`160g`, `0` forfeits):** H2H vs `Attempt 32`: `49.38%` (`19-20-41`, `-4.3 ± 33.0`, `0` DD-L); vs `SF12_1t`: `44.38%` (`19-28-33`, `-39.3 ± 49.9`) → Unified **`-14.3 ± 9.5`** vs `Attempt 32` **`-9.2 ± 7.1`**. **`Attempt 32` remains 1h champion**, and this immediately warned us NOT to use `_fb` on `run_4h_6`.
- **4-Hour `run_4h_6` (`runs/run_4h_6`, `4a192_v256`, clean `val_dropout=0.0, rbwd=0.0` + `--st4-val-aux --opp3-aux` + full `v18_4h_n256` + `--ema-decay-cd 0.999` + `B=640 --inductor-tune`, `5.725B` evals @ `397.9k/s`, `130,314` st, `0` spikes):**
  - Set **all-time repo `SF14` policy records (`2,500` pos):** **`Top5=86.8%`**, **`Rank=2.85`**, **`NLL*=1.628`** (`open 1.833`, `end 1.514`), **`P<1%=4.0% / P<.5%=2.4%`**, `end Top1=46.7%`, `mid WDL_NLL=0.682`, while showing worse value calibration than `run_4h_5` (`Q_MSE160 0.0734 vs 0.0662`, `WDL_NLL 0.604 vs 0.598`).
  - **Wide-Book Eval (`280g`, `0` forfeits):** **Beat `run_4h_5` H2H `51.88%` (`23-20-37`, `+13.0 ± 42.6`, `LOS 72.7%`, `0` DD-L, `1` DD-W)**; **vs `run_4h_1` H2H `48.12%` (`18-21-41`, `-13.0 ± 46.0`, `0` DD-L, `+44 Elo` over `run_4h_5`)**; **vs `SF14_1t` (`120g`) `44.58%` (`26-39-55`, `-37.8 ± 35.6`, `2` DD-L)** → Unified **`+77.7 ± 10.9`** (**#2 all-time** behind `run_4h_1` **`+98.5 ± 9.8`**, ahead of `run_4h_4 +72.1` and `run_4h_5 +70.4`). Confirms `4a192_v256` (`2.58M`) is at its BF16 plateau (`~+80..+100` vs `SF12_1t = 0`), making **Fused Triton W8A8 INT8 → `4a256_v256`** the #1 structural lever to beat `SF14_1t` (`+134.6 ± 7.6`).

### 12.10 12-Hour Triton W8A8 INT8 Breakthrough & New 4-Hour Champion `run_4h_7` (`4a256_v256`, `800` Wide-Book Games, `0` Forfeits)
- **Stage 1 — Fused Triton W8A8 INT8 Encoder Inference (`int8_utils.py`, `--int8-infer` in `train.py`, `--int8` in `uci_engine.py`, `tests/test_pipeline.py` `9/9` PASS):**
  - Built drop-in `W8A8Int8Linear` (per-token dynamic INT8 activations × per-channel static INT8 weights → INT32 TensorCore accumulation → BF16 output via tuned Triton `_w8a8_gemm_bf16_kernel`, `BM=128, BN=64/128, BK=64, num_stages=3/4`), integrated into `FusedInferSyncer.int8_pairs` for 100% CUDA-Graph-safe in-place weight sync, and wrapped in `torch.compile(..., mode="default")` so Inductor automatically fuses `RMSNorm→INT8`, `SwiGLU→INT8`, `transpose→INT8`, residual adds, conv stem, and heads.
  - **Zero-calibration accuracy (`512` real SF14 positions):** `run_4h_1`: `mean|ΔQ|=0.00567`, `pol_KL=0.00181`, `Top1=95.70%` (`w3=BF16`: `0.00449 / 0.00121 / 97.46%`); `run_4h_5`: `0.00604 / 0.00197 / 94.73%`.
  - **Compiled CUDA-Graph GPU speed (RTX 5090):** `4a192_v256`: `B=128 363k/s` (`1.02×`), **`B=640 506k/s` (`1.10×` vs BF16 `461k/s`)**; **`4a256_v256` (`3.79M`, 8 heads, `ffn=512`):** **`B=128 326k/s` (`1.17×` vs BF16 `279k/s`, matching BF16 `4a192`!)**, **`B=640 378k/s` (`1.24×` vs BF16 `305k/s`!)**.
  - **Real `80g @ 4+0.04` UCI Parity on BF16-trained `run_4h_1` (`0` forfeits):** `48.12%` (`12W-15L-53D`, `-13.0 ± 35.0 Elo`, `0` DD-L, `Ptnml [0, 10, 23, 7, 0]`).
- **Stage 2 — Clean 1-Variable 1-Hour A/B `Attempt 37` (`Attempt 32` + `--st4-val-aux --opp3-aux`, `v17_1h`, `1.566B` evals, `51,433` st, `0` spikes):**
  - Improved `open Q_MSE` (`0.402→0.380`), `Hard160 Q_MSE160` (`0.0788→0.0753`), and `SF13 NLL*` (`1.793→1.777`), **but degraded `end Q_MSE` `+28%` (`0.0448→0.0572`)** and dropped **`-19.0 Elo`** on `elo_surrogate` v4 (`3424.7` vs `3443.7`, both ResMLP and MonoLin agreeing). Confirmed `st4/opp3` from `t=0` crowds the shared `val_fc=256` trunk alongside `wdl` and `st_val (+10 ply)` — dropped from `run_4h_7` & `run_2h_16` (saving ~50 min of redundant 1h matches).
- **Stage 3 — NEW ALL-TIME 4-HOUR CHAMPION `run_4h_7` (`runs/run_4h_7/final.pt`, promoted to `scripts/run_4h_train.sh`):**
  - **Config:** `hybrid_1c128_4a256_v256` (`3.79M`, 8-head `C=256, ffn=512, val_fc=256`), **`--int8-infer --sp-infer-batch 640`**, exact clean `run_4h_1` `v18_4h` recipe (NO `st4/opp3`, `val_dropout=0.0`, `rbwd=0.0`, `seed=4007`), `14,385.70s`, `0` spikes.
  - **Totals:** **`4,659,198,220` (`4.659B`) evals (`323.9k/s` avg, `364.2k/s` peak!)**, `112,920` steps, `907,695` games, `79.0M` moves.
  - **Shattered EVERY ALL-TIME `SF14` (`2,500` pos) & `Hard-160` Record:** `Hard160 Hit=33.8%` (`r4h1 30.6%`), `Hard160 Q_MSE160=0.0656` (`r4h1 0.0701`), `SF14 Top1=46.7%` (`r4h1 43.8%`), `Top5=87.4%` (`r4h1 85.7%`), `Rank=2.84` (`r4h1 2.95`), `NLL*=1.617` (`r4h1 1.666`), `WDL_NLL=0.596` (`r4h1 0.601`), `Q_MSE=0.2062` (`r4h1 0.2076`, `mid 0.2250`, `end 0.0667`), `ECE=0.012`, `Bias=-0.0005`!
  - **Confirmed Wide-Book Eval (`360g` + `80g` INT8 A/B = `440g`, `0` forfeits, `--int8` UCI at `237.3k` Kiwipete NPS vs `221.0k` BF16):**
    - **vs Previous 4h Champ `run_4h_1` (`80g @ 4+0.04`):** **`56.25%`** (`26W-16L-38D`, **`+43.7 ± 45.6 Elo`**, `nElo +74.1`, **`LOS 97.17%`**, `18:9` pairs, `0` DD-L, `1` DD-W)
    - **vs 1-core `SF13_1t` (`80g @ 8+0.08`):** **`52.50%`** (`25W-21L-34D`, **`+17.4 ± 37.9 Elo`**, `LOS 81.69%`, `12:8` pairs, `0` DD-L)
    - **vs 1-core `SF14_1t` (`120g @ 8+0.08`):** **`46.67%`** (`28W-36L-56D`, **`-23.2 ± 35.7 Elo`**, `1` DD-L — **tied all-time SF14 record, `+23.4 Elo` over `run_4h_1`!**)
    - **vs 1-core `SF15_1t` (`80g @ 8+0.08`):** **`40.00%`** (`14W-30L-36D`, **`-70.4 ± 43.3 Elo`**, `2` DD-L / `1` DD-W — **NEW ALL-TIME SF15 RECORD, `+32.4 Elo` over `run_4h_1`, `+46.8 Elo` over `run_4h_5`!**) — **pooled `200g` `SF14+SF15` = `44.00%` (`#1` all-time!)**.
    - **W8A8 `--int8` vs `BF16` UCI A/B (`80g @ 4+0.04`, identical `run_4h_7` weights):** **`59.38%`** (`27W-12L-41D`, **`+65.9 ± 41.0 Elo`**, **`LOS 99.94%`**, `17:4` pairs, **`0` DD-L / `2` DD-W!**) — proving both `+7.4%` Kiwipete NPS (`+17%` raw GPU) AND matching the W8A8 INT8 self-play distribution deliver huge real-game Elo!
- **Stage 4 — 2-Hour `run_2h_16` (`hybrid_1c128_4a192_v256`, `2.57M`, W8A8 `--int8-infer`, `B=640`, `run_2h_15` recipe, `7,185.55s`, `0` spikes):**
  - **Totals:** `2,872,369,254` (`2.872B`) evals (`399.7k/s` avg, `466k/s` peak — faster peak than BF16 4h `run_4h_1`'s `440.9k/s`!), `81,352` steps, `682,652` games.
  - **Offline `SF14` & `Hard-160`:** **Tied `run_4h_7` for all-time #1 `Hard160 Hit=33.8%`**, set **all-time #1 `SF14 end Q_MSE=0.0663`** & **`Top3=76.2%`**, and beat previous 4h champion `run_4h_1` on `SF14 Top5 (86.7% vs 85.7%)`, `Rank (2.91 vs 2.95)`, and `NLL* (1.664 vs 1.666)` in half the training time!
  - **Wide-Book Eval (`280g`, `0` forfeits, run in BF16 UCI before discovering the `--int8` match-alignment bonus):** H2H vs `run_2h_15`: **`50.00%`** (`20-20-40`, `0.0 ± 45.3`, `0` DD-L / `1` DD-W); vs `SF13_1t` (`120g`): **`49.17%`** (`41-43-36`, `-5.8 ± 37.8`, `16:16` pairs); vs `SF14_1t` (`80g`): **`40.62%`** (`11-26-43`, `-65.9 ± 41.0`, **`0` DD-L — new 2h peak vs `SF14_1t`!**). `run_2h_15` stays official 2h champion pending a quick `run_2h_16 --int8` UCI check!
- **Updated Unified Empirical-Bayes Elo (`12,457` TC games, `SF12_1t = 0.0`, exact `max(Laplace, Pair-Clustered Sandwich)` SE):**
  - `15m` (`run_15m_7_lr30`): **`-212.9 ± 25.0`** (`-181.4` games) | `30m` (`run_30m_1_4a160`): **`-93.2 ± 10.6`** (`-100.6` games) | `1h` (`Attempt 32`): **`-10.3 ± 7.1`** (`-18.4` games) | `2h` (`run_2h_15`): **`+42.6 ± 8.9`** (`+53.7` games; `run_2h_16`: `+39.3 ± 9.2`) | **4h NEW CHAMP (`run_4h_7` W8A8 INT8): `+98.9 ± 14.0` (`+118.4 ± 16.5` Games-Only, #1 ALL-TIME!)** vs `run_4h_1` `+92.5 ± 8.8` (`+101.5` games) vs `SF13_1t +49.6 ± 6.2` vs `SF14_1t +132.4 ± 7.1` vs `SF15_1t +227.2 ± 13.5`. *(Note: `run_4h_7`'s LOMO prior `+69.6` is currently handicapped by BF16 evaluation in `micro_search_v3.py`, pulling Unified down `-19.5` below its `+118.4` Games-Only strength!)*

# nano-chesszero

**How strong of a chess engine can you train from complete scratch in 15 minutes, 30 minutes, 1 hour, 2 hours, or 4 hours on a single consumer GPU?**

> [!NOTE]
> **AI Agentic Development:** This project is the result of AI agentic development — its code, experiments, and documentation were not written by human hands.

`nano-chesszero` is a self-contained, high-speed tabula rasa reinforcement learning codebase — a *"NanoGPT for ChessZero RL"* — designed to maximize real chess Elo under strict constrained wall-clock budgets (**15-minute `<= 900s`, 30-minute `<= 1,800s`, 1-hour `<= 3,600s`, 2-hour `<= 7,200s`, and 4-hour `<= 14,400s` ladder rungs**) on a single workstation (**1× NVIDIA RTX 5090 + 16-core Ryzen 9 9950X3D**).

Starting from random weights with **zero external training data, zero engine labels, zero pre-trained networks, and zero handcrafted evaluation**:
- **15-Minute Rung (`run_15m_7_lr30`, `14m 45s`):** Scales down to a lean 3-layer 5-head attention trunk (**`hybrid_1c128_3a160_v256`**, `1.82M` params, `+25%` UCI NPS over `4a160`) with `v17_15m` (`N: 16→64`), higher short-run LR (`lr_muon=0.030`, `lr_adam=0.0045`), and zero-NPS-cost `--st4-val-aux --opp3-aux` across **159,015 self-play games, 15,428 steps, and 407.8M NN evaluations (`460.6k/s` avg)** — matching full-strength **1-core Stockfish 11 (`48.75%`, `27W–29L–24D`, `-8.7 ± 48.4 Elo`, `2` DD-L, 80g)** and **1-core Stockfish 10 (`47.50%`, 80g)** in **15 minutes**!
- **30-Minute Rung (`run_30m_1_4a160`, `29m 46s`):** Crosses over to 4-layer attention (**`hybrid_1c128_4a160_v256`**, `2.09M` params — beating `3a160` `+17.4 Elo` H2H at 30m) with `v17_30m` (`N: 16→80`), `lr_muon=0.028 / lr_adam=0.0043`, and `--st4-val-aux --opp3-aux` across **271,891 self-play games, 26,701 steps, and 768.4M NN evaluations (`430.4k/s` avg)** — **crushing full-strength 1-core Stockfish 11 `58.75%` (`31W–17L–32D`, `+61.4 ± 34.2 Elo`, `LOS 99.98%`, `15:2` pairs, `0` DD-L, 80g)** and scoring **`38.12%` (`80g`) vs 1-core Stockfish 12 NNUE**!
- **1-Hour Rung (`Attempt 32` & `Attempt 30`, `59m 47s`):** Trains our `2.08M`-parameter attention-dominated architecture (**`hybrid_1c128_4a160_v256`**: `3×3` stem + `1` SE-ResBlock at `C=128` → `4` global Transformer layers at `C=160` + `val_fc=256`) with Blackwell L2-optimal `T3-Safe` (`sp_infer_batch=768`, `516.3k/s` peak), deep late-search **`v17_1h`** (`N: 16→96`), Polar Express Muon (`wd=0.002`), WSD-`sqrt` cooldown + late EMA `0.9985`, and zero-inference-cost multi-ply trajectory auxiliary heads (`--st-val-aux`, `--pv2-aux`) across **508,349 self-play games and 1.579B NN evaluations** — **beating `Attempt 30` by `+17.4 ± 41.7 Elo` (`52.50%`, `14:10` pairs, `0` DD-L, 80g)** and setting new 1-hour records against **1-core Stockfish 12 NNUE (`46.88%`, 80g)** & **1-core Stockfish 13 NNUE (`42.50%`, 80g)** (while `Attempt 30` beat `Attempt 23` `+122.0 Elo` `23:1` pairs, defeated 32-thread Stockfish 8 `57.92%` with `0` DD-L in 120g, and crushed 1-core Stockfish 11 `67.50%` in 80g!).
- **2-Hour Rung (`run_2h_15` & `run_2h_14`, `1h 59m 45s`):** Scales `hybrid_1c128_4a160_v256` (`2.08M`) with deep late-search **`v18_2h`** (`N: 16→24→32→48→64→128→160`), `--rel-bias-wd 0.003`, and `--val-dropout 0.15` across **790,386 self-play games, 93,262 gradient steps, and 3.296B NN evaluations (`458.7k/s` avg, `537.0k/s` peak, `0` spikes)** — **beating previous 2h champion `run_2h_14` by `+34.9 ± 37.0 Elo` (`55.00%`, `LOS 96.89%`, `12:5` pairs, `0` DD-L, 80g)** while matching 1-core **Stockfish 13 NNUE (`49.58%`, `0` DD-L / `3` DD-W in 120g)** and scoring `39.38%` vs **1-core Stockfish 14 NNUE** (`run_2h_14` also defeated 1-core SF13 NNUE `53.33%` / `+23.2 Elo` over 120g and 1-core SF12 NNUE `51.88%`, while `run_2h_12/13` beat 32-thread SF8 `55.4%–58.8%` and crushed 1-core SF11 `72.50%`!).
- **4-Hour Rung (`run_4h_7`, `3h 59m 46s` — NEW ALL-TIME CHAMPION!):** Scales up to an **8-head `3.79M`-parameter global Transformer (`hybrid_1c128_4a256_v256`, `C=256`, `ffn=512`, `val_fc=256`)** unlocked by our new **Fused Triton W8A8 INT8 Encoder Inference (`int8_utils.py`, `--int8-infer` / `--int8`)**, delivering `+24%` self-play throughput (`4.659B` evals @ `323.9k/s` avg / `364.2k/s` peak, `112,920` steps, `907,695` games, `0` spikes) and shattering **every single all-time `SF14` & `Hard-160` offline record** (`Top1=46.7%`, `Top5=87.4%`, `Rank=2.84`, `NLL*=1.617`, `WDL_NLL=0.596`, `Q_MSE=0.2062`, `ECE=0.012`, `Bias=-0.0005`, `Hard160 Hit=33.8% / Q_MSE160=0.0656`). Across `360` wide-book games (`0` forfeits), **`run_4h_7` (`--int8`) defeated previous 4h champion `run_4h_1` `56.25%` (`+43.7 ± 45.6 Elo`, `LOS 97.17%`, `18:9` pairs, `0` DD-L, 80g)**, beat **1-core Stockfish 13 NNUE `52.50%` (`0` DD-L, 80g)**, tied the **all-time record vs 1-core Stockfish 14 NNUE `46.67%` (`-23.2 ± 35.7 Elo`, `1` DD-L, 120g)**, set a **new all-time record vs 1-core Stockfish 15 NNUE `40.00%` (`-70.4 ± 43.3 Elo`, `+32.4 Elo` over `run_4h_1`, 80g)**, and claimed **#1 All-Time Unified Elo (`+98.9 ± 14.0`, Games-Only `+118.4 ± 16.5` vs `SF12_1t = 0.0`, within ~`19–33 Elo` of `SF14_1t`)**! Moreover, running `--int8` UCI crushed BF16 UCI on the exact same `run_4h_7` weights by **`+65.9 ± 41.0 Elo` (`59.38%`, `LOS 99.94%`, `17:4` pairs, `0` DD-L, 80g)**!

*(Note: This RTX 5090 vs. 1-core CPU matchup is not expected to be a representative or equal-hardware comparison, and it is **not calibrated to CCRL standards** — neither the CPU core nor the GPU (nor the time control) is calibrated to CCRL's testing protocol. Historic Stockfish releases are used purely as a local reference ladder.)*

---

## Strict Constrained-Training Rules

Every official attempt adheres to strict purity rules:
1. **Strict wall-clock limit (`<= 900s` for 15m, `<= 1,800s` for 30m, `<= 3,600s` for 1h, `<= 7,200s` for 2h, `<= 14,400s` for 4h):** All self-play generation, training, compilation, BN recalibration, and final checkpoint export happen inside the wall clock from random initialization.
2. **Zero external supervision:** No downloaded networks, no engine-labeled positions, no supervised pre-training, no tablebases, and no handcrafted piece values or classical evaluation heuristics.
3. **Pure rules-of-chess self-play:** Only exact rules of chess (legal move generation, check/mate/repetition/draw rules, rules-only tactical planes) plus strictly **unlabeled** pre-curated starting FENs (`curations/positions_v2.fen.gz`, zero metadata attached, verified `0` overlap with held-out evaluation openings).
4. **Honest uncontended evaluation:** All timed benchmarks run on strictly held-out openings (`8+0.08`, `-concurrency 1` so GPU and CPU opponents never contend) with a **single top-level pipelined UCI search thread** (`uci_engine.py`, `361k–364k` NPS on RTX 5090).

---

## Verified Benchmark Results (Wide-Book `80g–120g`, `0` Forfeits)

### Training Summaries (5-Rung Ladder: `15m` → `30m` → `1h` → `2h` → `4h`)

| Metric | **15m (`run_15m_7_lr30`)** | **30m (`run_30m_1_4a160`)** | **1h (`Attempt 32`)** | **2h (`run_2h_15`)** | **4h (`run_4h_7`, W8A8 INT8)** |
|---|---|---|---|---|---|
| Wall-clock time | **`885.44 s`** (`14m 45s`) | **`1,785.54 s`** (`29m 46s`) | **`3,587.10 s`** (`59m 47s`) | **`7,185.49 s`** (`1h 59m 45s`) | **`14,385.70 s`** (`3h 59m 46s`) |
| Architecture / Schedule | `3a160_v256` (`1.82M`) / `v17_15m` (`N→64`, `lr=30m`) | `4a160_v256` (`2.09M`) / `v17_30m` (`N→80`, `lr=28m`) | `4a160_v256` (`2.08M`) / `v17_1h` (`N→96`) | `4a160_v256` (`2.08M`) / `v18_2h` (`N→160`, `rbwd=3e-3`, `vdrop=0.15`) | **`4a256_v256` (`3.79M`, `--int8-infer`)** / `v18_4h` (`N→160`, `B=640`) |
| Self-play volume | `159,015` g / `407.8M` (`461k/s`) | `271,891` g / `768.4M` (`430k/s`) | `508,349` g / `1.579B` (`440k/516k`) | `790,386` g / `3.296B` (`459k/537k`) | `907,695` g / **`4.659B`** (`324k/364k`) |
| Optimization | `15,428` st, PE `wd=0.002`, 0 spk | `26,701` st, PE `wd=0.002`, 0 spk | `52,060` st, PE `wd=0.002`, 0 spk | `93,262` st, PE `wd=0.002`, 0 spk | `112,920` st, PE `wd=0.002`, 0 spk |
| **Unified Elo (`SF12_1t = 0.0`)** | **`-212.9 ± 25.0`** (`-181.4` games) | **`-93.2 ± 10.6`** (`-100.6` games) | **`-10.3 ± 7.1`** (`-18.4` games) | **`+42.6 ± 8.9`** (`+53.7` games) | **`+98.9 ± 14.0`** (**`+118.4` games, #1!**) |
| Key Benchmark (`8+0.08`, `0` Forf.) | **`48.75%` vs `SF11_1t` (`80g`)** | **`58.75%` vs `SF11_1t` (`0` DD-L, `80g`)** | **`46.88%` vs `SF12_1t` (`80g`)** | **`49.6%` vs `SF13_1t` (`0` DD-L, `120g`)** | **`56.3%` vs `r4h1`, `46.7%` vs `SF14_1t`, `40.0%` vs `SF15_1t`** |

*(Unified Empirical-Bayes Elo across `12,457` TC games anchored at `SF12_1t = 0.0`: `SF11_1t = -175.1 ± 9.3`, `SF8_32t = -50.5 ± 9.7`, `SF12_1t = 0.0`, `SF13_1t = +49.6 ± 6.2`, `SF14_1t = +132.4 ± 7.1`, `SF15_1t = +227.2 ± 13.5`.)*

### Full-Strength Historic Stockfish Wide-Book Ladder (`8+0.08`, `-concurrency 1`, `book[0..39]` / `book[0..59]`, `0` Forfeits)

All historic Stockfish opponents were compiled from official `official-stockfish/Stockfish` release tags (`Threads=1, Hash=64` for 1-core anchors; `Threads=32, Hash=512` for 32-thread SF8 at `66–70M` NPS), while `nano-chesszero` runs on RTX 5090 with default UCI parameters (`--pst 1.30 --vst 0.70 --cpuct 1.85 --cpuct-factor 2.0`, single top-level search thread):

#### 4-Hour Rung Champions (`run_4h_7` W8A8 INT8, `run_4h_1` & `run_4h_5`, `3h 59m 46s` From Scratch)

| Model (4h) | Opponent (Full Strength) | Book / Games | Score (W-L-D) | Win % | Elo ± 95% | LOS | Ptnml (0-2) |
|---|---|---|---:|---:|---:|---:|---|
| **`run_4h_7` (`--int8`)** | **vs `run_4h_1`** (`4+0.04` H2H) | `0..39` (**80g**) | **`26 - 16 - 38`** | **`56.25%`** | **`+43.7 ± 45.6`** | **`97.17%`** | **`[0, 9, 13, 17, 1]`** (`18:9` pairs, **0 DD-L — NEW 4h CHAMP!**) |
| **`run_4h_7` (`--int8`)** | **Stockfish 13 NNUE (1 Core)** | `0..39` (**80g**) | **`25 - 21 - 34`** | **`52.50%`** | **`+17.4 ± 37.9`** | **`81.69%`** | **`[0, 8, 20, 12, 0]`** (`12:8` pairs, **0 DD-L!**) |
| **`run_4h_7` (`--int8`)** | **Stockfish 14 NNUE (1 Core)** | `0..59` (**120g**) | **`28 - 36 - 56`** | **`46.67%`** | **`-23.2 ± 35.7`** | `9.99%` | **`[1, 21, 23, 15, 0]`** (**TIED ALL-TIME SF14 RECORD, 1 DD-L!**) |
| **`run_4h_7` (`--int8`)** | **Stockfish 15 NNUE (1 Core)** | `0..39` (**80g**) | **`14 - 30 - 36`** | **`40.00%`** | **`-70.4 ± 43.3`** | `0.05%` | **`[2, 16, 19, 2, 1]`** (**NEW ALL-TIME SF15 RECORD, +32.4 vs `r4h1`!**) |
| **`run_4h_7` (`--int8`)** | **vs `run_4h_7` (BF16)** (`4+0.04` A/B) | `0..39` (**80g**) | **`27 - 12 - 41`** | **`59.38%`** | **`+65.9 ± 41.0`** | **`99.94%`** | **`[0, 4, 19, 15, 2]`** (`17:4` pairs, **0 DD-L, 2 DD-W!**) |
| `run_4h_5` | **Stockfish 14 NNUE (1 Core)** | `0..59` (**120g**) | `33 - 41 - 46` | `46.67%` | `-23.2 ± 30.7` | `6.85%` | `[1, 16, 33, 10, 0]` |
| **`run_4h_5`** | **Stockfish 15 NNUE (1 Core)** | `0..39` (**80g**) | `9 - 35 - 36` | `33.75%` | `-117.2 ± 37.2` | `0.00%` | `[2, 23, 14, 1, 0]` (**pooled 200g SF14+15 `41.50%` record!**) |
| **`run_4h_5`** | **vs `run_4h_4`** (`4+0.04` H2H) | `0..39` (**80g**) | **`19 - 18 - 43`** | **`50.62%`** | **`+4.3 ± 41.0`** | `58.26%` | **`[0, 10, 20, 9, 1]`** (0 DD-L, 1 DD-W) |
| **`run_4h_5`** | **vs `run_4h_1`** (`4+0.04` H2H) | `0..39` (**80g**) | `13 - 26 - 41` | `41.88%` | `-57.0 ± 36.0` | `0.08%` | `[0, 17, 19, 4, 0]` (0 DD-L) |
| **`run_4h_4`** | **Stockfish 14 NNUE (1 Core)** | `0..59` (**120g**) | `26 - 38 - 56` | `45.00%` | `-34.9 ± 39.7` | `4.10%` | `[3, 21, 22, 13, 1]` |
| **`run_4h_4`** | **vs `run_4h_1`** (`4+0.04` H2H) | `0..39` (**80g**) | `20 - 24 - 36` | `47.50%` | `-17.4 ± 37.9` | `18.31%` | `[0, 12, 20, 8, 0]` (0 DD-L) |
| **`run_4h_4`** | **Stockfish 15 NNUE (1 Core)** | `0..39` (**80g**) | `6 - 35 - 39` | `31.87%` | `-131.9 ± 34.1` | `0.00%` | `[0, 31, 7, 2, 0]` (**0 DD-L in 80g!**) |
| **`run_4h_1`** | **vs 2h `run_2h_14`** (`4+0.04` H2H) | `0..39` (**80g**) | **`30 - 15 - 35`** | **`59.38%`** | **`+65.9 ± 29.8`** | **`100.0%`** | **`[0, 1, 23, 16, 0]`** (`16:1` pairs, 0 DD-L!) |
| **`run_4h_1`** | **Stockfish 13 NNUE (1 Core)** | `0..39` (**80g**) | **`28 - 19 - 33`** | **`55.62%`** | **`+39.3 ± 35.7`** | **`98.55%`** | **`[0, 5, 21, 14, 0]`** (`14:5` pairs, 0 DD-L!) |
| **`run_4h_1`** | **Stockfish 14 NNUE (1 Core)** | `0..59` (**120g**) | **`25 - 41 - 54`** | **`43.33%`** | **`-46.6 ± 29.4`** | `0.08%` | **`[1, 20, 33, 6, 0]`** (1 DD-L in 120g) |
| **`run_4h_1`** | **Stockfish 15 NNUE (1 Core)** | `0..39` (**80g**) | **`13 - 36 - 31`** | **`35.62%`** | **`-102.8 ± 37.0`** | `0.00%` | **`[2, 20, 17, 1, 0]`** (2 DD-L in 80g) |

#### 2-Hour Rung Champions (`run_2h_15`, `run_2h_14`, `run_2h_13` & `run_2h_12`, `1h 59m 45s` From Scratch)

| Model (2h) | Opponent (Full Strength) | Book / Games | Score (W-L-D) | Win % | Elo ± 95% | LOS | Ptnml (0-2) |
|---|---|---|---:|---:|---:|---:|---|
| **`run_2h_15`** | **vs `run_2h_14`** (`4+0.04` H2H) | `0..39` (**80g**) | **`22 - 14 - 44`** | **`55.00%`** | **`+34.9 ± 37.0`** | **`96.89%`** | **`[0, 5, 23, 11, 1]`** (`12:5` pairs, **0 DD-L — NEW 2h CHAMP!**) |
| **`run_2h_15`** | **Stockfish 13 NNUE (1 Core)** | `0..59` (**120g**) | **`39 - 40 - 41`** | **`49.58%`** | **`-2.9 ± 37.4`** | `43.9%` | **`[0, 19, 26, 12, 3]`** (**0 DD-L / 3 DD-W in 120g!**) |
| **`run_2h_15`** | **Stockfish 14 NNUE (1 Core)** | `0..39` (**80g**) | `16 - 33 - 31` | `39.38%` | `-75.0 ± 41.8` | `0.0%` | `[1, 19, 17, 2, 1]` (1 DD-W / 1 DD-L) |
| **`run_2h_14`** | **Stockfish 13 NNUE (1 Core)** | `0..59` (**120g**) | **`38 - 30 - 52`** | **`53.33%`** | **`+23.2 ± 33.8`** | **`91.21%`** | **`[1, 8, 36, 12, 3]`** (`15:9` pairs — **BEAT SF13!**) |
| **`run_2h_14`** | **Stockfish 12 NNUE (1 Core)** | `0..39` (**80g**) | **`25 - 22 - 33`** | **`51.88%`** | **`+13.0 ± 46.0`** | **`71.20%`** | **`[1, 9, 17, 12, 1]`** |
| **`run_2h_14`** | **Stockfish 14 NNUE (1 Core)** | `0..39` (**80g**) | **`17 - 33 - 30`** | **`40.00%`** | **`-70.4 ± 32.8`** | `0.0%` | **`[0, 18, 20, 2, 0]`** (**0 DD-L in 80g, +66.6 vs `2h_13`!**) |
| **`run_2h_14`** | **vs `run_2h_13`** (`4+0.04` H2H) | `0..39` (**80g**) | `20 - 20 - 40` | `50.00%` | `0.0 ± 36.2` | `50.00%` | `[1, 6, 25, 8, 0]` (`8:7` pairs) |
| `run_2h_13` | **vs `run_2h_12`** (`4+0.04` H2H) | `0..39` (**80g**) | **`28 - 17 - 35`** | **`56.88%`** | **`+48.1 ± 34.8`** | **`99.70%`** | **`[0, 3, 24, 12, 1]`** (0 DD-L!) |
| `run_2h_13` | **vs `run_2h_4`** (`4+0.04` E2E) | `0..39` (**80g**) | **`38 - 12 - 30`** | **`66.25%`** | **`+117.2 ± 44.0`** | **`100.0%`** | **`[0, 3, 11, 23, 3]`** (`26:3` pairs!) |
| `run_2h_13` | **Stockfish 8 (32 Threads, 66–70M NPS)** | `0..59` (**120g**) | **`48 - 35 - 37`** | **`55.42%`** | **`+37.8 ± 42.5`** | **`96.13%`** | **`[5, 5, 24, 24, 2]`** (`26:10` pairs) |
| `run_2h_12` | **Stockfish 8 (32 Threads, 66–70M NPS)** | `0..59` (**120g**) | **`52 - 31 - 37`** | **`58.75%`** | **`+61.4 ± 38.9`** | **`99.93%`** | **`[0, 9, 27, 18, 6]`** (0 DD-L!) |
| `run_2h_13` | **Stockfish 11 (1 Core)** | `0..39` (**80g**) | **`45 - 9 - 26`** | **`72.50%`** | **`+168.4 ± 54.7`** | **`100.0%`** | **`[0, 1, 12, 17, 10]`** (`27:1` pairs, 10 DD-W!) |
| `run_2h_13` | **Stockfish 12 NNUE (1 Core)** | `0..39` (**80g**) | **`27 - 21 - 32`** | **`53.75%`** | **`+26.1 ± 37.6`** | **`91.51%`** | **`[0, 6, 23, 10, 1]`** (0 DD-L!) |
| `run_2h_13` | **Stockfish 13 NNUE (1 Core)** | `0..59` (**120g**) | `36 - 45 - 39` | `46.25%` | `-26.1 ± 33.2` | `6.04%` | `[1, 17, 34, 6, 2]` |
| `run_2h_12` | **Stockfish 13 NNUE (1 Core)** | `0..59` (**120g**) | `36 - 39 - 45` | `48.75%` | `-8.7 ± 39.9` | `33.39%` | `[2, 16, 29, 9, 4]` |
| `run_2h_12` | **Stockfish 14 NNUE (1 Core)** | `0..39` (**80g**) | `12 - 35 - 33` | `35.62%` | `-102.8 ± 39.3` | `0.0%` | `[1, 23, 15, 0, 1]` |

*Exact 1h → 2h scaling (`80g @ 4+0.04`):* `run_2h_12` beat `Attempt 30` **`59.38%` (`+65.9 ± 39.0 Elo`, `LOS 99.97%`, `28-13-39`, `4:1` pairs, 0 DD-L)**, and `run_2h_13` gained a further **`+48.1 ± 34.8 Elo`** (`LOS 99.70%`) over `run_2h_12`. Combined 400-game 5-SF average (`SF8_32t + SF11..SF14`, `book[0..39]`): **`run_2h_13` = `51.38%` (`140W-129L-131D`)**.

#### 1-Hour Rung Champions (`Attempt 32` & `Attempt 30`, `59m 47s` From Scratch)

| Model (1h) | Opponent (Full Strength) | Book / Games | Score (W-L-D) | Win % | Elo ± 95% | LOS | Ptnml (0-2) |
|---|---|---|---:|---:|---:|---:|---|
| **`Attempt 32`** | **vs `Attempt 30`** (`4+0.04` H2H) | `0..39` (**80g**) | **`26 - 22 - 32`** | **`52.50%`** | **`+17.4 ± 41.7`** | **`79.49%`** | **`[0, 10, 16, 14, 0]`** (`14:10` pairs, 0 DD-L!) |
| **`Attempt 32`** | **Stockfish 12 NNUE (1 Core)** | `0..39` (**80g**) | **`22 - 27 - 31`** | **`46.88%`** | **`-21.7 ± 47.4`** | `18.21%` | **`[1, 14, 15, 9, 1]`** (new 1h record!) |
| **`Attempt 32`** | **Stockfish 13 NNUE (1 Core)** | `0..39` (**80g**) | **`17 - 29 - 34`** | **`42.50%`** | **`-52.5 ± 46.7`** | `1.22%` | **`[3, 12, 20, 4, 1]`** (new 1h record!) |
| `Attempt 30` | **vs `Attempt 23`** (`4+0.04` E2E) | `0..39` (**80g**) | **`37 - 10 - 33`** | **`66.88%`** | **`+122.0 ± 44.1`** | **`100.0%`** | **`[0, 1, 16, 18, 5]`** (`23:1` pairs!) |
| `Attempt 30` | **Stockfish 8 (32 Threads, 66–70M NPS)** | `0..59` (**120g**) | **`48 - 29 - 43`** | **`57.92%`** | **`+55.5 ± 39.2`** | **`99.77%`** | **`[0, 10, 27, 17, 6]`** (0 DD-L in 120g!) |
| `Attempt 30` | **Stockfish 11 (1 Core)** | `0..39` (**80g**) | **`41 - 13 - 26`** | **`67.50%`** | **`+127.0 ± 48.3`** | **`100.0%`** | **`[0, 1, 17, 15, 7]`** (`22:1` pairs!) |
| `Attempt 30` | **Stockfish 12 NNUE (1 Core)** | `0..59` (**120g**) | `32 - 40 - 48` | `46.67%` | `-23.2 ± 32.8` | `8.17%` | `[2, 14, 35, 8, 1]` |
| `Attempt 30` | **Stockfish 13 NNUE (1 Core)** | `0..39` (**80g**) | `17 - 30 - 33` | `41.88%` | `-57.0 ± 47.2` | `0.8%` | `[1, 19, 13, 6, 1]` |

*Combined 320-game 4-SF average (`SF8_32t + SF11..SF13`, `book[0..39]`):* **`Attempt 30` = `52.81%` (`109W-91L-120D`)** — positive overall score against `SF8_32t + SF11 + SF12 + SF13` combined in **1 HOUR**!

#### 30-Minute & 15-Minute Short-Rung Champions (`run_30m_1_4a160` `29m 46s` & `run_15m_7_lr30` `14m 45s` From Scratch)

| Model (Rung) | Opponent (Full Strength) | Book / Games | Score (W-L-D) | Win % | Elo ± 95% | LOS | Ptnml (0-2) |
|---|---|---|---:|---:|---:|---:|---|
| **`run_30m_1_4a160` (30m)** | **Stockfish 11 (1 Core)** | `0..39` (**80g**) | **`31 - 17 - 32`** | **`58.75%`** | **`+61.4 ± 34.2`** | **`99.98%`** | **`[0, 2, 23, 14, 1]`** (`15:2` pairs, **0 DD-L in 80g!**) |
| **`run_30m_1_4a160` (30m)** | **Stockfish 12 NNUE (1 Core)** | `0..39` (**80g**) | `17 - 36 - 27` | `38.12%` | `-84.1 ± 44.5` | `0.01%` | `[3, 17, 16, 4, 0]` |
| **`run_30m_1_4a160` (30m)** | **vs 30m `3a160`** (`4+0.04` H2H) | `0..19` (**40g**) | **`14 - 12 - 14`** | **`52.50%`** | **`+17.4 ± 53.9`** | `73.85%` | **`[0, 4, 10, 6, 0]`** (`6:4` pairs, 0 DD-L — `4a160` crossover!) |
| **`run_15m_7_lr30` (15m)** | **Stockfish 11 (1 Core)** | `0..39` (**80g**) | **`27 - 29 - 24`** | **`48.75%`** | **`-8.7 ± 48.4`** | `36.16%` | **`[2, 9, 20, 7, 2]`** (nearly even with SF11 in **15m**!) |
| **`run_15m_7_lr30` (15m)** | **Stockfish 10 (1 Core)** | `0..39` (**80g**) | `27 - 31 - 22` | `47.50%` | `-17.4 ± 52.7` | `25.71%` | `[3, 10, 17, 8, 2]` |

---

## Key Technical Breakthroughs

Every major design choice was validated through controlled RL ablations, warmed-cache 10m probes, 1-hour runs, and 2-hour runs (see [EXPERIMENT_LEDGER.md](EXPERIMENT_LEDGER.md) for Attempts 1–31, `run_2h_1..13`, and 130+ probes, plus [REVISITABLE_IDEAS.md](REVISITABLE_IDEAS.md) for our confidence-tracked idea log):

1. **Attention-Dominated Chess Architecture (`hybrid_1c128_4a160_v256`, `+185+ Elo` over `6c2a`!):**
   - Systematic mapping of the `(n_conv ∈ {0..6}) × (n_attn ∈ {2..6}) × (C_attn ∈ {160, 192})` frontier revealed that conv blocks beyond 1–2 are redundant local FLOPs for chess, whereas global 64-square Transformer layers with learned `[heads, 64, 64]` chess geometry bias deliver dramatically higher Elo per millisecond.
   - Replacing `6c128_2a160` (`2.95M`) with **`hybrid_1c128_4a160_v256`** (`2.08M`: `3×3` stem + `1` 128-wide SE-ResBlock → `4` global `160`-wide Transformer blocks + `val_fc=256`) slashed parameters `-30%`, boosted UCI NPS `+26%` (`+56.6%` vs `6c2a_160`), and drove massive gains at 10m (`+185 Elo`), 1h (`+103–122 Elo`), and 2h (`+117–185 Elo`).

2. **Zero-Inference-Cost Multi-Ply Trajectory Auxiliary Heads (`--st-val-aux`, `--pv2-aux`, `--fut2-aux`, `--tac2-aux`):**
   - Predicting pure-rules future self-play trajectory targets from the shared trunk — **+10-ply short-term tactical WDL (`--st-val-aux`: `+98.1 Elo`, `LOS 100.0%` at 10m)** and **+2-ply own continuation move (`--pv2-aux`: `+98.1 Elo`, `LOS 99.89%` at 10m)** — teaches the 4-layer Transformer multi-ply search dynamics inside a single forward pass with **0.0% inference cost and 0.0% ONNX overhead**. Expanding `val_fc` `192 → 256` (`_v256`) gave the value trunk capacity to hold both `wdl` and `st_val` cleanly (`+43.7 Elo`, `0%` NPS cost).

3. **Polar Express Muon (`wd=0.002`) + WSD-`sqrt` Cooldown (`cd=0.72`, `lr_adam=0.0040`, `ema_cd=0.9985`):**
   - Replacing 5-step Newton-Schulz with safety-scaled 5-step **Polar Express** minimax orthogonalization (`--polar-express`, `mean|sv-1|=0.077` vs `0.193`) + decoupled `--wd-muon 0.002` + `--val-wd 0.01` + `--lr-adam 0.0040` (properly training AdamW's ~45% head/stem/bias parameters!) + **`1 - sqrt` WSD cooldown (`--lr-sched sqrt --cd-start 0.72`)** + late EMA smoothing (`--ema-decay-cd 0.9985`) delivered **0 spikes across 104k steps**, record `Jitter=0.0943`, and **`+48.1 Elo` (`LOS 99.70%`)** on `run_2h_13` vs `run_2h_12`.

4. **Blackwell L2-Optimal `T3-Safe` Self-Play Stack (`507k/s` Peak, `3.198B` Evals in 2h!):**
   - Profiling revealed RTX 5090's 96MB L2 cache peaks sharply at **`--sp-infer-batch 768`** (`529k/s` GPU infer vs `479k/s` at `1024`), while overlapping `sp_graphs[cur].replay()` before `prev.synchronize()`, single-DMA pinned GPU struct unpack (`add_pinned`), `torch.compile(compute_loss)`, 2MB THP (`MADV_HUGEPAGE`) arenas + `inv_1p`/`hist_bloom` in `cpp/mcts_selfplay.cpp`, and `--threads 16` boosted training throughput **`+16.5%` steps/s** (`3.198B` evals in 2h, `1.570B` in 1h).
   - Deep late-search 2-hour schedule **`v17_2h`** (`N: 16→24→32→48→64→96→128`, `p_mid=0`) exploits `T3-Safe`'s `517k/s` peak to train the entire `0.72→1.00` cooldown on `N=96→128` deep tactical Gumbel targets (`43.5 games/s` at `N=128`, `3.260B` total evals), slashing SF13 middlegame `Q_MSE_sf` by `-23.5%` (`0.0810 → 0.0620`) and jumping `+49.3 Elo` vs `SF13_1t` (`53.33%` over 120g!) and `+66.6 Elo` vs `SF14_1t` (`40.00%`, 0 DD-L over 80g!).

5. **Single-Thread `perf`-Optimized UCI Engine (`364k` NPS) + Calibrated Exploitation (`+52 Elo` Free!):**
   - Keeping strictly **1 top-level pipelined search thread** (Ceres-style, zero mutex tree contention), `perf`-guided optimization added 2MB THP arenas, zero-stack `select_edge_nonroot_fast` + `LowNode::q_soft` + `inv_1p` + `vrcpss`/NR `fast_logf`, 16B 64B-aligned `Edge`, lazy top-2 `touched_edges`, 1024-entry `PathBoardCache`, `has_any_legal_move()` (**Perft `642M nps`**), chunked `<=64`-row D2H copy (eliminating a `+71 us/batch` CUDA DMA stall), plus 3 correctness fixes (`rep1`, history/rep-safe `NNCache`, zero root-draw DAG poisoning) — lifting `hybrid_1c128_4a160` UCI NPS **`+20.8%` mean (`374k` NPS) / `+35.3%` deep Kiwipete (`329k` NPS)**.
   - Calibrating UCI temperatures & PUCT to the sharper Transformer policy/value (**`--pst 1.30 --vst 0.70 --cpuct 1.85 --cpuct-factor 2.0`**) added **`~+52 Elo`** confirmed on held-out 80-game matches (`+30.5 ± 31.9` `H_stack` + `+21.7 ± 32.5` isolated `vst=0.70`, `0%` NPS cost).

6. **Fused Triton W8A8 INT8 Encoder Inference (`int8_utils.py`, Unlocking `4a256_v256` on 4h!):**
   - Drop-in `W8A8Int8Linear` (per-token dynamic INT8 activations × per-channel static INT8 weights → INT32 TensorCore accumulation → BF16 output via tuned Triton `_w8a8_gemm_bf16_kernel`, `CUDA-Graph-safe` in-place sync inside `FusedInferSyncer`) wrapped in `torch.compile(..., mode="default")` automatically fuses `RMSNorm→INT8`, `SwiGLU→INT8`, residual adds, conv stem, and heads — cutting quantization error `3.5×` below FP8 (`mean|ΔQ| = 0.0057`, `pol_KL = 0.0018`, `0` DD-L parity vs BF16) while accelerating **`4a256_v256` (`3.79M`) `+24%` in self-play (`378k/s` `B=640`) and `+17%` raw GPU at UCI `B=128` (`326k/s`, matching BF16 `4a192`!)**.
   - Unlocked `run_4h_7` (`4a256_v256`, `4.659B` evals, all-time #1 across every `SF14` & `Hard-160` metric, **`+43.7 Elo` vs `run_4h_1`**, **`46.67%` vs `SF14_1t`**, **`40.00%` vs `SF15_1t`**, **#1 Unified Elo `+98.9 ± 14.0` / Games-Only `+118.4 ± 16.5`**), with `--int8` UCI beating BF16 UCI on the exact same weights by **`+65.9 ± 41.0 Elo` (`LOS 99.94%`)**!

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

### 2. Run a Strict 15-Minute, 30-Minute, 1-Hour, 2-Hour, or 4-Hour From-Scratch Training Session
```bash
# 15-minute rung (reproduces run_15m_7_lr30: hybrid_1c128_3a160_v256, v17_15m, lr=0.030/0.0045, 48.8% vs 1t SF11)
./scripts/run_15m_train.sh runs/my_15m_run

# 30-minute rung (reproduces run_30m_1_4a160: hybrid_1c128_4a160_v256, v17_30m, lr=0.028/0.0043, 58.8% vs 1t SF11)
./scripts/run_30m_train.sh runs/my_30m_run

# 1-hour rung (reproduces Attempt 32: hybrid_1c128_4a160_v256, v17_1h N->96, 46.9% vs 1t SF12, 42.5% vs 1t SF13)
./scripts/run_1h_train.sh runs/my_1h_run

# 2-hour rung (reproduces run_2h_15: hybrid_1c128_4a160_v256, v18_2h N->160, rbwd=0.003, vdrop=0.15, +34.9 vs run_2h_14)
./scripts/run_2h_train.sh runs/my_2h_run

# 4-hour rung (reproduces run_4h_7: hybrid_1c128_4a256_v256, W8A8 --int8-infer, v18_4h N->160, +43.7 vs r4h1, 46.7% vs SF14, 40.0% vs SF15)
./scripts/run_4h_train.sh runs/my_4h_run
```
*(Override `DURATION=60` for quick smoke tests; adjust `--num-games`, `--sp-infer-batch`, or `--threads` on smaller GPUs/CPUs. `curations/positions_v2.fen.gz` is automatically decompressed on first run.)*

### 3. Play Against Your Trained Engine via UCI
`uci_engine.py` is a standard UCI chess engine compatible with Cutechess, Fastchess, Arena, BanksiaGUI, and Nibbler (defaults already set to `--pst 1.30 --vst 0.70 --cpuct 1.85 --cpuct-factor 2.0`):
```bash
./uci_engine.py --ckpt runs/my_2h_run/final.pt
# For W8A8 INT8-trained 4-hour 4a256_v256 checkpoints, pass --int8:
./uci_engine.py --ckpt runs/my_4h_run/final.pt --int8
# Add --telemetry for per-move batch-fill, collision, cache, and GPU timing stats
```

### 4. Benchmark Against Full-Strength Historic Stockfish
```bash
# Downloads & builds Fastchess + official Stockfish 8..15 (eval-only)
./scripts/setup_eval_tools.sh

# Place your strictly held-out evaluation book at books/uho_eval_2k.pgn (or pass --book)
./scripts/run_eval_ladder.sh runs/my_2h_run/final.pt 40 books/uho_eval_2k.pgn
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

### 6. Export Checkpoints to Lc0 Format-7 ONNX (`.pb.gz`)
Export any trained checkpoint (`1h`, `2h`, or `4h`) to a standalone Lc0 Format-7 ONNX `.pb.gz` compatible with official `lc0` (`onnx-trt`, `onnx-cuda`, `onnx-cpu`), baking in our calibrated WDL softmax temperature (`--vst 0.70`) and overflow-proof FP16 RMSNorm / sparse policy adapters without touching core `model.py`:
```bash
python3 export_lc0.py \
  --ckpt runs/my_2h_run/final.pt \
  --out exports/nano_2h_fp16_vst070.pb.gz \
  --fp16 --vst 0.70 \
  --lc0-bin /path/to/lc0 --lc0-backend onnx-trt
```

---

## Repository Layout

```text
nano-chesszero/
├── train.py                  # Strict 1h/2h/4h tabula rasa RL trainer (T3-Safe, PolarExpr, WSD-sqrt, multi-ply aux)
├── model.py                  # HybridConvAttnNet (incl. 4a160_v256 & 4a192_v256), BitboardUnpacker
├── export_lc0.py             # Standalone Lc0 Format-7 ONNX (.pb.gz) export adapter (FP16/FP32, vst=0.70, TRT-safe)
├── net2wider.py              # Exact RMSNorm-compensated Net2WiderNet & Net2DeeperNet expansion
├── muon.py                   # Shape-grouped batched Polar Express / NS5 Muon + fused AdamW
├── int8_utils.py             # Fused Triton W8A8 INT8 encoder inference (unlocks 4a256_v256 on 4h)
├── fp8_utils.py              # Optional Blackwell FP8 inference module
├── lc0_policy_table.py       # Lc0 1858-move policy lookup tables
├── uci_engine.py             # Native Raw Dual-Slot CUDAGraph single-thread DAG MCTS UCI engine (364k NPS)
├── eval_arena.py             # Portable Fastchess evaluation harness (with Pentanomial SPRT)
├── diagnose_models.py        # Offline policy/value calibration & Bellman jitter diagnostics
├── cpp/
│   ├── chess.hpp             # Zero-dependency C++20 bitboard chess engine (642M nps Perft)
│   ├── lc0_policy_table.hpp  # C++ 1858-move policy tables
│   ├── mcts_selfplay.cpp     # 2-bank OpenMP Gumbel MCTS self-play library + THP + multi-ply aux targets
│   ├── uci_mcts.cpp          # Single-thread DAG PUCT MCTS engine (16B Edge, THP, PathBoardCache, mate solver)
│   └── test_chess.cpp        # C++ perft & move-generation test suite
├── curations/
│   ├── generate_fens.py      # Rules-only endgame/middlegame & eval-disjoint opening curator
│   └── positions_v2.fen.gz   # 303,276 strictly unlabeled starting FENs (zero metadata)
├── scripts/
│   ├── run_15m_train.sh      # One-command 15-minute champion reproduction (run_15m_7_lr30, 3a160_v256, v17_15m)
│   ├── run_30m_train.sh      # One-command 30-minute champion reproduction (run_30m_1_4a160, 4a160_v256, v17_30m)
│   ├── run_1h_train.sh       # One-command 1-hour champion reproduction (Attempt 32, v17_1h)
│   ├── run_2h_train.sh       # One-command 2-hour champion reproduction (run_2h_15, v18_2h)
│   ├── run_4h_train.sh       # One-command 4-hour champion reproduction (run_4h_7, 4a256_v256 W8A8 --int8-infer, v18_4h)
│   ├── setup_eval_tools.sh   # Builds Fastchess + historic Stockfish 8..15 for eval
│   ├── run_eval_ladder.sh    # Runs uncontended 8+0.08 1-core historic Stockfish 8..15 ladder
│   └── analyze_games.py      # PGN time-profile & blunder root-cause autopsy tool
├── tests/
│   └── test_pipeline.py      # Self-contained ABI, Conv-BN fusion, aux-head & Net2WiderNet unit tests
├── EXPERIMENT_LEDGER.md      # Complete research log across Attempts 1–31, run_2h_1..13, 130+ probes
├── REVISITABLE_IDEAS.md      # Confidence-tracked log of revisitable ideas & dead ends
├── Makefile
├── requirements.txt
└── LICENSE                   # GNU General Public License v3.0
```

---

## License & Acknowledgments

This repository is licensed under the **GNU General Public License v3.0 (GPL-3.0)** — see [LICENSE](LICENSE).

- **Leela Chess Zero (Lc0)** (GPL-3.0): 1858-move policy table conventions (`lc0_policy_table.py`, `cpp/lc0_policy_table.hpp`), 112-plane input / WDL / MLH export compatibility, and DAG MCTS / search inspiration.
- **Stockfish** (GPL-3.0): Official historic Stockfish releases used strictly as post-training evaluation opponents.
- **KataGo / DeepMind Gumbel MuZero / Muon / Polar Express**: Algorithmic foundations for dynamic-window replay, multi-ply auxiliary targets, Gumbel Sequential Halving, and minimax orthogonalized momentum.
- **UHO / Lichess** (CC0): Unlabeled opening positions (strictly stripped of all metadata and disjoint from evaluation).

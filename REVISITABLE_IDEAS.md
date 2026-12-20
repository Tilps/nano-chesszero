# Revisitable Ideas & Rejection Confidence Log

Small-sample matches (20–40 games) have a 95% confidence interval of roughly **±70 to ±110 Elo**. A genuine `+25 Elo` gain has a ~25–35% chance of scoring slightly negative at 20–40 games, and several promising ideas were tested while **confounded** by unrelated bugs (e.g. post-growth LR spikes or shallow-vs-deep node scaling).

This document separates **confidently dead ideas** from **low-sample or confounded ideas worth revisiting** when higher-EV ideas thin out.

---

## 1. Noisy / Confounded Ideas — Revisit at Higher Budgets or Clean Conditions

| Idea | Where Tested | Observed Result (Sample) | Why It Might Still Work / Condition to Retest |
| :--- | :--- | :--- | :--- |
| **Counterfactual 2nd-best-move forking (`alt_fork_p=0.80`) — EARLY-ONLY (`0.06..0.25`)** | Attempt 13/15 (`1h`), `Z1..Z3` (`200s`) | `+112..165 Elo` in `200s`; A15 (`0.06..0.72`) tied A12 vs SF11 (`48.75%`) & H2H (`49.5%`), **but lost `1-25-14` (`20%`) vs SF12 NNUE** (vs A12's `38.3%` over 60g) | Long `alt-fork` (`35%` until `0.72`) diluted opening-game volume (`opening Mist 7.4% vs 4.8%`) and shifted value bias `+0.067`. Retest **early-only bootstrap (`0.06..0.25`)** or pure full-game `100%` on-policy runs! |
| **Late-only dynamic `sample_reuse` (`1.25 -> 1.85` after growth, `sw=0.0`)** | `P1/P1B` (`200s`), Attempt 16 (`1h`) | `P1` won `+154 Elo` (`37-12-11`, LOS `100%`) in `200s`; flat `2.40 + sw=0.30` in A16 lost `-53 Elo` due to `gn=24.78` explosions & early `tr=50%` starvation | **Confounded by `sw=0.30` & early flat `2.40`!** Attempt 15 telemetry proved `tr=12%` late on `C=160`; ramp `sample_reuse` to `1.8–2.0` **only after `frac>=0.36`** with `sw=0.0`! |
| **Move-number opening time curve (instead of flat `tm_div`)** | `uci_tm24_fp16mb192` (`4+0.04`, 60g) | `tm_div=24 + mb=192 + fp16` scored `13-15-32` (`48.33%`) vs `tm_div=15.5 + mb=128` | **Confounded by `mb=192` (`2.3×` collisions) and `log_pace` damping `tm_div`!** Test an explicit opening-move multiplier `min(1.0, 0.55 + 0.045*mv)` cleanly at `mb=128` on `8+0.08` (80g+). |
| **Deeper late search `v11_deep` (`N: 16->24->40->64->96`)** | `p2_v11deep` (`200s`, 60g) | `23-25-12` (`48.33%`) vs `v7`, **but slashed `Q_MSE` (`0.2514` vs `0.2687`) and `P<0.5%` (`6.8%` vs `9.9%`)** | Only trailed in `200s` due to 17% fewer steps; **prime candidate for 1h (with late `sample_reuse=1.8`) and 2h rungs** to fix middlegame tactical value blindness! |
| **Tighter calibrated resign (`|Q|>=0.90, 14%` disabled)** | Attempt 16 (`1h`), `p2_v11deep` (`200s`) | Verified **`0.6%` false-resign rate** via new telemetry! | Cleanly verified safe! Keep in Attempt 17+ (`+6–10%` games/hr with `<1%` false resigns). |
| **100% alt-fork (`alt_fork_p=1.0, fork_p=0.28`)** | `z2_alt100` (`200s`) | `17-15-8` (`+17 Elo` vs `x2_altfork`, 40g) | Within noise of `z1_alt85` (`20-15-5`, `+44 Elo`); `Q_MSE` was slightly higher (`0.415`). Revisit ratio `0.70 / 0.85 / 1.00` once annealed `--fork-end` is proven in 1h. |
| **2-stage `128 -> 160 -> 192` (`5.52M`, `157k` NPS)** | Attempt 14 (`1h`) | `14-23-23` (`-53 Elo` vs A12 at `2000n`) | **Budget-confounded, not broken:** zero LR spikes, all-time record offline policy (`SF_T3=64.7%, NLL*=2.014`), but `C=192` only got 22m (`~8k` steps) to converge value (`Q_MSE=0.3992`). **Prime candidate for the 2-hour rung** (or earlier 2nd growth at `t=28m` in 1h). |
| **Intermediate `pst=1.55–1.65` at Time Control** | Attempt 12 (`2000n`, `10000n`) | `+70 Elo` at `2000n`, `3-3-14` (`±0`) at `10000n` (20g) | **TC-only NPS effect untested!** Slightly wider trees reduce `coll_cnt`, improve GPU `batch_fill`, and shorten `path_len` — potentially winning at TC even when flat at fixed `10k` nodes. Retest at `4+0.04` / `8+0.08` (80g+) with new UCI telemetry. |
| **Sharper value temperature `vst=0.80` at Time Control** | Attempt 12 (`2000n`, 40g) | `12-9-19` (`+26 Elo`, wide CI) | Only tested at `2000n` and bundled with bad `pst=1.85` at `8+0.08`. Retest `vst=0.80` vs `0.90` cleanly at `8+0.08` with `pst=1.45–1.55`. |
| **Late-run zero-rollout deep re-evaluation (`x4_late_re`) WITHOUT `alt-fork`** | `x4_late_re` (`200s`), `y1_stack` (`200s`) | Alone: `20-14-6` (`+53 Elo` vs `x0_base`, 40g); Stacked on `x2`: `-98 Elo` (`10-21-9`) | Lost when stacked on `alt-fork`, possibly because `reeval_sims=128` had stale `z` and competed for eval budget. Could revisit *only* in late cooldown (`frac > 0.80`, after `--fork-end`) with `reeval_q_blend=0.5` and deeper `N=256`. |
| **`wdl_weight` / `pol_weight` / `td_lambda` fine tuning** | Early `v6/v7` probes (`200s`, 20–40g) | `wdl_weight=2.0, td_lambda=0.97` won on smaller nets | Optimal loss balance may shift on `C=160` / `C=192` and with `alt-fork` + `opp-aux` + `tac-aux`. Revisit at 60–80g once major levers saturate. |
| **Curated FEN starting mix (`p_end / p_mid / p_open / p_start`)** | `v7` schedule (`curations/positions_v2.fen`) | Strong gain over pure startpos | Endgame share / late annealing hasn't been swept since adding `alt-fork`. Revisit after phase-stratified game autopsy shows whether opening, middlegame, or endgame is our weakest phase. |
| **Uncertainty-weighted MCTS / `soft_beta` / `ro_q_weight` at deep search** | Early UCI v5/v6 tests (`20–40g`) | Neutral or slight regression at 20g | Low sample sizes; optimal values depend on model `ECE` and `T_val*` (which improved significantly by Attempt 12). Revisit at 80g+ TC once network calibration stabilizes. |
| **Resign threshold (`|Q|>=0.93`, `resign_plies=4`, `18%` disabled)** | Attempt 12/13/14 | Unmeasured false-resign rate! | Previously calibrated by eye without false-resign telemetry. Re-tune directly from measured `false_res_pct` once telemetry is live. |

---

## 2. High-Confidence Rejections (Do Not Repeat Without Structural Redesign)

| Idea | Where Tested | Observed Result | Why Confidently Dead |
| :--- | :--- | :--- | :--- |
| **Playout Cap Randomization (`p_full=0.40`, `v2_pcr`)** | `v2_pcr` (`200s`) | **`-319 Elo`** vs 100%-policy Gumbel | Throwing away 60% of policy supervision under 1h wall-clock budget starves policy head far more than extra fast moves help value. |
| **Early continuous zero-rollout re-evaluation (`x3_reeval25`)** | `x3_reeval25` (`200s`) | **`-285 Elo` (`4-31-5`)** | Re-evaluating stale-`z` positions continuously from early training poisons value targets with obsolete outcomes. |
| **2× wider policy/value heads (`v5_bh128`) on `C=128`** | `v5_bh128` (`200s`) | **`-215 Elo`** | Wastes compute in heads instead of trunk; cuts eval throughput heavily. |
| **Gumbel `m=8` (`v3_sp_mcts`) vs `m=16`** | `v3_sp_mcts` (`200s`) | **`-98 Elo`** | Too few root candidates hurts policy diversity and tactical discovery. |
| **High `pst=1.85` at deep search (`10k–50k` nodes)** | A12 `10000n` & `8+0.08` vs SF12 | **`-89 Elo` (`3-8-9`, LOS `97.5%`)** at `10k`; `35%` vs `45%` vs SF12 | Over-flattening priors at deep search wastes tens of thousands of visits on weak moves; outweighs any collision speedup. |
| **`dag_mode=2` (`dag_classic` catch-up backup)** | `UCI v7` (`8+0.08` / `2000n`) | **`-53 Elo` (LOS `97.2%`)** | Inflates fake `root_v` counts and breaks SmartPruning + real NPS. |
| **Omitting `--tac-aux` + `play_noise=0.20` (`Attempt 11`)** | Attempt 11 (`1h`) | `9-15-16` vs A9; `+80 Elo` recovered in A12 | Tactical auxiliary supervision (`--tac-aux`) + full Gumbel play diversity (`play_noise=1.0`) are major pillars. |
| **High post-growth LR (`grow_lr_scale=0.90`, `grad_clip=2.0`) with `alt-fork`** | Attempt 13 (`1h`) | 3 severe Muon loss spikes (`pol 1.13->1.34`) | Fixed cleanly by `--grow-lr-scale 0.74 --grad-clip 1.0` + `250`-step post-growth warmup (0 spikes in A14/A15). |
| **Joint Policy+Value KL `surprise_weight=0.30` with high `sample_reuse` in 1h** | Attempt 16 (`1h`) | `-53 Elo` (`14-23-23` vs A12), 4 gradient explosions (`gn=3.6..24.8`), `clip=50–85%` | Upweighting high-value-KL outliers (`3×`) amplifies noisy outcome-flipped blunders in replay and destabilizes Muon over 50k steps. |
| **Larger UCI `minibatch=192` (`coll/b=30.8` vs `13.6`)** | `4+0.04` TC (60g) | `13-15-32` (`48.33%`) despite `+11%` higher NPS | `2.3×` higher collision rate / batching loss offsets `+11%` NPS on `hybrid_6c2a_160`. Revisit only on much larger/slower networks (`C>=256`). |

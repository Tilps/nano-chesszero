#!/usr/bin/env python3
"""Offline PGN Blunder Autopsy, Time-Management Audit & Phase-Stratified Network Diagnostics.

Analyzes saved fastchess PGNs (e.g., Model vs Stockfish 11/12) to pinpoint *where* and *why*
Elo is actually being lost:
  1. Time-usage profile by move-number bucket (Model vs SF): catches early-move time burn or
     middlegame time trouble.
  2. Loss-autopsy via Stockfish's own PGN eval trajectory: locates the exact first mistake
     (dW >= 0.12) and blunder (dW >= 0.25) in every loss & missed-win draw, bucketed by game phase
     (Opening >=25 pieces, Middlegame 13..24 pieces, Endgame <=12 pieces) and move time.
  3. Phase-stratified network diagnostics (when --ckpt is supplied):
     - SF move Top-1/3/5 accuracy, Policy NLL, Value Q_MSE & bias split by Opening/Mid/Endgame.
     - On actual game-losing blunders: was it a Policy blind spot (SF best move ranked low),
       a Value blind spot (net thought position was equal/winning when SF saw a loss), or
       time trouble / shallow horizon?
"""
from __future__ import annotations

import argparse
import ctypes
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import chess
import chess.engine
import chess.pgn
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from diagnose_models import chess_move_to_lc0_idx, load_model_from_ckpt
from uci_engine import PACKED_BYTES, UCI_MAX_LEGAL, UciConfig, load_uci_lib

COMMENT_RE = re.compile(r"([+-]?(?:M\d+|\d+(?:\.\d+)?))/(\d+)\s+([0-9.]+)s")


def parse_comment(comment: str):
    """Return (cp_pov, depth, move_time_s) or (None, None, None)."""
    m = COMMENT_RE.search(comment or "")
    if not m:
        return None, None, None
    sc_s, d_s, t_s = m.group(1), m.group(2), m.group(3)
    if "M" in sc_s:
        cp = 3000.0 if not sc_s.startswith("-") else -3000.0
    else:
        cp = float(sc_s) * 100.0
    return cp, int(d_s), float(t_s)


def cp_to_q(cp: float) -> float:
    """Exact inverse of Model's cpp/uci_mcts.cpp cp = 111.714640912 * tan(1.5620688421 * q)."""
    q = math.atan(cp / 111.714640912) / 1.5620688421
    return max(-1.0, min(1.0, q))


def sf_cp_to_q(cp: float) -> float:
    """Stockfish cp -> expected score Q in [-1, 1] via standard logistic 2/(1 + exp(-cp/180)) - 1."""
    x = max(-5000.0, min(5000.0, cp)) / 180.0
    return 2.0 / (1.0 + math.exp(-x)) - 1.0


def phase_of(board: chess.Board) -> str:
    pc = len(board.piece_map())
    if pc >= 25:
        return "open"
    if pc >= 13:
        return "mid"
    return "end"


def move_bucket(fullmove_idx: int) -> str:
    if fullmove_idx <= 10:
        return "1-10"
    if fullmove_idx <= 20:
        return "11-20"
    if fullmove_idx <= 35:
        return "21-35"
    if fullmove_idx <= 55:
        return "36-55"
    return "56+"


def analyze_pgns(pgn_paths: list[str], model_tag: str = "Model_", ckpt_path: str | None = None,
                 sf_bin: str | None = None):
    games_tot = 0
    w_cnt = d_cnt = l_cnt = 0

    # Time usage & eval disagreement stats
    mod_time_by_mv = defaultdict(list)
    sf_time_by_mv = defaultdict(list)
    mod_depth_by_mv = defaultdict(list)
    sf_depth_by_mv = defaultdict(list)
    eval_gap_by_phase = defaultdict(list)   # (q_mod - q_sf) from Model POV
    abs_gap_by_phase = defaultdict(list)

    # Mistake / blunder tracking on Model moves (measured by SF's next reply eval minus SF's previous eval!)
    blunder_by_phase = defaultdict(int)
    mistake_by_phase = defaultdict(int)
    moves_by_phase = defaultdict(int)
    loss_first_blunder_phase = defaultdict(int)
    loss_first_blunder_lowtime = 0
    loss_total = 0
    blunder_records = []  # dicts for optional NN + SF best-move inspection

    # Dataset for phase-stratified NN diagnostics on SF moves + Model moves
    sf_positions = []  # (fen, moves_so_far, sf_move, stm_res, phase, q_sf_stm)

    for pgn_path in pgn_paths:
        with open(pgn_path, "r", encoding="utf-8", errors="ignore") as f:
            while True:
                game = chess.pgn.read_game(f)
                if game is None:
                    break
                wname = game.headers.get("White", "")
                bname = game.headers.get("Black", "")
                res_s = game.headers.get("Result", "*")
                if res_s not in ("1-0", "0-1", "1/2-1/2"):
                    continue
                if model_tag in wname:
                    mod_color = chess.WHITE
                elif model_tag in bname:
                    mod_color = chess.BLACK
                else:
                    continue

                games_tot += 1
                res_w = 1 if res_s == "1-0" else (-1 if res_s == "0-1" else 0)
                mod_res = res_w if mod_color == chess.WHITE else -res_w
                if mod_res > 0:
                    w_cnt += 1
                elif mod_res < 0:
                    l_cnt += 1
                else:
                    d_cnt += 1

                start_fen = game.headers.get("FEN", "startpos")
                board = game.board()
                uci_moves = []
                node = game
                last_sf_q_mod = None  # SF's eval from Model's POV at the previous SF move
                mod_ply_idx = 0
                sf_ply_idx = 0
                game_blunders = []
                prev_mod_move_info = None

                while node.variations:
                    nxt = node.variations[0]
                    mv = nxt.move
                    cp, dep, mt = parse_comment(nxt.comment)
                    ph = phase_of(board)
                    is_mod_turn = (board.turn == mod_color)

                    if is_mod_turn:
                        mod_ply_idx += 1
                        mb = move_bucket(mod_ply_idx)
                        if mt is not None:
                            mod_time_by_mv[mb].append(mt)
                        if dep is not None:
                            mod_depth_by_mv[mb].append(dep)
                        moves_by_phase[ph] += 1
                        q_mod_cur = cp_to_q(cp) if cp is not None else None
                        if q_mod_cur is not None and last_sf_q_mod is not None:
                            eval_gap_by_phase[ph].append(q_mod_cur - last_sf_q_mod)
                            abs_gap_by_phase[ph].append(abs(q_mod_cur - last_sf_q_mod))
                        prev_mod_move_info = {
                            "start_fen": start_fen,
                            "uci_moves": list(uci_moves),
                            "board_fen": board.fen(),
                            "played_mv": mv,
                            "phase": ph,
                            "mod_ply": mod_ply_idx,
                            "piece_cnt": len(board.piece_map()),
                            "mt": mt,
                            "dep": dep,
                            "q_mod": q_mod_cur,
                            "q_sf_before": last_sf_q_mod,
                            "mod_res": mod_res,
                            "game_idx": games_tot,
                        }
                    else:
                        sf_ply_idx += 1
                        sb = move_bucket(sf_ply_idx)
                        if mt is not None:
                            sf_time_by_mv[sb].append(mt)
                        if dep is not None:
                            sf_depth_by_mv[sb].append(dep)
                        q_sf_stm = sf_cp_to_q(cp) if cp is not None else None
                        q_sf_mod = (-q_sf_stm) if q_sf_stm is not None else None

                        if q_sf_stm is not None and len(sf_positions) < 6000:
                            stm_res = res_w if board.turn == chess.WHITE else -res_w
                            sf_positions.append((start_fen, list(uci_moves), mv, stm_res, ph, q_sf_stm))

                        # Measure delta caused by the immediately preceding Model move!
                        if prev_mod_move_info is not None and q_sf_mod is not None and prev_mod_move_info["q_sf_before"] is not None:
                            dq = prev_mod_move_info["q_sf_before"] - q_sf_mod  # positive = Model got worse!
                            # Exclude only already-lost positions (q_sf_before <= -0.85);
                            # keep thrown-away winning positions (q_sf_before >= +0.85).
                            if prev_mod_move_info["q_sf_before"] > -0.85:
                                if dq >= 0.25:
                                    blunder_by_phase[prev_mod_move_info["phase"]] += 1
                                    rec = dict(prev_mod_move_info)
                                    rec["q_sf_after"] = q_sf_mod
                                    rec["dq"] = dq
                                    game_blunders.append(rec)
                                    blunder_records.append(rec)
                                elif dq >= 0.12:
                                    mistake_by_phase[prev_mod_move_info["phase"]] += 1
                        if q_sf_mod is not None:
                            last_sf_q_mod = q_sf_mod

                    uci_moves.append(mv.uci())
                    board.push(mv)
                    node = nxt

                if mod_res < 0:
                    loss_total += 1
                    if game_blunders:
                        first_b = game_blunders[0]
                        loss_first_blunder_phase[first_b["phase"]] += 1
                        if first_b["mt"] is not None and first_b["mt"] < 0.12:
                            loss_first_blunder_lowtime += 1
                    else:
                        loss_first_blunder_phase["gradual/none"] += 1

    print("=" * 84)
    print(f"PGN AUTOPSY ({games_tot} games: {w_cnt}W - {l_cnt}L - {d_cnt}D = {100*(w_cnt+0.5*d_cnt)/max(1,games_tot):.1f}%)")
    print("=" * 84)

    print("\n1) TIME & DEPTH PROFILE BY MOVE BUCKET (Model vs Stockfish)")
    print(f"{'Moves':>8s} | {'Mod avg_ms':>10s} {'Mod p50':>8s} {'Mod d':>6s} | {'SF avg_ms':>10s} {'SF p50':>8s} {'SF d':>6s}")
    print("-" * 70)
    for b in ("1-10", "11-20", "21-35", "36-55", "56+"):
        mt = mod_time_by_mv[b]
        st = sf_time_by_mv[b]
        md = mod_depth_by_mv[b]
        sd = sf_depth_by_mv[b]
        if not mt:
            continue
        print(
            f"{b:>8s} | {1000*np.mean(mt):10.0f} {1000*np.median(mt):8.0f} {np.mean(md):6.1f} | "
            f"{1000*np.mean(st):10.0f} {1000*np.median(st):8.0f} {np.mean(sd):6.1f}"
        )

    print("\n2) BLUNDER & EVAL-BIAS BREAKDOWN BY GAME PHASE")
    print(f"{'Phase':>10s} | {'Moves':>6s} | {'Mist(>=.12)':>12s} | {'Blund(>=.25)':>13s} | {'Bias(Qm-Qsf)':>12s} | {'MAE|Qm-Qsf|':>11s} | {'1st Loss Blund':>14s}")
    print("-" * 94)
    for ph in ("open", "mid", "end"):
        nm = max(1, moves_by_phase[ph])
        eg = eval_gap_by_phase[ph]
        ag = abs_gap_by_phase[ph]
        print(
            f"{ph:>10s} | {moves_by_phase[ph]:6d} | "
            f"{mistake_by_phase[ph]:4d} ({100*mistake_by_phase[ph]/nm:4.1f}%) | "
            f"{blunder_by_phase[ph]:4d} ({100*blunder_by_phase[ph]/nm:5.2f}%) | "
            f"{(np.mean(eg) if eg else 0.0):+12.3f} | {(np.mean(ag) if ag else 0.0):11.3f} | "
            f"{loss_first_blunder_phase[ph]:14d}"
        )
    print(f"{'gradual':>10s} | {'':>6s} | {'':>12s} | {'':>13s} | {'':>12s} | {'':>11s} | {loss_first_blunder_phase['gradual/none']:14d}")
    print(f"\nLosses total: {loss_total} | First loss-blunder under low time (<120ms): {loss_first_blunder_lowtime}/{loss_total}")

    if blunder_records:
        blunder_records.sort(key=lambda r: r["dq"], reverse=True)
        print(f"\nTop 10 largest Model blunders (out of {len(blunder_records)} total with dQ>=0.25):")
        for r in blunder_records[:10]:
            q_mod_s = f"{r['q_mod']:+.2f}" if r["q_mod"] is not None else "  N/A"
            print(
                f"  G{r['game_idx']:02d} mv{r['mod_ply']:02d} ({r['phase']:4s}, {r['piece_cnt']:2d}pc) "
                f"played={r['played_mv'].uci():5s} t={1000*(r['mt'] or 0):4.0f}ms d={r['dep'] or 0:2d} | "
                f"Q_sf: {r['q_sf_before']:+.2f}->{r['q_sf_after']:+.2f} (dQ={r['dq']:.2f}) | "
                f"Q_mod={q_mod_s} | res={r['mod_res']:+d}"
            )

    if not ckpt_path:
        return

    print("\n3) PHASE-STRATIFIED RAW NEURAL NET DIAGNOSTICS (on Stockfish moves)")
    core, unpacker, in_c, is_nhwc = load_model_from_ckpt(ckpt_path, use_ema=True)
    lib = load_uci_lib()
    cfg = UciConfig(
        cpuct=1.745,
        cpuct_root=1.745,
        cpuct_base=38739.0,
        cpuct_factor=3.894,
        fpu_red=0.33,
        fpu_red_root=0.15,
        soft_beta=0.0,
        ro_q_weight=0.0,
        ro_lcb_k=0.7,
        spf=0.0,
        minibatch=1,
        max_coll=1,
        use_cache=0,
        compute_tac=1,
        use_dag=0,
        use_unc_weight=0,
        unc_mid=0.215,
        unc_slope=25.0,
        unc_base=0.54,
        unc_scale=0.65,
        unc_cap=1.22,
        depth_alpha=0.0,
        cert_beta=0.0,
    )
    eng = lib.uci_create(ctypes.byref(cfg))
    h_b = torch.zeros((1, PACKED_BYTES), dtype=torch.uint8)
    h_li = torch.zeros((1, UCI_MAX_LEGAL), dtype=torch.uint16)
    h_lc = torch.zeros((1,), dtype=torch.uint16)

    by_ph = {p: {"b": [], "li": [], "lc": [], "slot": [], "q_sf": [], "res": []} for p in ("open", "mid", "end")}
    for start_fen, uci_mvs, mv, stm_res, ph, q_sf_stm in sf_positions:
        b = chess.Board() if start_fen == "startpos" else chess.Board(start_fen)
        for u in uci_mvs:
            b.push_uci(u)
        lib.uci_newgame(eng)
        lib.uci_set_position(eng, start_fen.encode(), " ".join(uci_mvs).encode())
        B = lib.uci_gather_batch(eng, 0, 1, h_b.data_ptr(), h_li.data_ptr(), h_lc.data_ptr())
        if B != 1:
            continue
        nm = int(h_lc[0].item())
        li_row = h_li[0, :nm].numpy()
        tgt = chess_move_to_lc0_idx(b, mv)
        matches = np.where(li_row == tgt)[0]
        if len(matches) != 1 or nm < 2:
            continue
        d = by_ph[ph]
        d["b"].append(h_b[0].numpy().copy())
        d["li"].append(h_li[0].numpy().copy())
        d["lc"].append(nm)
        d["slot"].append(int(matches[0]))
        d["q_sf"].append(q_sf_stm)
        d["res"].append(stm_res)

    print(f"{'Phase':>8s} | {'N':>5s} | {'SF_T1':>6s} {'SF_T3':>6s} {'SF_T5':>6s} | {'NLL(1.0)':>8s} {'NLL*':>7s} {'T_p*':>5s} | {'Q_MSE_sf':>8s} {'Q_MSE_z':>8s} {'MAE_sf':>7s}")
    print("-" * 92)
    for ph in ("open", "mid", "end"):
        d = by_ph[ph]
        n = len(d["b"])
        if n == 0:
            continue
        b_t = torch.from_numpy(np.stack(d["b"])).cuda()
        li_t = torch.from_numpy(np.stack(d["li"])).cuda().long().clamp(0, 1857)
        lc_t = torch.tensor(d["lc"], device="cuda").long()
        sl_t = torch.tensor(d["slot"], device="cuda").long()
        qsf_t = torch.tensor(d["q_sf"], device="cuda", dtype=torch.float32)
        z_t = torch.tensor(d["res"], device="cuda", dtype=torch.float32)

        pol_list, wdl_list = [], []
        with torch.no_grad():
            for i in range(0, n, 256):
                x = unpacker(b_t[i:i+256], dtype=torch.bfloat16)
                if is_nhwc:
                    x = x.to(memory_format=torch.channels_last)
                out = core.forward_infer(x)
                pol_list.append(out[0].float())
                wdl_list.append(out[1].float())
        pol = torch.cat(pol_list, 0)
        wdl = torch.cat(wdl_list, 0)
        ar = torch.arange(UCI_MAX_LEGAL, device="cuda").unsqueeze(0)
        leg_l = pol.gather(1, li_t).masked_fill(ar >= lc_t.unsqueeze(1), -1e9)
        lp = F.log_softmax(leg_l, dim=-1)
        nll1 = -lp[torch.arange(n, device="cuda"), sl_t].mean().item()
        best_nll, best_tp = 1e9, 1.0
        for tp in np.linspace(1.0, 3.2, 23):
            lp_t = F.log_softmax(leg_l / float(tp), dim=-1)
            v = -lp_t[torch.arange(n, device="cuda"), sl_t].mean().item()
            if v < best_nll:
                best_nll, best_tp = v, float(tp)

        ranks = (leg_l > leg_l[torch.arange(n, device="cuda"), sl_t].unsqueeze(1)).sum(dim=1)
        t1 = 100.0 * (ranks < 1).float().mean().item()
        t3 = 100.0 * (ranks < 3).float().mean().item()
        t5 = 100.0 * (ranks < 5).float().mean().item()
        wp = F.softmax(wdl, dim=-1)
        q_pred = wp[:, 0] - wp[:, 2]
        q_mse_sf = ((q_pred - qsf_t) ** 2).mean().item()
        q_mse_z = ((q_pred - z_t) ** 2).mean().item()
        mae_sf = (q_pred - qsf_t).abs().mean().item()
        print(
            f"{ph:>8s} | {n:5d} | {t1:5.1f}% {t3:5.1f}% {t5:5.1f}% | {nll1:8.3f} {best_nll:7.3f} {best_tp:5.2f} | "
            f"{q_mse_sf:8.4f} {q_mse_z:8.4f} {mae_sf:7.3f}"
        )

    # Optional: check raw NN value & policy on our actual blunder positions!
    if blunder_records and sf_bin and Path(sf_bin).exists():
        print(f"\n4) BLUNDER ROOT-CAUSE AUTOPSY ({min(40, len(blunder_records))} worst blunders, SF best move via {Path(sf_bin).name})")
        sf_eng = chess.engine.SimpleEngine.popen_uci(sf_bin)
        sf_eng.configure({"Threads": 4, "Hash": 64})
        pol_miss_t3 = 0
        pol_miss_t5 = 0
        val_blind = 0
        low_time = 0
        checked = 0
        try:
            for r in blunder_records[:40]:
                b = chess.Board(r["board_fen"])
                info = sf_eng.analyse(b, chess.engine.Limit(depth=16))
                pv = info.get("pv", [])
                if not pv:
                    continue
                best_sf_mv = pv[0]
                lib.uci_newgame(eng)
                lib.uci_set_position(eng, r["start_fen"].encode(), " ".join(r["uci_moves"]).encode())
                B = lib.uci_gather_batch(eng, 0, 1, h_b.data_ptr(), h_li.data_ptr(), h_lc.data_ptr())
                if B != 1:
                    continue
                nm = int(h_lc[0].item())
                li_row = h_li[0, :nm].numpy()
                tgt = chess_move_to_lc0_idx(b, best_sf_mv)
                matches = np.where(li_row == tgt)[0]
                if len(matches) != 1:
                    continue
                slot = int(matches[0])
                with torch.no_grad():
                    x = unpacker(h_b.cuda(), dtype=torch.bfloat16)
                    if is_nhwc:
                        x = x.to(memory_format=torch.channels_last)
                    out = core.forward_infer(x)
                    pol, wdl = out[0], out[1]
                li_t = h_li.cuda().long().clamp(0, 1857)
                ar = torch.arange(UCI_MAX_LEGAL, device="cuda").unsqueeze(0)
                leg_l = pol.float().gather(1, li_t).masked_fill(ar >= nm, -1e9)
                probs = F.softmax(leg_l, dim=-1)[0]
                rank = int((leg_l[0] > leg_l[0, slot]).sum().item()) + 1
                p_sf = float(probs[slot].item())

                # Also evaluate raw NN value AFTER our blunder move!
                lib.uci_newgame(eng)
                lib.uci_set_position(eng, r["start_fen"].encode(), " ".join(r["uci_moves"] + [r["played_mv"].uci()]).encode())
                B2 = lib.uci_gather_batch(eng, 0, 1, h_b.data_ptr(), h_li.data_ptr(), h_lc.data_ptr())
                q_raw_after = 0.0
                if B2 == 1:
                    with torch.no_grad():
                        x2 = unpacker(h_b.cuda(), dtype=torch.bfloat16)
                        if is_nhwc:
                            x2 = x2.to(memory_format=torch.channels_last)
                        out2 = core.forward_infer(x2)
                        wdl2 = out2[1]
                        wp2 = F.softmax(wdl2.float(), dim=-1)[0]
                        q_raw_after = -(float(wp2[0].item()) - float(wp2[2].item()))  # back to Model POV

                checked += 1
                if rank > 3:
                    pol_miss_t3 += 1
                if rank > 5:
                    pol_miss_t5 += 1
                if (q_raw_after - r["q_sf_after"]) > 0.30:
                    val_blind += 1
                if r["mt"] is not None and r["mt"] < 0.12:
                    low_time += 1
                if checked <= 12:
                    print(
                        f"  #{checked:02d} ({r['phase']:4s},{r['piece_cnt']:2d}pc) played={r['played_mv'].uci():5s} "
                        f"sf_best={best_sf_mv.uci():5s} | NN_rank(sf)={rank:2d} (p={100*p_sf:4.1f}%) | "
                        f"Q_raw_after={q_raw_after:+.2f} vs Q_sf_after={r['q_sf_after']:+.2f} | t={1000*(r['mt'] or 0):4.0f}ms"
                    )
        finally:
            sf_eng.quit()
        if checked > 0:
            print(
                f"\nBlunder root-cause summary (N={checked}): "
                f"Policy missed Top-3: {pol_miss_t3}/{checked} ({100*pol_miss_t3/checked:.0f}%) | "
                f"Policy missed Top-5: {pol_miss_t5}/{checked} ({100*pol_miss_t5/checked:.0f}%) | "
                f"Raw Value blind after blunder (Q_raw - Q_sf > 0.30): {val_blind}/{checked} ({100*val_blind/checked:.0f}%) | "
                f"Low time (<120ms): {low_time}/{checked} ({100*low_time/checked:.0f}%)"
            )

    lib.uci_destroy(eng)


def main():
    ap = argparse.ArgumentParser(
        description="Offline PGN blunder autopsy, time-management audit, and phase-stratified NN diagnostics"
    )
    ap.add_argument("--pgns", nargs="+", required=True, help="One or more fastchess PGN files to analyze")
    ap.add_argument("--model-tag", default="Model_", help="Substring identifying Model engine name in PGN headers")
    ap.add_argument("--ckpt", default=None, help="Optional .pt checkpoint for raw NN phase/blunder diagnostics")
    ap.add_argument(
        "--sf-bin",
        default=str(Path(__file__).resolve().parent.parent / "third_party/historic_sf/stockfish_sf_12"),
        help="Path to Stockfish binary for blunder root-cause best-move analysis",
    )
    args = ap.parse_args()
    analyze_pgns(args.pgns, model_tag=args.model_tag, ckpt_path=args.ckpt, sf_bin=args.sf_bin)


if __name__ == "__main__":
    main()

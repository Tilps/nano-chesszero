"""Offline Policy & Value Calibration Diagnostics for MCTS Models (34p & 53p).

Evaluates multiple checkpoints on the EXACT SAME held-out positions extracted from
fastchess evaluation PGNs (strictly disjoint from training), using C++ libucimcts.so
for bit-exact PackedBoard + legal-move encoding.

Reports:
  1. Policy sharpness / overconfidence (H, top1/3/5 mass, logit std & margin)
  2. Policy accuracy & tail-suppression vs independent Stockfish 19 (2900-3000) moves
  3. Optimal post-hoc Policy Softmax Temperature T_pol* (minimizing NLL on SF19 moves)
  4. Value (WDL) sharpness, overconfidence (|Q|>0.80/0.95), Brier, ECE, and optimal T_val*
  5. 1-ply Bellman value jitter |Q(s) + Q(s')| along played moves
"""
from __future__ import annotations

import argparse
import ctypes
import math
from pathlib import Path

import chess
import chess.pgn
import numpy as np
import torch
import torch.nn.functional as F

from lc0_policy_table import LC0_MOVE_STRS
from model import BitboardUnpacker, build_model
from uci_engine import PACKED_BYTES, UCI_MAX_LEGAL, UciConfig, load_uci_lib

MOVE_TO_LC0 = {m: i for i, m in enumerate(LC0_MOVE_STRS)}


def chess_move_to_lc0_idx(board: chess.Board, mv: chess.Move) -> int:
    fr = mv.from_square
    to = mv.to_square
    if board.turn == chess.BLACK:
        fr ^= 56
        to ^= 56
    # Lc0 encodes castling as king-to-rook (e1h1 / e1a1)
    if board.is_castling(mv):
        if chess.square_file(to) == 6:
            to = chess.square(7, chess.square_rank(to))
        elif chess.square_file(to) == 2:
            to = chess.square(0, chess.square_rank(to))
    s = chess.square_name(fr) + chess.square_name(to)
    if mv.promotion in (chess.QUEEN, chess.ROOK, chess.BISHOP):
        s += chess.piece_symbol(mv.promotion)
    # Knight promotion shares the base slot (no suffix)
    return MOVE_TO_LC0[s]


def load_model_from_ckpt(ckpt_path: str, use_ema: bool = True):
    ckpt = torch.load(ckpt_path, map_location="cuda", weights_only=False)
    args = ckpt.get("args", {})
    arch = args.get("arch", "hybrid_6c2a_128")
    in_c = int(args.get("in_c", 34))
    is_nhwc = arch.startswith("hybrid")
    state = ckpt["ema"] if (use_ema and "ema" in ckpt) else ckpt["model"]

    if any("smol_uv" in k for k in state.keys()):
        state = {k: v for k, v in state.items() if "smol_" not in k}
        arch_clean = arch.replace("_smol", "")
        from model import HybridConvAttnNet
        if arch_clean == "hybrid_6c3a_160":
            core = HybridConvAttnNet(in_c=in_c, c=160, n_conv=6, n_attn=3, heads=5, ffn=320, pol_d=64, smol_r=0, val_fc_d=192).cuda()
        elif arch_clean == "hybrid_6c3a_128":
            core = HybridConvAttnNet(in_c=in_c, c=128, n_conv=6, n_attn=3, heads=4, ffn=256, pol_d=64, smol_r=0, val_fc_d=192).cuda()
        else:
            core = build_model(arch_clean, in_c=in_c).cuda()
        core.load_state_dict(state, strict=True)
    else:
        use_tac = bool(args.get("tac_aux", False)) or any("tac_head" in k for k in state.keys())
        use_opp = bool(args.get("opp_aux", False)) or any("opp_q" in k for k in state.keys())
        use_err = bool(args.get("err_head", False)) or any("err_head" in k for k in state.keys())
        use_st = bool(args.get("st_val_aux", False)) or any("st_val_head" in k for k in state.keys())
        core = build_model(arch, in_c=in_c, use_tac_aux=use_tac, use_opp_aux=use_opp, use_err_head=use_err, use_st_val=use_st).cuda()
        core.load_state_dict(state)

    core = core.to(torch.bfloat16).eval()
    if is_nhwc:
        core = core.to(memory_format=torch.channels_last)
    unpacker = BitboardUnpacker(in_c=in_c).cuda()
    return core, unpacker, in_c, is_nhwc


def extract_dataset(pgn_paths: list[str], min_ply: int = 8, max_positions: int = 4000):
    """Extract bit-exact PackedBoards, legal lists, played move idx, SF19 flag, and STM outcome."""
    lib = load_uci_lib()
    cfg = UciConfig(1.745, 1.745, 38739.0, 3.894, 0.33, 0.15, 0.0, 0.0, 0.7, 0.0, 1, 1, 0, 1, 0)
    eng = lib.uci_create(ctypes.byref(cfg))

    h_b = torch.empty((1, PACKED_BYTES), dtype=torch.uint8)
    h_li = torch.empty((1, UCI_MAX_LEGAL), dtype=torch.uint16)
    h_lc = torch.empty((1,), dtype=torch.uint16)

    boards_list = []
    leg_idx_list = []
    leg_cnt_list = []
    target_slot_list = []
    outcome_list = []   # 0=W, 1=D, 2=L from STM POV
    is_sf_list = []
    next_pair_list = [] # (idx_t, idx_t+1) for consecutive plies in same game

    try:
        for pgn_path in pgn_paths:
            with open(pgn_path, "r", encoding="utf-8", errors="ignore") as f:
                while len(boards_list) < max_positions:
                    game = chess.pgn.read_game(f)
                    if game is None:
                        break
                    res_str = game.headers.get("Result", "*")
                    if res_str == "1-0":
                        res_w = 1
                    elif res_str == "0-1":
                        res_w = -1
                    elif res_str == "1/2-1/2":
                        res_w = 0
                    else:
                        continue

                    white_name = game.headers.get("White", "")
                    black_name = game.headers.get("Black", "")
                    start_fen = game.headers.get("FEN", "startpos")
                    board = game.board()
                    uci_moves = []
                    prev_sample_idx = -1

                    for ply, mv in enumerate(game.mainline_moves()):
                        if ply >= min_ply and len(boards_list) < max_positions:
                            lib.uci_newgame(eng)
                            mv_str = " ".join(uci_moves)
                            lib.uci_set_position(eng, start_fen.encode(), mv_str.encode())
                            B = lib.uci_gather_batch(eng, 0, 1, h_b.data_ptr(), h_li.data_ptr(), h_lc.data_ptr())
                            if B == 1:
                                nm = int(h_lc[0].item())
                                li_row = h_li[0, :nm].numpy()
                                tgt_lc0 = chess_move_to_lc0_idx(board, mv)
                                matches = np.where(li_row == tgt_lc0)[0]
                                if len(matches) == 1 and nm >= 2:
                                    slot = int(matches[0])
                                    stm_res = res_w if board.turn == chess.WHITE else -res_w
                                    out_cls = 0 if stm_res > 0 else (2 if stm_res < 0 else 1)
                                    mover = white_name if board.turn == chess.WHITE else black_name
                                    is_sf = ("SF19" in mover) or ("Stockfish" in mover)

                                    cur_idx = len(boards_list)
                                    boards_list.append(h_b[0].numpy().copy())
                                    leg_idx_list.append(h_li[0].numpy().copy())
                                    leg_cnt_list.append(nm)
                                    target_slot_list.append(slot)
                                    outcome_list.append(out_cls)
                                    is_sf_list.append(is_sf)
                                    if prev_sample_idx == cur_idx - 1 and prev_sample_idx >= 0:
                                        next_pair_list.append((prev_sample_idx, cur_idx))
                                    prev_sample_idx = cur_idx
                                else:
                                    prev_sample_idx = -1
                            else:
                                prev_sample_idx = -1
                        uci_moves.append(mv.uci())
                        board.push(mv)
    finally:
        lib.uci_destroy(eng)

    return {
        "boards": torch.from_numpy(np.stack(boards_list)),
        "leg_idx": torch.from_numpy(np.stack(leg_idx_list)),
        "leg_cnt": torch.tensor(leg_cnt_list, dtype=torch.int64),
        "tgt_slot": torch.tensor(target_slot_list, dtype=torch.int64),
        "outcome": torch.tensor(outcome_list, dtype=torch.int64),
        "is_sf": torch.tensor(is_sf_list, dtype=torch.bool),
        "pairs": np.array(next_pair_list, dtype=np.int64),
    }


def optimize_temperature_policy(leg_logits: torch.Tensor, tgt_slot: torch.Tensor):
    """Find scalar T > 0 minimizing NLL of softmax(leg_logits / T) on tgt_slot."""
    best_t, best_nll = 1.0, 1e9
    for t in np.linspace(0.50, 2.50, 81):
        lp = F.log_softmax(leg_logits / float(t), dim=-1)
        nll = float(-lp.gather(1, tgt_slot.unsqueeze(1)).mean().item())
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)
    # Refine around best_t
    for t in np.linspace(max(0.25, best_t - 0.05), best_t + 0.05, 41):
        lp = F.log_softmax(leg_logits / float(t), dim=-1)
        nll = float(-lp.gather(1, tgt_slot.unsqueeze(1)).mean().item())
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)
    return best_t, best_nll


def optimize_temperature_wdl(wdl_logits: torch.Tensor, outcome: torch.Tensor):
    best_t, best_nll = 1.0, 1e9
    for t in np.linspace(0.40, 3.00, 105):
        nll = float(F.cross_entropy(wdl_logits / float(t), outcome).item())
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)
    return best_t, best_nll


def compute_ece(q_pred: np.ndarray, q_true: np.ndarray, n_bins: int = 10) -> float:
    """ECE on win-expectation p = (q + 1) / 2 in [0, 1]."""
    p_pred = 0.5 * (q_pred + 1.0)
    p_true = 0.5 * (q_true + 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(p_pred)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p_pred >= lo) & (p_pred <= hi if i == n_bins - 1 else p_pred < hi)
        if m.any():
            ece += (m.sum() / n) * abs(p_pred[m].mean() - p_true[m].mean())
    return float(ece)


@torch.no_grad()
def evaluate_ckpt(name: str, ckpt_path: str, ds: dict, batch_size: int = 256):
    core, unpacker, in_c, is_nhwc = load_model_from_ckpt(ckpt_path, use_ema=True)
    N = len(ds["boards"])
    arange_leg = torch.arange(UCI_MAX_LEGAL, device="cuda", dtype=torch.int64).unsqueeze(0)

    all_leg_logits = []
    all_wdl_logits = []

    for i in range(0, N, batch_size):
        b = ds["boards"][i:i + batch_size].cuda()
        li = ds["leg_idx"][i:i + batch_size].cuda().to(torch.int64)
        lc = ds["leg_cnt"][i:i + batch_size].cuda().unsqueeze(1)
        x = unpacker(b, dtype=torch.bfloat16)
        if is_nhwc:
            x = x.to(memory_format=torch.channels_last)
        pol, wdl_l, _ = core.forward_infer(x)
        leg_l = pol.float().gather(1, li)
        leg_l = leg_l.masked_fill(arange_leg >= lc, -1e9)
        all_leg_logits.append(leg_l.cpu())
        all_wdl_logits.append(wdl_l.float().cpu())

    leg_logits = torch.cat(all_leg_logits, dim=0)  # [N, 218]
    wdl_logits = torch.cat(all_wdl_logits, dim=0)  # [N, 3]
    tgt = ds["tgt_slot"]
    out = ds["outcome"]
    sf_m = ds["is_sf"]
    lc_cpu = ds["leg_cnt"]

    # Policy stats at T=1.0 and T=1.15
    probs_10 = F.softmax(leg_logits, dim=-1)
    probs_115 = F.softmax(leg_logits / 1.15, dim=-1)
    logp_10 = F.log_softmax(leg_logits, dim=-1)
    logp_115 = F.log_softmax(leg_logits / 1.15, dim=-1)

    ent_10 = -(probs_10 * logp_10.clamp_min(-100.0)).sum(dim=-1)
    ent_115 = -(probs_115 * logp_115.clamp_min(-100.0)).sum(dim=-1)
    top2_l, _ = leg_logits.topk(2, dim=-1)
    logit_margin = (top2_l[:, 0] - top2_l[:, 1]).mean().item()

    # Legal logit std per position
    valid_mask = torch.arange(UCI_MAX_LEGAL).unsqueeze(0) < lc_cpu.unsqueeze(1)
    l_zero = torch.where(valid_mask, leg_logits, torch.zeros_like(leg_logits))
    l_mean = l_zero.sum(dim=-1, keepdim=True) / lc_cpu.unsqueeze(1).float()
    l_var = (torch.where(valid_mask, (leg_logits - l_mean) ** 2, torch.zeros_like(leg_logits))).sum(dim=-1) / lc_cpu.float()
    logit_std = l_var.sqrt().mean().item()

    top5_p, top5_idx = probs_115.topk(5, dim=-1)
    p_top1 = top5_p[:, 0].mean().item()
    p_top3 = top5_p[:, :3].sum(dim=-1).mean().item()
    p_top5 = top5_p[:, :5].sum(dim=-1).mean().item()
    overconf80 = (top5_p[:, 0] > 0.80).float().mean().item() * 100.0

    # Policy vs independent SF19 moves
    sf_logits = leg_logits[sf_m]
    sf_tgt = tgt[sf_m]
    sf_probs_115 = probs_115[sf_m]
    sf_top5_idx = top5_idx[sf_m]
    sf_top1_acc = (sf_top5_idx[:, 0] == sf_tgt).float().mean().item() * 100.0
    sf_top3_acc = (sf_top5_idx[:, :3] == sf_tgt.unsqueeze(1)).any(dim=-1).float().mean().item() * 100.0
    sf_top5_acc = (sf_top5_idx[:, :5] == sf_tgt.unsqueeze(1)).any(dim=-1).float().mean().item() * 100.0

    sf_nll_10 = float(-F.log_softmax(sf_logits, dim=-1).gather(1, sf_tgt.unsqueeze(1)).mean().item())
    sf_nll_115 = float(-F.log_softmax(sf_logits / 1.15, dim=-1).gather(1, sf_tgt.unsqueeze(1)).mean().item())
    t_pol_star, sf_nll_opt = optimize_temperature_policy(sf_logits, sf_tgt)
    p_sf_move = sf_probs_115.gather(1, sf_tgt.unsqueeze(1)).squeeze(1)
    sf_miss_01 = (p_sf_move < 0.01).float().mean().item() * 100.0
    sf_miss_005 = (p_sf_move < 0.005).float().mean().item() * 100.0
    sf_mean_rank = ((sf_logits > sf_logits.gather(1, sf_tgt.unsqueeze(1))).sum(dim=-1).float().mean().item()) + 1.0

    # Also policy vs ALL played moves (SF19 + deep 8+0.08 MCTS)
    all_t_pol_star, all_nll_opt = optimize_temperature_policy(leg_logits, tgt)
    all_top1_acc = (top5_idx[:, 0] == tgt).float().mean().item() * 100.0
    all_nll_115 = float(-logp_115.gather(1, tgt.unsqueeze(1)).mean().item())

    # Value (WDL) stats
    wdl_p = F.softmax(wdl_logits, dim=-1)
    q_pred = (wdl_p[:, 0] - wdl_p[:, 2]).numpy()
    d_pred = wdl_p[:, 1].numpy()
    q_true = np.where(out.numpy() == 0, 1.0, np.where(out.numpy() == 2, -1.0, 0.0))
    emp_draw = float((out.numpy() == 1).mean())

    wdl_nll_10 = float(F.cross_entropy(wdl_logits, out).item())
    t_val_star, wdl_nll_opt = optimize_temperature_wdl(wdl_logits, out)
    q_mse = float(np.mean((q_pred - q_true) ** 2))
    ece = compute_ece(q_pred, q_true, n_bins=10)
    abs_q = float(np.mean(np.abs(q_pred)))
    q_over80 = float(np.mean(np.abs(q_pred) > 0.80) * 100.0)
    q_over95 = float(np.mean(np.abs(q_pred) > 0.95) * 100.0)

    # 1-ply Bellman value jitter |Q(s_t) + Q(s_{t+1})|
    pairs = ds["pairs"]
    jitter = float(np.mean(np.abs(q_pred[pairs[:, 0]] + q_pred[pairs[:, 1]]))) if len(pairs) > 0 else 0.0
    # Signed bias Q(s_t) + Q(s_{t+1}) (should be ~0 if STM symmetric)
    stm_bias = float(np.mean(q_pred[pairs[:, 0]] + q_pred[pairs[:, 1]])) if len(pairs) > 0 else 0.0

    return {
        "name": name, "in_c": in_c,
        "H_10": float(ent_10.mean()), "H_115": float(ent_115.mean()),
        "eff_bf": float(math.exp(ent_115.mean().item())),
        "logit_std": logit_std, "logit_margin": logit_margin,
        "p_top1": p_top1, "p_top3": p_top3, "p_top5": p_top5, "p_gt80": overconf80,
        "sf_top1": sf_top1_acc, "sf_top3": sf_top3_acc, "sf_top5": sf_top5_acc, "sf_rank": sf_mean_rank,
        "sf_nll_10": sf_nll_10, "sf_nll_115": sf_nll_115, "t_pol_star": t_pol_star, "sf_nll_opt": sf_nll_opt,
        "sf_miss01": sf_miss_01, "sf_miss005": sf_miss_005,
        "all_top1": all_top1_acc, "all_nll_115": all_nll_115, "all_t_star": all_t_pol_star, "all_nll_opt": all_nll_opt,
        "abs_q": abs_q, "q_gt80": q_over80, "q_gt95": q_over95, "d_pred": float(d_pred.mean()), "emp_draw": emp_draw,
        "wdl_nll": wdl_nll_10, "t_val_star": t_val_star, "wdl_nll_opt": wdl_nll_opt,
        "q_mse": q_mse, "ece": ece, "jitter": jitter, "stm_bias": stm_bias,
    }


def main():
    ap = argparse.ArgumentParser(description="Offline Policy & Value Calibration Diagnostics")
    ap.add_argument("--models", nargs="+", required=True, help="One or more .pt checkpoints to evaluate")
    ap.add_argument("--pgns", nargs="+", required=True, help="Held-out match PGN(s) to extract positions from")
    ap.add_argument("--max-pos", type=int, default=2500)
    args = ap.parse_args()

    pgns = [p for p in args.pgns if Path(p).exists()]
    if not pgns:
        raise SystemExit("No existing PGN files provided via --pgns.")
    print(f"[DATA] Extracting fixed held-out positions from {len(pgns)} PGN(s)...", flush=True)
    ds = extract_dataset(pgns, min_ply=8, max_positions=args.max_pos)
    n_tot = len(ds["boards"])
    n_sf = int(ds["is_sf"].sum().item())
    print(f"[DATA] Extracted {n_tot} positions ({n_sf} independent SF moves, {len(ds['pairs'])} consecutive ply pairs)\n", flush=True)

    rows = [evaluate_ckpt(Path(p).parent.name + "/" + Path(p).stem, p, ds) for p in args.models if Path(p).exists()]

    print("=== 1. POLICY SHARPNESS & OVERCONFIDENCE ===")
    print(f"{'Model':22s} | {'H(1.0)':>6s} {'H(1.15)':>7s} {'e^H':>5s} | {'LogStd':>6s} {'Margin':>6s} | {'P1':>5s} {'P3':>5s} {'P5':>5s} {'P1>80%':>6s}")
    for r in rows:
        print(f"{r['name'][:22]:22s} | {r['H_10']:6.3f} {r['H_115']:7.3f} {r['eff_bf']:5.2f} | {r['logit_std']:6.3f} {r['logit_margin']:6.3f} | {r['p_top1']:5.3f} {r['p_top3']:5.3f} {r['p_top5']:5.3f} {r['p_gt80']:5.1f}%")

    print("\n=== 2. POLICY ACCURACY & OPTIMAL TEMPERATURE T_pol* ===")
    print(f"{'Model':22s} | {'Top1':>5s} {'Top3':>5s} {'Top5':>5s} {'Rank':>5s} | {'NLL1.0':>6s} {'NLL1.15':>7s} {'T_pol*':>6s} {'NLL*':>6s} | {'P<1%':>5s} {'P<.5%':>5s} | {'AllT*':>5s}")
    for r in rows:
        print(f"{r['name'][:22]:22s} | {r['sf_top1']:4.1f}% {r['sf_top3']:4.1f}% {r['sf_top5']:4.1f}% {r['sf_rank']:5.2f} | {r['sf_nll_10']:6.3f} {r['sf_nll_115']:7.3f} {r['t_pol_star']:6.2f} {r['sf_nll_opt']:6.3f} | {r['sf_miss01']:4.1f}% {r['sf_miss005']:4.1f}% | {r['all_t_star']:5.2f}")

    print("\n=== 3. VALUE (WDL) CALIBRATION & 1-PLY BELLMAN JITTER ===")
    print(f"{'Model':22s} | {'E|Q|':>5s} {'|Q|>.8':>6s} {'|Q|>.95':>7s} {'E[D]':>5s} (emp={rows[0]['emp_draw']:.3f}) | {'WDL_NLL':>7s} {'T_val*':>6s} {'NLL*':>6s} | {'Q_MSE':>6s} {'ECE':>5s} | {'Jitter':>6s} {'Bias':>6s}")
    for r in rows:
        print(f"{r['name'][:22]:22s} | {r['abs_q']:5.3f} {r['q_gt80']:5.1f}% {r['q_gt95']:6.1f}% {r['d_pred']:5.3f}             | {r['wdl_nll']:7.3f} {r['t_val_star']:6.2f} {r['wdl_nll_opt']:6.3f} | {r['q_mse']:6.4f} {r['ece']:5.3f} | {r['jitter']:6.4f} {r['stm_bias']:+6.4f}")


if __name__ == "__main__":
    main()

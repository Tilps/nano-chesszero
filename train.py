"""Fast 1-hour from-scratch tabula rasa Lc0 RL trainer v2 ("NanoGPT for Lc0 RL").
Key speed & quality breakthroughs in v2:
  - GPU-resident Ring ReplayBuffer (~1.17 GB VRAM -> <0.15 ms sampling, ~4x faster training!)
  - Zero per-step CPU-GPU syncs (GPU loss accumulators + _foreach_lerp_ EMA)
  - 2-Bank Ping-Pong Async Self-Play (overlaps CPU select+backprop with GPU CUDA Graph!)
  - TD(lambda) smooth multi-step value targets + self-play exact mate solver
  - Optional rules-only 16-plane auxiliary tactical head (--tac-aux, 0 ms eval cost)
  - Optional KataGo policy surprise weighting (--surprise-weight)
"""
from __future__ import annotations

import argparse
import copy
import ctypes
import gzip
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fp8_utils import convert_to_fp8_infer, sync_weights_fp8
from int8_utils import W8A8Int8Linear, convert_to_int8_infer
from model import BitboardUnpacker, build_model, export_to_lc0_pbgz
from muon import MuonAdamW
from net2wider import widen_hybrid_model

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True

MAX_LEGAL = 218
MAX_POLICY_SPARSE = 64
MAX_CHILD_Q = 16
PACKED_BYTES = 336


# ---- Exact ctypes structs matching cpp/mcts_selfplay.cpp ----
class SelfPlayConfig(ctypes.Structure):
    _fields_ = [
        ("mode", ctypes.c_int),
        ("n_fast", ctypes.c_int),
        ("n_full", ctypes.c_int),
        ("p_full", ctypes.c_float),
        ("cpuct", ctypes.c_float),
        ("cpuct_root", ctypes.c_float),
        ("fpu_red", ctypes.c_float),
        ("fpu_red_root", ctypes.c_float),
        ("dir_alpha", ctypes.c_float),
        ("dir_eps", ctypes.c_float),
        ("forced_k", ctypes.c_float),
        ("p6_blunder_tau", ctypes.c_float),
        ("gumbel_m", ctypes.c_int),
        ("gumbel_c_visit", ctypes.c_float),
        ("gumbel_c_scale", ctypes.c_float),
        ("soft_beta", ctypes.c_float),
        ("deblunder_tau", ctypes.c_float),
        ("q_blend", ctypes.c_float),
        ("td_lambda", ctypes.c_float),
        ("temp_open", ctypes.c_float),
        ("temp_plies", ctypes.c_int),
        ("temp_late", ctypes.c_float),
        ("resign_thresh", ctypes.c_float),
        ("resign_plies", ctypes.c_int),
        ("resign_disable_p", ctypes.c_float),
        ("max_plies", ctypes.c_int),
        ("detect_mate_in_1", ctypes.c_int),
        ("tree_reuse", ctypes.c_int),
        ("compute_leaf_tac", ctypes.c_int),
        ("num_threads", ctypes.c_int),
        ("seed", ctypes.c_uint64),
        ("deblunder_visit_gate", ctypes.c_int),
        ("soft_min_n", ctypes.c_int),
        ("q_blend_swing_thresh", ctypes.c_float),
        ("q_blend_swing_val", ctypes.c_float),
        ("gumbel_backweight", ctypes.c_int),
        ("gumbel_tau", ctypes.c_float),
        ("gumbel_fresh_max_n", ctypes.c_int),
    ]


class SelfPlayStats(ctypes.Structure):
    _fields_ = [
        ("total_evals", ctypes.c_uint64),
        ("total_moves", ctypes.c_uint64),
        ("total_games", ctypes.c_uint64),
        ("games_win", ctypes.c_uint64),
        ("games_draw", ctypes.c_uint64),
        ("games_resign", ctypes.c_uint64),
        ("games_maxply", ctypes.c_uint64),
        ("games_mate", ctypes.c_uint64),
        ("total_plies", ctypes.c_uint64),
        ("full_moves", ctypes.c_uint64),
        ("samples_pushed", ctypes.c_uint64),
        ("samples_dropped", ctypes.c_uint64),
        ("games_draw_rep", ctypes.c_uint64),
        ("games_draw_50", ctypes.c_uint64),
        ("games_draw_insuf", ctypes.c_uint64),
        ("games_draw_stale", ctypes.c_uint64),
        ("games_fork", ctypes.c_uint64),
        ("games_alt_fork", ctypes.c_uint64),
        ("resign_cal_trig", ctypes.c_uint64),
        ("resign_cal_false", ctypes.c_uint64),
        ("cache_hits", ctypes.c_uint64),
        ("kl_count", ctypes.c_uint64),
        ("kl_pi_p_sum", ctypes.c_double),
        ("q_shift_sum", ctypes.c_double),
        ("pol_ent_sum", ctypes.c_double),
    ]


SAMPLE_DTYPE = np.dtype(
    [
        ("board", np.uint8, (PACKED_BYTES,)),
        ("pol_idx", np.uint16, (MAX_POLICY_SPARSE,)),
        ("pol_prob", np.float32, (MAX_POLICY_SPARSE,)),
        ("pol_count", np.uint16),
        ("has_policy", np.uint8),
        ("piece_bucket", np.uint8),
        ("wdl_target", np.float32, (3,)),
        ("soft_wdl", np.float32, (3,)),
        ("z_wdl", np.float32, (3,)),
        ("mlh", np.float32),
        ("future_board", np.uint8, (64,)),
        ("child_q_idx", np.uint16, (MAX_CHILD_Q,)),
        ("child_q_val", np.float32, (MAX_CHILD_Q,)),
        ("child_q_wt", np.float32, (MAX_CHILD_Q,)),
        ("child_q_count", np.uint8),
        ("has_opp_move", np.uint8),
        ("opp_move_flat", np.uint16),
        ("tac2", np.uint64, (6,)),
        ("future_board_2", np.uint8, (64,)),
        ("has_fut2", np.uint8),
        ("has_pv2_move", np.uint8),
        ("pv2_move_flat", np.uint16),
        ("has_opp3_move", np.uint8),
        ("pad_opp3", np.uint8),
        ("opp3_move_flat", np.uint16),
        ("st4_wdl_q", np.uint8, (3,)),
        ("st20_wdl_q", np.uint8, (3,)),
        ("val_weight_q", np.uint8),
        ("pad0", np.uint8),
    ],
    align=True,
)
SAMPLE_BYTES = SAMPLE_DTYPE.itemsize
_SF = {k: (v[1], v[0].itemsize) for k, v in SAMPLE_DTYPE.fields.items()}


def load_lib() -> ctypes.CDLL:
    lib_path = Path(__file__).parent / "cpp" / "libselfplay.so"
    lib = ctypes.CDLL(str(lib_path))
    lib.sp_sizeof_packed_board.restype = ctypes.c_int
    lib.sp_sizeof_train_sample.restype = ctypes.c_int
    lib.sp_sizeof_config.restype = ctypes.c_int
    lib.sp_max_legal.restype = ctypes.c_int
    assert lib.sp_sizeof_packed_board() == PACKED_BYTES
    assert lib.sp_max_legal() == MAX_LEGAL
    assert lib.sp_sizeof_config() == ctypes.sizeof(SelfPlayConfig), (
        f"SelfPlayConfig size mismatch: C++={lib.sp_sizeof_config()} vs ctypes={ctypes.sizeof(SelfPlayConfig)}"
    )
    assert lib.sp_sizeof_train_sample() == SAMPLE_DTYPE.itemsize, (
        f"TrainSample size mismatch: C++={lib.sp_sizeof_train_sample()} vs numpy={SAMPLE_DTYPE.itemsize}"
    )

    lib.sp_create.argtypes = [ctypes.c_int, ctypes.POINTER(SelfPlayConfig)]
    lib.sp_create.restype = ctypes.c_void_p
    lib.sp_destroy.argtypes = [ctypes.c_void_p]
    lib.sp_load_fens.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_int)]
    lib.sp_set_curriculum.argtypes = [
        ctypes.c_void_p,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_int, ctypes.c_float, ctypes.c_float,
        ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_float,
    ]
    lib.sp_reset_all_games.argtypes = [ctypes.c_void_p]
    lib.sp_step_select.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p
    ]
    lib.sp_step_select.restype = ctypes.c_int
    lib.sp_step_backprop.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p
    ]
    lib.sp_pop_samples.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    lib.sp_pop_samples.restype = ctypes.c_int
    lib.sp_get_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(SelfPlayStats)]
    lib.sp_clear_cache.argtypes = [ctypes.c_void_p]
    lib.sp_set_reeval.argtypes = [
        ctypes.c_void_p, ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_float, ctypes.c_float
    ]
    lib.sp_set_max_batch.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.sp_set_val_weighting.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_int]
    lib.sp_set_draw_adj.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_int]
    lib.sp_get_draw_adj_stats.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    return lib


class GpuReplayBuffer:
    """Zero-stall GPU-resident KataGo dynamic-window ring buffer (~1.17 GB VRAM for 1.5M samples)."""
    def __init__(
        self,
        capacity: int = 1_500_000,
        min_window: int = 32_768,
        window_scale: float = 12.0,
        use_st_val: bool = False,
        use_fut2_aux: bool = False,
        use_tac2_aux: bool = False,
        use_pv2_aux: bool = False,
        use_opp3_aux: bool = False,
        use_st4_val: bool = False,
        use_st20_val: bool = False,
        use_val_weight: bool = False,
        recency_pow: float = 1.0,
    ):
        self.cap = capacity
        self.min_window = min_window
        self.window_scale = window_scale
        self.use_st_val = use_st_val
        self.use_fut2_aux = use_fut2_aux
        self.use_tac2_aux = use_tac2_aux
        self.use_pv2_aux = use_pv2_aux
        self.use_opp3_aux = use_opp3_aux
        self.use_st4_val = use_st4_val
        self.use_st20_val = use_st20_val
        self.use_val_weight = use_val_weight
        self.recency_pow = float(recency_pow)
        self.board = torch.empty((capacity, PACKED_BYTES), dtype=torch.uint8, device="cuda")
        self.pol_idx = torch.empty((capacity, MAX_POLICY_SPARSE), dtype=torch.uint16, device="cuda")
        self.pol_prob = torch.empty((capacity, MAX_POLICY_SPARSE), dtype=torch.float16, device="cuda")
        self.has_policy = torch.empty((capacity,), dtype=torch.uint8, device="cuda")
        self.wdl_target = torch.empty((capacity, 3), dtype=torch.float16, device="cuda")
        self.soft_wdl = torch.empty((capacity, 3), dtype=torch.float16, device="cuda")
        self.st_wdl = torch.empty((capacity, 3), dtype=torch.float16, device="cuda") if use_st_val else None
        self.mlh = torch.empty((capacity,), dtype=torch.float16, device="cuda")
        self.future_board = torch.empty((capacity, 64), dtype=torch.uint8, device="cuda")
        self.future_board_2 = torch.empty((capacity, 64), dtype=torch.uint8, device="cuda") if use_fut2_aux else None
        self.has_fut2 = torch.empty((capacity,), dtype=torch.uint8, device="cuda") if use_fut2_aux else None
        self.tac2 = torch.empty((capacity, 48), dtype=torch.uint8, device="cuda") if use_tac2_aux else None
        self.child_q_idx = torch.empty((capacity, MAX_CHILD_Q), dtype=torch.uint16, device="cuda")
        self.child_q_val = torch.empty((capacity, MAX_CHILD_Q), dtype=torch.float16, device="cuda")
        self.child_q_wt = torch.empty((capacity, MAX_CHILD_Q), dtype=torch.float16, device="cuda")
        self.has_opp_move = torch.empty((capacity,), dtype=torch.uint8, device="cuda")
        self.opp_move_flat = torch.empty((capacity,), dtype=torch.uint16, device="cuda")
        self.has_pv2_move = torch.empty((capacity,), dtype=torch.uint8, device="cuda") if use_pv2_aux else None
        self.pv2_move_flat = torch.empty((capacity,), dtype=torch.uint16, device="cuda") if use_pv2_aux else None
        self.has_opp3_move = torch.empty((capacity,), dtype=torch.uint8, device="cuda") if use_opp3_aux else None
        self.opp3_move_flat = torch.empty((capacity,), dtype=torch.uint16, device="cuda") if use_opp3_aux else None
        self.st4_wdl_q = torch.empty((capacity, 3), dtype=torch.uint8, device="cuda") if use_st4_val else None
        self.st20_wdl_q = torch.empty((capacity, 3), dtype=torch.uint8, device="cuda") if use_st20_val else None
        self.val_weight_q = torch.empty((capacity,), dtype=torch.uint8, device="cuda") if use_val_weight else None
        self._copy_stream = torch.cuda.Stream()
        self._stage_ev = torch.cuda.Event()
        self._stage_pending = False
        self.write_pos = 0
        self.size = 0
        self.total_added = 0

    def wait_stage(self) -> None:
        if self._stage_pending:
            self._stage_ev.synchronize()
            self._stage_pending = False

    def _unpack_stage_slice(self, dst_start: int, raw: torch.Tensor) -> None:
        end = dst_start + raw.shape[0]
        def _sl(name: str, dt: torch.dtype | None = None):
            off, sz = _SF[name]
            t = raw[:, off:off + sz]
            return t if dt is None else t.view(dt)
        self.board[dst_start:end].copy_(_sl("board"))
        self.pol_idx[dst_start:end].copy_(_sl("pol_idx", torch.uint16))
        self.pol_prob[dst_start:end].copy_(_sl("pol_prob", torch.float32).half())
        self.has_policy[dst_start:end].copy_(_sl("has_policy").squeeze(1))
        self.wdl_target[dst_start:end].copy_(_sl("wdl_target", torch.float32).half())
        self.soft_wdl[dst_start:end].copy_(_sl("soft_wdl", torch.float32).half())
        if self.st_wdl is not None:
            self.st_wdl[dst_start:end].copy_(_sl("z_wdl", torch.float32).half())
        self.mlh[dst_start:end].copy_(_sl("mlh", torch.float32).squeeze(1).half())
        self.future_board[dst_start:end].copy_(_sl("future_board"))
        if self.future_board_2 is not None:
            self.future_board_2[dst_start:end].copy_(_sl("future_board_2"))
            self.has_fut2[dst_start:end].copy_(_sl("has_fut2").squeeze(1))
        if self.tac2 is not None:
            self.tac2[dst_start:end].copy_(_sl("tac2"))
        self.child_q_idx[dst_start:end].copy_(_sl("child_q_idx", torch.uint16))
        self.child_q_val[dst_start:end].copy_(_sl("child_q_val", torch.float32).half())
        self.child_q_wt[dst_start:end].copy_(_sl("child_q_wt", torch.float32).half())
        self.has_opp_move[dst_start:end].copy_(_sl("has_opp_move").squeeze(1))
        self.opp_move_flat[dst_start:end].copy_(_sl("opp_move_flat", torch.uint16).squeeze(1))
        if self.has_pv2_move is not None:
            self.has_pv2_move[dst_start:end].copy_(_sl("has_pv2_move").squeeze(1))
            self.pv2_move_flat[dst_start:end].copy_(_sl("pv2_move_flat", torch.uint16).squeeze(1))
        if self.has_opp3_move is not None:
            self.has_opp3_move[dst_start:end].copy_(_sl("has_opp3_move").squeeze(1))
            self.opp3_move_flat[dst_start:end].copy_(_sl("opp3_move_flat", torch.uint16).squeeze(1))
        if self.st4_wdl_q is not None:
            self.st4_wdl_q[dst_start:end].copy_(_sl("st4_wdl_q"))
        if self.st20_wdl_q is not None:
            self.st20_wdl_q[dst_start:end].copy_(_sl("st20_wdl_q"))
        if self.val_weight_q is not None:
            self.val_weight_q[dst_start:end].copy_(_sl("val_weight_q").squeeze(1))

    @torch.no_grad()
    def add_pinned(self, raw_u8_pinned: torch.Tensor, n: int) -> None:
        """Zero-stall single-DMA H2D transfer on dedicated copy stream + GPU-side struct unpack."""
        if n == 0:
            return
        cur_stream = torch.cuda.current_stream()
        with torch.cuda.stream(self._copy_stream):
            d_raw = torch.empty((n, SAMPLE_BYTES), dtype=torch.uint8, device="cuda")
            d_raw.copy_(raw_u8_pinned[:n], non_blocking=True)
            self._stage_ev.record(self._copy_stream)
        d_raw.record_stream(self._copy_stream)
        d_raw.record_stream(cur_stream)
        self._stage_pending = True
        cur_stream.wait_event(self._stage_ev)
        if n >= self.cap:
            self._unpack_stage_slice(0, d_raw[-self.cap:])
            self.write_pos = 0
            self.size = self.cap
        else:
            end = self.write_pos + n
            if end <= self.cap:
                self._unpack_stage_slice(self.write_pos, d_raw)
            else:
                first = self.cap - self.write_pos
                self._unpack_stage_slice(self.write_pos, d_raw[:first])
                self._unpack_stage_slice(0, d_raw[first:])
            self.write_pos = end % self.cap
            self.size = min(self.cap, self.size + n)
        self.total_added += n

    def _put_slice(self, dst_start: int, arr: np.ndarray) -> None:
        end = dst_start + len(arr)
        self.board[dst_start:end].copy_(torch.from_numpy(np.ascontiguousarray(arr["board"])), non_blocking=True)
        self.pol_idx[dst_start:end].copy_(torch.from_numpy(np.ascontiguousarray(arr["pol_idx"])), non_blocking=True)
        self.pol_prob[dst_start:end].copy_(torch.from_numpy(np.ascontiguousarray(arr["pol_prob"])).half(), non_blocking=True)
        self.has_policy[dst_start:end].copy_(torch.from_numpy(np.ascontiguousarray(arr["has_policy"])), non_blocking=True)
        self.wdl_target[dst_start:end].copy_(torch.from_numpy(np.ascontiguousarray(arr["wdl_target"])).half(), non_blocking=True)
        self.soft_wdl[dst_start:end].copy_(torch.from_numpy(np.ascontiguousarray(arr["soft_wdl"])).half(), non_blocking=True)
        if self.st_wdl is not None:
            self.st_wdl[dst_start:end].copy_(torch.from_numpy(np.ascontiguousarray(arr["z_wdl"])).half(), non_blocking=True)
        self.mlh[dst_start:end].copy_(torch.from_numpy(np.ascontiguousarray(arr["mlh"])).half(), non_blocking=True)
        self.future_board[dst_start:end].copy_(torch.from_numpy(np.ascontiguousarray(arr["future_board"])), non_blocking=True)
        if self.future_board_2 is not None:
            self.future_board_2[dst_start:end].copy_(torch.from_numpy(np.ascontiguousarray(arr["future_board_2"])), non_blocking=True)
            self.has_fut2[dst_start:end].copy_(torch.from_numpy(np.ascontiguousarray(arr["has_fut2"])), non_blocking=True)
        if self.tac2 is not None:
            t2_u8 = np.ascontiguousarray(arr["tac2"]).view(np.uint8).reshape(len(arr), 48)
            self.tac2[dst_start:end].copy_(torch.from_numpy(t2_u8), non_blocking=True)
        self.child_q_idx[dst_start:end].copy_(torch.from_numpy(np.ascontiguousarray(arr["child_q_idx"])), non_blocking=True)
        self.child_q_val[dst_start:end].copy_(torch.from_numpy(np.ascontiguousarray(arr["child_q_val"])).half(), non_blocking=True)
        self.child_q_wt[dst_start:end].copy_(torch.from_numpy(np.ascontiguousarray(arr["child_q_wt"])).half(), non_blocking=True)
        self.has_opp_move[dst_start:end].copy_(torch.from_numpy(np.ascontiguousarray(arr["has_opp_move"])), non_blocking=True)
        self.opp_move_flat[dst_start:end].copy_(torch.from_numpy(np.ascontiguousarray(arr["opp_move_flat"])), non_blocking=True)
        if self.has_pv2_move is not None:
            self.has_pv2_move[dst_start:end].copy_(torch.from_numpy(np.ascontiguousarray(arr["has_pv2_move"])), non_blocking=True)
            self.pv2_move_flat[dst_start:end].copy_(torch.from_numpy(np.ascontiguousarray(arr["pv2_move_flat"])), non_blocking=True)
        if self.has_opp3_move is not None:
            self.has_opp3_move[dst_start:end].copy_(torch.from_numpy(np.ascontiguousarray(arr["has_opp3_move"])), non_blocking=True)
            self.opp3_move_flat[dst_start:end].copy_(torch.from_numpy(np.ascontiguousarray(arr["opp3_move_flat"])), non_blocking=True)
        if self.st4_wdl_q is not None:
            self.st4_wdl_q[dst_start:end].copy_(torch.from_numpy(np.ascontiguousarray(arr["st4_wdl_q"])), non_blocking=True)
        if self.st20_wdl_q is not None:
            self.st20_wdl_q[dst_start:end].copy_(torch.from_numpy(np.ascontiguousarray(arr["st20_wdl_q"])), non_blocking=True)
        if self.val_weight_q is not None:
            self.val_weight_q[dst_start:end].copy_(torch.from_numpy(np.ascontiguousarray(arr["val_weight_q"])), non_blocking=True)

    @torch.no_grad()
    def add(self, arr: np.ndarray) -> None:
        n = len(arr)
        if n == 0:
            return
        if n >= self.cap:
            self._put_slice(0, arr[-self.cap:])
            self.write_pos = 0
            self.size = self.cap
        else:
            end = self.write_pos + n
            if end <= self.cap:
                self._put_slice(self.write_pos, arr)
            else:
                first = self.cap - self.write_pos
                self._put_slice(self.write_pos, arr[:first])
                self._put_slice(0, arr[first:])
            self.write_pos = end % self.cap
            self.size = min(self.cap, self.size + n)
        self.total_added += n

    def active_window(self) -> int:
        w = int(self.window_scale * (max(1, self.total_added) ** 0.72))
        w = max(self.min_window, min(self.cap, w))
        return min(self.size, w)

    @torch.no_grad()
    def sample_tensors(self, batch_size: int):
        w = self.active_window()
        if self.recency_pow == 1.0:
            offsets = torch.randint(0, w, (batch_size,), device="cuda", dtype=torch.int64)
        else:
            u = torch.rand((batch_size,), device="cuda", dtype=torch.float32)
            offsets = (u.pow(self.recency_pow) * w).to(torch.int64).clamp(0, w - 1)
        idx = (self.write_pos - 1 - offsets) % self.cap
        return (
            self.board.index_select(0, idx),
            self.pol_idx.index_select(0, idx).to(torch.int64),
            self.pol_prob.index_select(0, idx).float(),
            self.has_policy.index_select(0, idx).float(),
            self.wdl_target.index_select(0, idx).float(),
            self.soft_wdl.index_select(0, idx).float(),
            self.st_wdl.index_select(0, idx).float() if self.st_wdl is not None else None,
            self.mlh.index_select(0, idx).float(),
            self.future_board.index_select(0, idx).to(torch.int64),
            self.child_q_idx.index_select(0, idx).to(torch.int64),
            self.child_q_val.index_select(0, idx).float(),
            self.child_q_wt.index_select(0, idx).float(),
            self.has_opp_move.index_select(0, idx).float(),
            self.opp_move_flat.index_select(0, idx).to(torch.int64),
            self.future_board_2.index_select(0, idx).to(torch.int64) if self.future_board_2 is not None else None,
            self.has_fut2.index_select(0, idx).float() if self.has_fut2 is not None else None,
            self.tac2.index_select(0, idx) if self.tac2 is not None else None,
            self.has_pv2_move.index_select(0, idx).float() if self.has_pv2_move is not None else None,
            self.pv2_move_flat.index_select(0, idx).to(torch.int64) if self.pv2_move_flat is not None else None,
            self.has_opp3_move.index_select(0, idx).float() if self.has_opp3_move is not None else None,
            self.opp3_move_flat.index_select(0, idx).to(torch.int64) if self.opp3_move_flat is not None else None,
            self.st4_wdl_q.index_select(0, idx) if self.st4_wdl_q is not None else None,
            self.st20_wdl_q.index_select(0, idx) if self.st20_wdl_q is not None else None,
            (self.val_weight_q.index_select(0, idx).float() * (1.0 / 255.0)) if self.val_weight_q is not None else None,
        )


@torch.no_grad()
def calibrate_bn(model: nn.Module, replay: GpuReplayBuffer, unpacker: BitboardUnpacker,
                 is_nhwc: bool, batches: int = 32, batch_size: int = 1024) -> None:
    if replay.size < batch_size:
        return
    has_bn = any(isinstance(m, nn.BatchNorm2d) for m in model.modules())
    if not has_bn:
        return
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.reset_running_stats()
            m.momentum = None
    model.train()
    for _ in range(batches):
        b_raw = replay.sample_tensors(batch_size)[0]
        x = unpacker(b_raw, dtype=torch.bfloat16)
        if is_nhwc:
            x = x.to(memory_format=torch.channels_last)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = model.forward_infer(x)
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.momentum = 0.1


def sync_weights(dst: nn.Module, src: nn.Module) -> None:
    with torch.no_grad():
        for pd, ps in zip(dst.parameters(), src.parameters()):
            pd.data.copy_(ps.data)
        for bd, bs in zip(dst.buffers(), src.buffers()):
            bd.data.copy_(bs.data)


class FusedInferSyncer:
    """Bit-exact in-place Conv2d+BatchNorm2d fusion and CUDA-Graph-safe weight syncer for self-play infer_model."""
    def __init__(self, dst_infer: nn.Module, src_train: nn.Module, is_nhwc: bool):
        self.fused_pairs: list[tuple[nn.Conv2d, nn.Conv2d, nn.BatchNorm2d]] = []
        fused_src_param_ids: set[int] = set()
        fused_dst_param_ids: set[int] = set()
        fused_src_buf_ids: set[int] = set()
        fused_dst_buf_ids: set[int] = set()

        def _make_fused_conv(conv_d: nn.Conv2d, conv_s: nn.Conv2d, bn_s: nn.BatchNorm2d) -> nn.Conv2d:
            nc = nn.Conv2d(
                conv_d.in_channels, conv_d.out_channels, conv_d.kernel_size,
                stride=conv_d.stride, padding=conv_d.padding, groups=conv_d.groups, bias=True,
            ).to(device=conv_d.weight.device, dtype=conv_d.weight.dtype)
            if is_nhwc:
                nc = nc.to(memory_format=torch.channels_last)
            self.fused_pairs.append((nc, conv_s, bn_s))
            for p in nc.parameters():
                fused_dst_param_ids.add(id(p))
            for p in conv_s.parameters():
                fused_src_param_ids.add(id(p))
            for p in bn_s.parameters():
                fused_src_param_ids.add(id(p))
            for b in bn_s.buffers():
                fused_src_buf_ids.add(id(b))
            return nc

        if (hasattr(dst_infer, "stem") and isinstance(dst_infer.stem, nn.Sequential)
                and len(dst_infer.stem) >= 2 and isinstance(dst_infer.stem[0], nn.Conv2d)
                and isinstance(dst_infer.stem[1], nn.BatchNorm2d)):
            dst_infer.stem[0] = _make_fused_conv(dst_infer.stem[0], src_train.stem[0], src_train.stem[1])
            dst_infer.stem[1] = nn.Identity()

        if hasattr(dst_infer, "convs") and hasattr(src_train, "convs"):
            for bd, bs in zip(dst_infer.convs, src_train.convs):
                pairs = (("dw", "n1"), ("p2", "n2")) if hasattr(bd, "dw") else (("c1", "n1"), ("c2", "n2"), ("p1", "n1"), ("p3", "n3"), ("c3", "n3"), ("p4", "n4"))
                for cname, bname in pairs:
                    if hasattr(bd, cname) and hasattr(bd, bname):
                        cd, bnd = getattr(bd, cname), getattr(bd, bname)
                        cs, bns = getattr(bs, cname), getattr(bs, bname)
                        if isinstance(cd, nn.Conv2d) and isinstance(bnd, nn.BatchNorm2d):
                            setattr(bd, cname, _make_fused_conv(cd, cs, bns))
                            setattr(bd, bname, nn.Identity())

        self.int8_pairs: list[tuple[W8A8Int8Linear, nn.Linear]] = []
        dst_mods = dict(dst_infer.named_modules())
        src_mods = dict(src_train.named_modules())
        for mname, md in dst_mods.items():
            if isinstance(md, W8A8Int8Linear) and mname in src_mods and isinstance(src_mods[mname], nn.Linear):
                ms = src_mods[mname]
                self.int8_pairs.append((md, ms))
                for p in md.parameters():
                    fused_dst_param_ids.add(id(p))
                for b in md.buffers():
                    fused_dst_buf_ids.add(id(b))
                for p in ms.parameters():
                    fused_src_param_ids.add(id(p))

        dst_params = {n: p for n, p in dst_infer.named_parameters() if id(p) not in fused_dst_param_ids}
        src_params = {n: p for n, p in src_train.named_parameters() if id(p) not in fused_src_param_ids}
        assert set(dst_params.keys()) == set(src_params.keys()), (
            f"FusedInferSyncer param mismatch: {set(dst_params.keys()) ^ set(src_params.keys())}"
        )
        self.direct_params = [(dst_params[n], src_params[n]) for n in dst_params]

        dst_bufs = {n: b for n, b in dst_infer.named_buffers() if id(b) not in fused_dst_buf_ids}
        src_bufs = {n: b for n, b in src_train.named_buffers() if id(b) not in fused_src_buf_ids}
        assert set(dst_bufs.keys()) == set(src_bufs.keys()), (
            f"FusedInferSyncer buffer mismatch: {set(dst_bufs.keys()) ^ set(src_bufs.keys())}"
        )
        self.direct_bufs = [(dst_bufs[n], src_bufs[n]) for n in dst_bufs]
        self.sync()

    @torch.no_grad()
    def sync(self) -> None:
        for dst_c, src_c, src_bn in self.fused_pairs:
            w = src_c.weight.detach().float()
            mean = src_bn.running_mean.float()
            var = src_bn.running_var.float()
            gamma = src_bn.weight.detach().float()
            beta = src_bn.bias.detach().float()
            scale = gamma / torch.sqrt(var + src_bn.eps)
            dst_c.weight.data.copy_((w * scale.view(-1, 1, 1, 1)).to(dst_c.weight.dtype))
            dst_c.bias.data.copy_((beta - mean * scale).to(dst_c.bias.dtype))
        for pd, ps in self.direct_params:
            pd.data.copy_(ps.data)
        for bd, bs in self.direct_bufs:
            bd.data.copy_(bs.data)
        for dst_i8, src_lin in self.int8_pairs:
            dst_i8.update_from(src_lin)


class FastEmaUpdater:
    """Single-kernel _foreach_lerp_ EMA updater (zero Python loop overhead)."""
    def __init__(self, ema: nn.Module, src: nn.Module):
        self.ema_p = [p.data for p in ema.parameters()]
        self.src_p = [p.data for p in src.parameters()]
        self.ema_fb = [b.data for b in ema.buffers() if b.is_floating_point()]
        self.src_fb = [b.data for b in src.buffers() if b.is_floating_point()]
        self.ema_ib = [b.data for b in ema.buffers() if not b.is_floating_point()]
        self.src_ib = [b.data for b in src.buffers() if not b.is_floating_point()]

    @torch.no_grad()
    def update(self, decay: float) -> None:
        w = 1.0 - decay
        torch._foreach_lerp_(self.ema_p, self.src_p, w)
        if self.ema_fb:
            torch._foreach_lerp_(self.ema_fb, self.src_fb, w)
        for bd, bs in zip(self.ema_ib, self.src_ib):
            bd.copy_(bs)


def get_curriculum_stage(frac: float, args) -> tuple:
    """Returns (p_end, p_mid, p_open, p_start, max_plies, resign_thresh, q_blend, n_fast, n_full, p_full, temp_plies, td_lambda)."""
    if args.no_curriculum:
        return (0.0, 0.0, 0.35, 0.65, 240, 2.0,
                args.q_blend, args.n_fast, args.n_full, args.p_full, 12, args.td_lambda)

    if args.schedule == "v9":
        # High-volume fresh chess + zero synthetic mid chaos after 8.4m + late N=96 tactical polish!
        if frac < 0.05:
            return (0.45, 0.20, 0.20, 0.15, 120, 2.0, 0.45, 16, 16, args.p_full, 12, 1.0)
        elif frac < 0.14:
            return (0.15, 0.10, 0.50, 0.25, 180, 2.0, 0.42, 24, 24, args.p_full, 10, 1.0)
        elif frac < 0.42:
            return (0.05, 0.00, 0.72, 0.23, 230, 2.0, 0.38, 32, 32, args.p_full, 8, args.td_lambda)
        elif frac < 0.65:
            return (0.05, 0.00, 0.73, 0.22, 260, 2.0, 0.36, 48, 48, args.p_full, 6, args.td_lambda)
        elif frac < 0.84:
            return (0.05, 0.00, 0.73, 0.22, 260, 2.0, 0.35, 64, 64, args.p_full, 5, args.td_lambda)
        else:
            return (0.05, 0.00, 0.73, 0.22, 260, 2.0, 0.35, 96, 96, args.p_full, 4, args.td_lambda)

    if args.schedule == "v8":
        # Ultra-high-volume Gumbel schedule (N: 12 -> 16 -> 24 -> 32 -> 48 -> ~2x more games/hr!)
        if frac < 0.05:
            return (0.45, 0.25, 0.15, 0.15, 120, 2.0, 0.45, 12, 12, args.p_full, 10, 1.0)
        elif frac < 0.15:
            return (0.15, 0.18, 0.42, 0.25, 180, 2.0, 0.42, 16, 16, args.p_full, 8, 1.0)
        elif frac < 0.45:
            return (0.05, 0.07, 0.63, 0.25, 230, 2.0, 0.38, 24, 24, args.p_full, 6, args.td_lambda)
        elif frac < 0.72:
            return (0.04, 0.06, 0.68, 0.22, 260, 2.0, 0.36, 32, 32, args.p_full, 6, args.td_lambda)
        else:
            return (0.04, 0.06, 0.68, 0.22, 260, 2.0, 0.35, 48, 48, args.p_full, 4, args.td_lambda)

    if args.schedule == "v15_pcr":
        # Gentle KataGo Gumbel PCR with p_mid=0 after 0.15: deep N=96..128 policy targets at ~56..76 avg sims/move
        rt = args.sp_resign_thresh if (args.sp_resign_frac > 0.0 and frac >= args.sp_resign_frac) else 2.0
        if frac < 0.05:
            return (0.45, 0.25, 0.15, 0.15, 120, 2.0, 0.45, 16, 16, 1.0, 12, 1.0)
        elif frac < 0.15:
            return (0.15, 0.18, 0.42, 0.25, 180, rt, 0.42, 24, 24, 1.0, 10, 1.0)
        elif frac < 0.45:
            return (0.05, 0.00, 0.70, 0.25, 230, rt, 0.38, 16, 64, 0.50, 8, args.td_lambda)
        elif frac < 0.75:
            return (0.04, 0.00, 0.74, 0.22, 260, rt, 0.36, 24, 96, 0.55, 6, args.td_lambda)
        else:
            return (0.04, 0.00, 0.74, 0.22, 260, rt, 0.35, 24, 128, 0.50, 5, args.td_lambda)

    if args.schedule == "v10_pcr":
        # Gentle KataGo Gumbel PCR: ~same avg sims/move as v7 (34..55), 2x deeper N=64..128 policy targets!
        rt = args.sp_resign_thresh if (args.sp_resign_frac > 0.0 and frac >= args.sp_resign_frac) else 2.0
        if frac < 0.05:
            return (0.45, 0.25, 0.15, 0.15, 120, 2.0, 0.45, 16, 16, 1.0, 12, 1.0)
        elif frac < 0.15:
            return (0.15, 0.18, 0.42, 0.25, 180, rt, 0.42, 12, 40, 0.45, 10, 1.0)
        elif frac < 0.45:
            return (0.05, 0.07, 0.63, 0.25, 230, rt, 0.38, 14, 64, 0.40, 8, args.td_lambda)
        elif frac < 0.72:
            return (0.04, 0.06, 0.68, 0.22, 260, rt, 0.36, 16, 96, 0.38, 6, args.td_lambda)
        else:
            return (0.04, 0.06, 0.68, 0.22, 260, rt, 0.35, 16, 128, 0.35, 6, args.td_lambda)

    if args.schedule == "v13_2h":
        # 2h fresh-chess schedule: early N=128 at f=0.60, zero synthetic end/mid after f=0.30 (88% open / 12% startpos)
        rt = args.sp_resign_thresh if (args.sp_resign_frac > 0.0 and frac >= args.sp_resign_frac) else 2.0
        if frac < 0.03:
            return (0.45, 0.25, 0.15, 0.15, 120, 2.0, 0.45, 16, 16, args.p_full, 12, 1.0)
        elif frac < 0.10:
            return (0.15, 0.18, 0.42, 0.25, 180, rt, 0.42, 24, 24, args.p_full, 10, 1.0)
        elif frac < 0.30:
            return (0.05, 0.07, 0.63, 0.25, 230, rt, 0.38, 48, 48, args.p_full, 8, args.td_lambda)
        elif frac < 0.45:
            return (0.00, 0.00, 0.88, 0.12, 260, rt, 0.36, 64, 64, args.p_full, 6, args.td_lambda)
        elif frac < 0.60:
            return (0.00, 0.00, 0.88, 0.12, 260, rt, 0.35, 96, 96, args.p_full, 6, args.td_lambda)
        else:
            return (0.00, 0.00, 0.88, 0.12, 260, rt, 0.34, 128, 128, args.p_full, 5, args.td_lambda)

    if args.schedule == "v12_2h":
        # 2-hour rung schedule: fast early volume -> deep tactical middlegame finish (N: 16->24->40->64->96->128)
        rt = args.sp_resign_thresh if (args.sp_resign_frac > 0.0 and frac >= args.sp_resign_frac) else 2.0
        if frac < 0.03:
            return (0.45, 0.25, 0.15, 0.15, 120, 2.0, 0.45, 16, 16, args.p_full, 12, 1.0)
        elif frac < 0.10:
            return (0.15, 0.18, 0.42, 0.25, 180, rt, 0.42, 24, 24, args.p_full, 10, 1.0)
        elif frac < 0.28:
            return (0.05, 0.07, 0.63, 0.25, 230, rt, 0.38, 40, 40, args.p_full, 8, args.td_lambda)
        elif frac < 0.55:
            return (0.04, 0.06, 0.68, 0.22, 260, rt, 0.36, 64, 64, args.p_full, 6, args.td_lambda)
        elif frac < 0.80:
            return (0.03, 0.05, 0.70, 0.22, 260, rt, 0.35, 96, 96, args.p_full, 6, args.td_lambda)
        else:
            return (0.03, 0.05, 0.70, 0.22, 260, rt, 0.34, 128, 128, args.p_full, 5, args.td_lambda)

    if args.schedule == "v7_fresh":
        # Fresh-chess v7: N=64 @ f=0.58, zero synthetic end/mid after f=0.35 (88% open / 12% startpos)
        rt = args.sp_resign_thresh if (args.sp_resign_frac > 0.0 and frac >= args.sp_resign_frac) else 2.0
        if frac < 0.05:
            return (0.45, 0.25, 0.15, 0.15, 120, 2.0, 0.45, 16, 16, args.p_full, 12, 1.0)
        elif frac < 0.15:
            return (0.15, 0.18, 0.42, 0.25, 180, rt, 0.42, 24, 24, args.p_full, 10, 1.0)
        elif frac < 0.35:
            return (0.05, 0.07, 0.63, 0.25, 230, rt, 0.38, 32, 32, args.p_full, 8, args.td_lambda)
        elif frac < 0.58:
            return (0.00, 0.00, 0.88, 0.12, 260, rt, 0.36, 48, 48, args.p_full, 6, args.td_lambda)
        else:
            return (0.00, 0.00, 0.88, 0.12, 260, rt, 0.35, 64, 64, args.p_full, 6, args.td_lambda)

    if args.schedule == "v11_deep":
        # Deeper middlegame tactical search (N: 16 -> 24 -> 40 -> 64 -> 96) + calibrated resign from 0.12
        rt = args.sp_resign_thresh if (args.sp_resign_frac > 0.0 and frac >= args.sp_resign_frac) else 2.0
        if frac < 0.05:
            return (0.45, 0.25, 0.15, 0.15, 120, 2.0, 0.45, 16, 16, args.p_full, 12, 1.0)
        elif frac < 0.14:
            return (0.15, 0.18, 0.42, 0.25, 180, rt, 0.42, 24, 24, args.p_full, 10, 1.0)
        elif frac < 0.42:
            return (0.05, 0.07, 0.63, 0.25, 230, rt, 0.38, 40, 40, args.p_full, 8, args.td_lambda)
        elif frac < 0.70:
            return (0.04, 0.06, 0.68, 0.22, 260, rt, 0.36, 64, 64, args.p_full, 6, args.td_lambda)
        else:
            return (0.04, 0.06, 0.68, 0.22, 260, rt, 0.35, 96, 96, args.p_full, 6, args.td_lambda)

    if args.schedule == "v14_2h":
        # High-volume 2-hour schedule keeping strong game turnaround (N: 16->24->32->48->64->80->96, p_mid=0 after 0.10)
        rt = args.sp_resign_thresh if (args.sp_resign_frac > 0.0 and frac >= args.sp_resign_frac) else 2.0
        if frac < 0.03:
            return (0.45, 0.25, 0.15, 0.15, 120, 2.0, 0.45, 16, 16, args.p_full, 12, 1.0)
        elif frac < 0.10:
            return (0.15, 0.18, 0.42, 0.25, 180, rt, 0.42, 24, 24, args.p_full, 10, 1.0)
        elif frac < 0.30:
            return (0.04, 0.00, 0.74, 0.22, 230, rt, 0.38, 32, 32, args.p_full, 8, args.td_lambda)
        elif frac < 0.55:
            return (0.04, 0.00, 0.74, 0.22, 260, rt, 0.36, 48, 48, args.p_full, 6, args.td_lambda)
        elif frac < 0.82:
            return (0.03, 0.00, 0.75, 0.22, 260, rt, 0.35, 64, 64, args.p_full, 6, args.td_lambda)
        elif frac < 0.92:
            return (0.03, 0.00, 0.75, 0.22, 260, rt, 0.35, 80, 80, args.p_full, 5, args.td_lambda)
        else:
            return (0.03, 0.00, 0.75, 0.22, 260, rt, 0.34, 96, 96, args.p_full, 5, args.td_lambda)

    if args.schedule == "v18_1h":
        # v17_1h high-volume foundation (0.00->0.72: N=16->64) + aligned WSD-sqrt cooldown polish (N=96->128)
        rt = args.sp_resign_thresh if (args.sp_resign_frac > 0.0 and frac >= args.sp_resign_frac) else 2.0
        if frac < 0.05:
            return (0.45, 0.25, 0.15, 0.15, 120, 2.0, 0.45, 16, 16, args.p_full, 12, 1.0)
        elif frac < 0.15:
            return (0.15, 0.18, 0.42, 0.25, 180, rt, 0.42, 24, 24, args.p_full, 10, 1.0)
        elif frac < 0.42:
            return (0.05, 0.07, 0.63, 0.25, 230, rt, 0.38, 32, 32, args.p_full, 8, args.td_lambda)
        elif frac < 0.62:
            return (0.04, 0.06, 0.68, 0.22, 260, rt, 0.36, 48, 48, args.p_full, 6, args.td_lambda)
        elif frac < 0.72:
            return (0.04, 0.06, 0.68, 0.22, 260, rt, 0.35, 64, 64, args.p_full, 6, args.td_lambda)
        elif frac < 0.86:
            return (0.04, 0.06, 0.68, 0.22, 260, rt, 0.35, 96, 96, args.p_full, 5, args.td_lambda)
        else:
            return (0.04, 0.06, 0.68, 0.22, 260, rt, 0.34, 128, 128, args.p_full, 5, args.td_lambda)

    if args.schedule == "v18_15m":
        # Fast-bootstrap 15-minute (900s) schedule: cuts N=16..24 cold-start from 198s -> 117s, reclaiming +81s for N=32..64
        rt = args.sp_resign_thresh if (args.sp_resign_frac > 0.0 and frac >= args.sp_resign_frac) else 2.0
        if frac < 0.04:
            return (0.45, 0.25, 0.15, 0.15, 120, 2.0, 0.45, 16, 16, args.p_full, 12, 1.0)
        elif frac < 0.13:
            return (0.15, 0.18, 0.42, 0.25, 180, rt, 0.42, 24, 24, args.p_full, 10, 1.0)
        elif frac < 0.46:
            return (0.05, 0.07, 0.63, 0.25, 230, rt, 0.38, 32, 32, args.p_full, 8, args.td_lambda)
        elif frac < 0.76:
            return (0.04, 0.06, 0.68, 0.22, 260, rt, 0.36, 48, 48, args.p_full, 6, args.td_lambda)
        else:
            return (0.04, 0.06, 0.68, 0.22, 260, rt, 0.35, 64, 64, args.p_full, 5, args.td_lambda)

    if args.schedule == "v17_1h_fb":
        # Exact v17_1h with wall-clock-capped bootstrap (N=16..24 = 198s vs 540s, reclaiming +5.7m for N=32..96)
        rt = args.sp_resign_thresh if (args.sp_resign_frac > 0.0 and frac >= args.sp_resign_frac) else 2.0
        if frac < 0.015:
            return (0.45, 0.25, 0.15, 0.15, 120, 2.0, 0.45, 16, 16, args.p_full, 12, 1.0)
        elif frac < 0.055:
            return (0.15, 0.18, 0.42, 0.25, 180, rt, 0.42, 24, 24, args.p_full, 10, 1.0)
        elif frac < 0.38:
            return (0.05, 0.07, 0.63, 0.25, 230, rt, 0.38, 32, 32, args.p_full, 8, args.td_lambda)
        elif frac < 0.62:
            return (0.04, 0.06, 0.68, 0.22, 260, rt, 0.36, 48, 48, args.p_full, 6, args.td_lambda)
        elif frac < 0.83:
            return (0.04, 0.06, 0.68, 0.22, 260, rt, 0.35, 64, 64, args.p_full, 6, args.td_lambda)
        else:
            return (0.04, 0.06, 0.68, 0.22, 260, rt, 0.35, 96, 96, args.p_full, 5, args.td_lambda)

    if args.schedule == "v18_4h_n256_fb":
        # Exact v18_4h_n256 with wall-clock-capped bootstrap (N=16..24 = 216s vs 864s, reclaiming +10.8m for N=32..256)
        rt = args.sp_resign_thresh if (args.sp_resign_frac > 0.0 and frac >= args.sp_resign_frac) else 2.0
        if frac < 0.005:
            return (0.45, 0.25, 0.15, 0.15, 120, 2.0, 0.45, 16, 16, args.p_full, 12, 1.0)
        elif frac < 0.015:
            return (0.15, 0.18, 0.42, 0.25, 180, rt, 0.42, 24, 24, args.p_full, 10, 1.0)
        elif frac < 0.14:
            return (0.04, 0.00, 0.74, 0.22, 230, rt, 0.38, 32, 32, args.p_full, 8, args.td_lambda)
        elif frac < 0.34:
            return (0.04, 0.00, 0.74, 0.22, 260, rt, 0.36, 48, 48, args.p_full, 6, args.td_lambda)
        elif frac < 0.54:
            return (0.03, 0.00, 0.75, 0.22, 260, rt, 0.35, 64, 64, args.p_full, 6, args.td_lambda)
        elif frac < 0.72:
            return (0.03, 0.00, 0.75, 0.22, 260, rt, 0.35, 96, 96, args.p_full, 5, args.td_lambda)
        elif frac < 0.88:
            return (0.03, 0.00, 0.75, 0.22, 260, rt, 0.34, 192, 192, args.p_full, 5, args.td_lambda)
        else:
            return (0.03, 0.00, 0.75, 0.22, 260, rt, 0.34, 256, 256, args.p_full, 4, args.td_lambda)

    if args.schedule == "v17_15m":
        # High-volume 15-minute (900s) schedule: fast bootstrap + N=16->24->32->48->64 keeping strong cd step count
        rt = args.sp_resign_thresh if (args.sp_resign_frac > 0.0 and frac >= args.sp_resign_frac) else 2.0
        if frac < 0.08:
            return (0.45, 0.25, 0.15, 0.15, 120, 2.0, 0.45, 16, 16, args.p_full, 12, 1.0)
        elif frac < 0.22:
            return (0.15, 0.18, 0.42, 0.25, 180, rt, 0.42, 24, 24, args.p_full, 10, 1.0)
        elif frac < 0.52:
            return (0.05, 0.07, 0.63, 0.25, 230, rt, 0.38, 32, 32, args.p_full, 8, args.td_lambda)
        elif frac < 0.78:
            return (0.04, 0.06, 0.68, 0.22, 260, rt, 0.36, 48, 48, args.p_full, 6, args.td_lambda)
        else:
            return (0.04, 0.06, 0.68, 0.22, 260, rt, 0.35, 64, 64, args.p_full, 5, args.td_lambda)

    if args.schedule == "v17_30m":
        # High-volume 30-minute (1800s) schedule: v17_1h anchor with N=16->24->32->48->64->80 cooldown polish
        rt = args.sp_resign_thresh if (args.sp_resign_frac > 0.0 and frac >= args.sp_resign_frac) else 2.0
        if frac < 0.06:
            return (0.45, 0.25, 0.15, 0.15, 120, 2.0, 0.45, 16, 16, args.p_full, 12, 1.0)
        elif frac < 0.18:
            return (0.15, 0.18, 0.42, 0.25, 180, rt, 0.42, 24, 24, args.p_full, 10, 1.0)
        elif frac < 0.45:
            return (0.05, 0.07, 0.63, 0.25, 230, rt, 0.38, 32, 32, args.p_full, 8, args.td_lambda)
        elif frac < 0.70:
            return (0.04, 0.06, 0.68, 0.22, 260, rt, 0.36, 48, 48, args.p_full, 6, args.td_lambda)
        elif frac < 0.86:
            return (0.04, 0.06, 0.68, 0.22, 260, rt, 0.35, 64, 64, args.p_full, 6, args.td_lambda)
        else:
            return (0.04, 0.06, 0.68, 0.22, 260, rt, 0.35, 80, 80, args.p_full, 5, args.td_lambda)

    if args.schedule == "v17_1h":
        # High-volume 1h schedule preserving v7's p_mid=0.06 anchor with deeper late N=96 polish for T3-Safe 440k/s
        rt = args.sp_resign_thresh if (args.sp_resign_frac > 0.0 and frac >= args.sp_resign_frac) else 2.0
        if frac < 0.05:
            return (0.45, 0.25, 0.15, 0.15, 120, 2.0, 0.45, 16, 16, args.p_full, 12, 1.0)
        elif frac < 0.15:
            return (0.15, 0.18, 0.42, 0.25, 180, rt, 0.42, 24, 24, args.p_full, 10, 1.0)
        elif frac < 0.42:
            return (0.05, 0.07, 0.63, 0.25, 230, rt, 0.38, 32, 32, args.p_full, 8, args.td_lambda)
        elif frac < 0.65:
            return (0.04, 0.06, 0.68, 0.22, 260, rt, 0.36, 48, 48, args.p_full, 6, args.td_lambda)
        elif frac < 0.84:
            return (0.04, 0.06, 0.68, 0.22, 260, rt, 0.35, 64, 64, args.p_full, 6, args.td_lambda)
        else:
            return (0.04, 0.06, 0.68, 0.22, 260, rt, 0.35, 96, 96, args.p_full, 5, args.td_lambda)

    if args.schedule == "v19_4h":
        # Front-loaded 4h schedule: compresses N=16..48 to first 48m (0.00-0.20), reaches N=128 BEFORE cooldown (0.58),
        # and runs the ENTIRE 0.72->1.00 WSD-sqrt cooldown (67m) on N=160 deep tactical targets!
        rt = args.sp_resign_thresh if (args.sp_resign_frac > 0.0 and frac >= args.sp_resign_frac) else 2.0
        if frac < 0.02:
            return (0.45, 0.25, 0.15, 0.15, 120, 2.0, 0.45, 16, 16, args.p_full, 12, 1.0)
        elif frac < 0.05:
            return (0.15, 0.18, 0.42, 0.25, 180, rt, 0.42, 24, 24, args.p_full, 10, 1.0)
        elif frac < 0.11:
            return (0.04, 0.00, 0.74, 0.22, 230, rt, 0.38, 32, 32, args.p_full, 8, args.td_lambda)
        elif frac < 0.20:
            return (0.04, 0.00, 0.74, 0.22, 260, rt, 0.36, 48, 48, args.p_full, 6, args.td_lambda)
        elif frac < 0.40:
            return (0.03, 0.00, 0.75, 0.22, 260, rt, 0.35, 64, 64, args.p_full, 6, args.td_lambda)
        elif frac < 0.58:
            return (0.03, 0.00, 0.75, 0.22, 260, rt, 0.35, 96, 96, args.p_full, 5, args.td_lambda)
        elif frac < 0.72:
            return (0.03, 0.00, 0.75, 0.22, 260, rt, 0.34, 128, 128, args.p_full, 5, args.td_lambda)
        else:
            return (0.03, 0.00, 0.75, 0.22, 260, rt, 0.34, 160, 160, args.p_full, 4, args.td_lambda)

    if args.schedule == "v19_4h_n192":
        # v19_4h with final 33.6m (0.86->1.00) pushed to ultra-deep N=192
        rt = args.sp_resign_thresh if (args.sp_resign_frac > 0.0 and frac >= args.sp_resign_frac) else 2.0
        if frac < 0.02:
            return (0.45, 0.25, 0.15, 0.15, 120, 2.0, 0.45, 16, 16, args.p_full, 12, 1.0)
        elif frac < 0.05:
            return (0.15, 0.18, 0.42, 0.25, 180, rt, 0.42, 24, 24, args.p_full, 10, 1.0)
        elif frac < 0.11:
            return (0.04, 0.00, 0.74, 0.22, 230, rt, 0.38, 32, 32, args.p_full, 8, args.td_lambda)
        elif frac < 0.20:
            return (0.04, 0.00, 0.74, 0.22, 260, rt, 0.36, 48, 48, args.p_full, 6, args.td_lambda)
        elif frac < 0.40:
            return (0.03, 0.00, 0.75, 0.22, 260, rt, 0.35, 64, 64, args.p_full, 6, args.td_lambda)
        elif frac < 0.58:
            return (0.03, 0.00, 0.75, 0.22, 260, rt, 0.35, 96, 96, args.p_full, 5, args.td_lambda)
        elif frac < 0.72:
            return (0.03, 0.00, 0.75, 0.22, 260, rt, 0.34, 128, 128, args.p_full, 5, args.td_lambda)
        elif frac < 0.86:
            return (0.03, 0.00, 0.75, 0.22, 260, rt, 0.34, 160, 160, args.p_full, 4, args.td_lambda)
        else:
            return (0.03, 0.00, 0.75, 0.22, 260, rt, 0.34, 192, 192, args.p_full, 4, args.td_lambda)

    if args.schedule == "v18_4h_n256":
        # Exact v18_4h high-volume foundation (0.00->0.72: N=16->96) + ultra-deep N=192->256 cooldown polish
        rt = args.sp_resign_thresh if (args.sp_resign_frac > 0.0 and frac >= args.sp_resign_frac) else 2.0
        if frac < 0.02:
            return (0.45, 0.25, 0.15, 0.15, 120, 2.0, 0.45, 16, 16, args.p_full, 12, 1.0)
        elif frac < 0.06:
            return (0.15, 0.18, 0.42, 0.25, 180, rt, 0.42, 24, 24, args.p_full, 10, 1.0)
        elif frac < 0.18:
            return (0.04, 0.00, 0.74, 0.22, 230, rt, 0.38, 32, 32, args.p_full, 8, args.td_lambda)
        elif frac < 0.36:
            return (0.04, 0.00, 0.74, 0.22, 260, rt, 0.36, 48, 48, args.p_full, 6, args.td_lambda)
        elif frac < 0.56:
            return (0.03, 0.00, 0.75, 0.22, 260, rt, 0.35, 64, 64, args.p_full, 6, args.td_lambda)
        elif frac < 0.72:
            return (0.03, 0.00, 0.75, 0.22, 260, rt, 0.35, 96, 96, args.p_full, 5, args.td_lambda)
        elif frac < 0.88:
            return (0.03, 0.00, 0.75, 0.22, 260, rt, 0.34, 192, 192, args.p_full, 5, args.td_lambda)
        else:
            return (0.03, 0.00, 0.75, 0.22, 260, rt, 0.34, 256, 256, args.p_full, 4, args.td_lambda)

    if args.schedule == "v18_4h_n192":
        # Exact v18_4h high-volume foundation (0.00->0.72: N=16->96, ~116k steps) + deeper N=160->192 cooldown polish
        rt = args.sp_resign_thresh if (args.sp_resign_frac > 0.0 and frac >= args.sp_resign_frac) else 2.0
        if frac < 0.02:
            return (0.45, 0.25, 0.15, 0.15, 120, 2.0, 0.45, 16, 16, args.p_full, 12, 1.0)
        elif frac < 0.06:
            return (0.15, 0.18, 0.42, 0.25, 180, rt, 0.42, 24, 24, args.p_full, 10, 1.0)
        elif frac < 0.18:
            return (0.04, 0.00, 0.74, 0.22, 230, rt, 0.38, 32, 32, args.p_full, 8, args.td_lambda)
        elif frac < 0.36:
            return (0.04, 0.00, 0.74, 0.22, 260, rt, 0.36, 48, 48, args.p_full, 6, args.td_lambda)
        elif frac < 0.56:
            return (0.03, 0.00, 0.75, 0.22, 260, rt, 0.35, 64, 64, args.p_full, 6, args.td_lambda)
        elif frac < 0.72:
            return (0.03, 0.00, 0.75, 0.22, 260, rt, 0.35, 96, 96, args.p_full, 5, args.td_lambda)
        elif frac < 0.86:
            return (0.03, 0.00, 0.75, 0.22, 260, rt, 0.34, 160, 160, args.p_full, 5, args.td_lambda)
        else:
            return (0.03, 0.00, 0.75, 0.22, 260, rt, 0.34, 192, 192, args.p_full, 4, args.td_lambda)

    if args.schedule == "v18_4h":
        # High-volume 4h schedule for hybrid_1c128_4a192_v256 (~400k/s, ~5.7B evals):
        # crisp early bootstrap -> N=96 pre-cooldown -> N=128->160 deep tactical polish across 0.72->1.00 cooldown
        rt = args.sp_resign_thresh if (args.sp_resign_frac > 0.0 and frac >= args.sp_resign_frac) else 2.0
        if frac < 0.02:
            return (0.45, 0.25, 0.15, 0.15, 120, 2.0, 0.45, 16, 16, args.p_full, 12, 1.0)
        elif frac < 0.06:
            return (0.15, 0.18, 0.42, 0.25, 180, rt, 0.42, 24, 24, args.p_full, 10, 1.0)
        elif frac < 0.18:
            return (0.04, 0.00, 0.74, 0.22, 230, rt, 0.38, 32, 32, args.p_full, 8, args.td_lambda)
        elif frac < 0.36:
            return (0.04, 0.00, 0.74, 0.22, 260, rt, 0.36, 48, 48, args.p_full, 6, args.td_lambda)
        elif frac < 0.56:
            return (0.03, 0.00, 0.75, 0.22, 260, rt, 0.35, 64, 64, args.p_full, 6, args.td_lambda)
        elif frac < 0.72:
            return (0.03, 0.00, 0.75, 0.22, 260, rt, 0.35, 96, 96, args.p_full, 5, args.td_lambda)
        elif frac < 0.86:
            return (0.03, 0.00, 0.75, 0.22, 260, rt, 0.34, 128, 128, args.p_full, 5, args.td_lambda)
        else:
            return (0.03, 0.00, 0.75, 0.22, 260, rt, 0.34, 160, 160, args.p_full, 4, args.td_lambda)

    if args.schedule == "v18_2h":
        # v17_2h high-volume foundation (0.00->0.72: N=16->64) + deeper WSD-sqrt cooldown polish (N=128->160)
        rt = args.sp_resign_thresh if (args.sp_resign_frac > 0.0 and frac >= args.sp_resign_frac) else 2.0
        if frac < 0.03:
            return (0.45, 0.25, 0.15, 0.15, 120, 2.0, 0.45, 16, 16, args.p_full, 12, 1.0)
        elif frac < 0.10:
            return (0.15, 0.18, 0.42, 0.25, 180, rt, 0.42, 24, 24, args.p_full, 10, 1.0)
        elif frac < 0.28:
            return (0.04, 0.00, 0.74, 0.22, 230, rt, 0.38, 32, 32, args.p_full, 8, args.td_lambda)
        elif frac < 0.50:
            return (0.04, 0.00, 0.74, 0.22, 260, rt, 0.36, 48, 48, args.p_full, 6, args.td_lambda)
        elif frac < 0.72:
            return (0.03, 0.00, 0.75, 0.22, 260, rt, 0.35, 64, 64, args.p_full, 6, args.td_lambda)
        elif frac < 0.86:
            return (0.03, 0.00, 0.75, 0.22, 260, rt, 0.34, 128, 128, args.p_full, 5, args.td_lambda)
        else:
            return (0.03, 0.00, 0.75, 0.22, 260, rt, 0.34, 160, 160, args.p_full, 4, args.td_lambda)

    if args.schedule == "v17_2h":
        # High-volume 2h schedule for T3-Safe 450k/s: v14_2h base + deeper N=96->128 late polish
        rt = args.sp_resign_thresh if (args.sp_resign_frac > 0.0 and frac >= args.sp_resign_frac) else 2.0
        if frac < 0.03:
            return (0.45, 0.25, 0.15, 0.15, 120, 2.0, 0.45, 16, 16, args.p_full, 12, 1.0)
        elif frac < 0.10:
            return (0.15, 0.18, 0.42, 0.25, 180, rt, 0.42, 24, 24, args.p_full, 10, 1.0)
        elif frac < 0.28:
            return (0.04, 0.00, 0.74, 0.22, 230, rt, 0.38, 32, 32, args.p_full, 8, args.td_lambda)
        elif frac < 0.50:
            return (0.04, 0.00, 0.74, 0.22, 260, rt, 0.36, 48, 48, args.p_full, 6, args.td_lambda)
        elif frac < 0.72:
            return (0.03, 0.00, 0.75, 0.22, 260, rt, 0.35, 64, 64, args.p_full, 6, args.td_lambda)
        elif frac < 0.86:
            return (0.03, 0.00, 0.75, 0.22, 260, rt, 0.35, 96, 96, args.p_full, 5, args.td_lambda)
        else:
            return (0.03, 0.00, 0.75, 0.22, 260, rt, 0.34, 128, 128, args.p_full, 5, args.td_lambda)

    if args.schedule == "v16_1h":
        # Clean 1h schedule (exact v7_nomid p_mid=0 after 0.15, late N: 48->64->80 for T3-Safe 480k/s)
        rt = args.sp_resign_thresh if (args.sp_resign_frac > 0.0 and frac >= args.sp_resign_frac) else 2.0
        if frac < 0.05:
            return (0.45, 0.25, 0.15, 0.15, 120, 2.0, 0.45, 16, 16, args.p_full, 12, 1.0)
        elif frac < 0.15:
            return (0.15, 0.18, 0.42, 0.25, 180, rt, 0.42, 24, 24, args.p_full, 10, 1.0)
        elif frac < 0.42:
            return (0.05, 0.00, 0.70, 0.25, 230, rt, 0.38, 32, 32, args.p_full, 8, args.td_lambda)
        elif frac < 0.68:
            return (0.04, 0.00, 0.74, 0.22, 260, rt, 0.36, 48, 48, args.p_full, 6, args.td_lambda)
        elif frac < 0.86:
            return (0.04, 0.00, 0.74, 0.22, 260, rt, 0.35, 64, 64, args.p_full, 6, args.td_lambda)
        else:
            return (0.04, 0.00, 0.74, 0.22, 260, rt, 0.35, 80, 80, args.p_full, 5, args.td_lambda)

    if args.schedule == "v7_nomid":
        # Exact v7 with p_mid=0.00 for frac >= 0.15 (weight shifted to p_open, keeping p_end=0.04-0.05)
        rt = args.sp_resign_thresh if (args.sp_resign_frac > 0.0 and frac >= args.sp_resign_frac) else 2.0
        if frac < 0.05:
            return (0.45, 0.25, 0.15, 0.15, 120, 2.0, 0.45, 16, 16, args.p_full, 12, 1.0)
        elif frac < 0.15:
            return (0.15, 0.18, 0.42, 0.25, 180, rt, 0.42, 24, 24, args.p_full, 10, 1.0)
        elif frac < 0.45:
            return (0.05, 0.00, 0.70, 0.25, 230, rt, 0.38, 32, 32, args.p_full, 8, args.td_lambda)
        elif frac < 0.72:
            return (0.04, 0.00, 0.74, 0.22, 260, rt, 0.36, 48, 48, args.p_full, 6, args.td_lambda)
        else:
            return (0.04, 0.00, 0.74, 0.22, 260, rt, 0.35, 64, 64, args.p_full, 6, args.td_lambda)

    if args.schedule == "v7_n96":
        # Clean p_mid=0.00 after 0.15 with N: 16->24->32->48->80->96
        rt = args.sp_resign_thresh if (args.sp_resign_frac > 0.0 and frac >= args.sp_resign_frac) else 2.0
        if frac < 0.05:
            return (0.45, 0.25, 0.15, 0.15, 120, 2.0, 0.45, 16, 16, args.p_full, 12, 1.0)
        elif frac < 0.15:
            return (0.15, 0.18, 0.42, 0.25, 180, rt, 0.42, 24, 24, args.p_full, 10, 1.0)
        elif frac < 0.42:
            return (0.05, 0.00, 0.70, 0.25, 230, rt, 0.38, 32, 32, args.p_full, 8, args.td_lambda)
        elif frac < 0.68:
            return (0.04, 0.00, 0.74, 0.22, 260, rt, 0.36, 48, 48, args.p_full, 6, args.td_lambda)
        elif frac < 0.85:
            return (0.04, 0.00, 0.74, 0.22, 260, rt, 0.35, 80, 80, args.p_full, 6, args.td_lambda)
        else:
            return (0.04, 0.00, 0.74, 0.22, 260, rt, 0.35, 96, 96, args.p_full, 5, args.td_lambda)

    if args.schedule == "v7":
        # High-volume fresh-game schedule (N: 16 -> 24 -> 32 -> 48 -> 64 -> ~50% more unique games/hr!)
        rt = args.sp_resign_thresh if (args.sp_resign_frac > 0.0 and frac >= args.sp_resign_frac) else 2.0
        if frac < 0.05:
            return (0.45, 0.25, 0.15, 0.15, 120, 2.0, 0.45, 16, 16, args.p_full, 12, 1.0)
        elif frac < 0.15:
            return (0.15, 0.18, 0.42, 0.25, 180, rt, 0.42, 24, 24, args.p_full, 10, 1.0)
        elif frac < 0.45:
            return (0.05, 0.07, 0.63, 0.25, 230, rt, 0.38, 32, 32, args.p_full, 8, args.td_lambda)
        elif frac < 0.72:
            return (0.04, 0.06, 0.68, 0.22, 260, rt, 0.36, 48, 48, args.p_full, 6, args.td_lambda)
        else:
            return (0.04, 0.06, 0.68, 0.22, 260, rt, 0.35, 64, 64, args.p_full, 6, args.td_lambda)

    if args.schedule == "v6":
        # Convergent high-sim schedule: hits N=96 at frac=0.60 (t=36m) BEFORE LR cooldown at frac=0.78!
        if frac < 0.05:
            return (0.45, 0.25, 0.15, 0.15, 120, 2.0, 0.45, 24, 24, args.p_full, 14, 1.0)
        elif frac < 0.14:
            return (0.15, 0.18, 0.42, 0.25, 180, 2.0, 0.42, 32, 32, args.p_full, 12, 1.0)
        elif frac < 0.36:
            return (0.05, 0.07, 0.63, 0.25, 230, 2.0, 0.38, 48, 48, args.p_full, 10, args.td_lambda)
        elif frac < 0.60:
            return (0.03, 0.05, 0.70, 0.22, 260, 2.0, 0.36, 64, 64, args.p_full, 8, args.td_lambda)
        else:
            return (0.02, 0.04, 0.72, 0.22, 260, 2.0, 0.35, 96, 96, args.p_full, 8, args.td_lambda)

    if args.schedule == "pcr1":
        # Asymmetric KataGo Gumbel PCR: fast zero-noise moves + deep N=128..256 full-search policy targets!
        if frac < 0.05:
            return (0.45, 0.25, 0.15, 0.15, 120, 2.0, 0.45, 24, 24, 1.0, 14, 1.0)
        elif frac < 0.15:
            return (0.15, 0.18, 0.42, 0.25, 180, 2.0, 0.42, 16, 64, 0.40, 12, 1.0)
        elif frac < 0.45:
            return (0.05, 0.07, 0.63, 0.25, 230, 2.0, 0.38, 16, 128, 0.35, 10, args.td_lambda)
        elif frac < 0.72:
            return (0.03, 0.05, 0.70, 0.22, 260, 2.0, 0.36, 16, 192, 0.30, 8, args.td_lambda)
        else:
            return (0.02, 0.04, 0.72, 0.22, 260, 2.0, 0.35, 16, 256, 0.28, 8, args.td_lambda)

    if args.schedule == "v5":
        # High-sim turbo schedule (N: 24 -> 40 -> 64 -> 80 -> 112, 72% diverse UHO, bootstrapped TD(lambda)!)
        if frac < 0.05:
            return (0.45, 0.25, 0.15, 0.15, 120, 2.0, 0.45, 24, 24, args.p_full, 14, 1.0)
        elif frac < 0.15:
            return (0.15, 0.18, 0.42, 0.25, 180, 2.0, 0.42, 40, 40, args.p_full, 12, 1.0)
        elif frac < 0.45:
            return (0.05, 0.07, 0.63, 0.25, 230, 2.0, 0.38, 64, 64, args.p_full, 10, args.td_lambda)
        elif frac < 0.72:
            return (0.03, 0.05, 0.70, 0.22, 260, 2.0, 0.36, 80, 80, args.p_full, 8, args.td_lambda)
        else:
            return (0.02, 0.04, 0.72, 0.22, 260, 2.0, 0.35, 112, 112, args.p_full, 8, args.td_lambda)

    if args.schedule == "v4":
        if frac < 0.05:
            return (0.45, 0.25, 0.15, 0.15, 120, 2.0, 0.45, 24, 24, args.p_full, 14, 1.0)
        elif frac < 0.15:
            return (0.15, 0.18, 0.42, 0.25, 180, 2.0, 0.42, 32, 32, args.p_full, 12, 1.0)
        elif frac < 0.45:
            return (0.05, 0.07, 0.63, 0.25, 230, 2.0, 0.38, 48, 48, args.p_full, 10, args.td_lambda)
        elif frac < 0.72:
            return (0.03, 0.05, 0.70, 0.22, 260, 2.0, 0.36, 64, 64, args.p_full, 8, args.td_lambda)
        else:
            return (0.02, 0.04, 0.72, 0.22, 260, 2.0, 0.35, 96, 96, args.p_full, 8, args.td_lambda)

    if args.schedule == "v3":
        if frac < 0.15:
            nf, nF = 24, 24
        elif frac < 0.45:
            nf, nF = 40, 40
        else:
            nf, nF = 64, 64
        if frac < 0.05:
            return (0.45, 0.25, 0.15, 0.15, 120, 2.0, 0.50, nf, nF, args.p_full, 16, args.td_lambda)
        elif frac < 0.15:
            return (0.18, 0.20, 0.31, 0.31, 180, 2.0, 0.46, nf, nF, args.p_full, 16, args.td_lambda)
        elif frac < 0.45:
            return (0.06, 0.08, 0.43, 0.43, 230, 2.0, 0.40, nf, nF, args.p_full, 16, args.td_lambda)
        else:
            return (0.03, 0.05, 0.46, 0.46, 260, 2.0, 0.32, nf, nF, args.p_full, 16, args.td_lambda)

    if args.schedule == "v2":
        if frac < 0.13:
            nf, nF = 24, 24
        elif frac < 0.43:
            nf, nF = 48, 48
        else:
            nf, nF = 80, 80
        if frac < 0.05:
            return (0.45, 0.25, 0.15, 0.15, 120, 2.0, 0.50, nf, nF, args.p_full, 16, args.td_lambda)
        elif frac < 0.13:
            return (0.18, 0.20, 0.31, 0.31, 180, 0.96, 0.46, nf, nF, args.p_full, 16, args.td_lambda)
        elif frac < 0.43:
            return (0.06, 0.08, 0.43, 0.43, 230, 0.96, 0.40, nf, nF, args.p_full, 16, args.td_lambda)
        else:
            return (0.03, 0.05, 0.46, 0.46, 260, 0.96, 0.30, nf, nF, args.p_full, 16, args.td_lambda)

    if args.dynamic_sims:
        if frac < 0.17:
            nf, nF = 24, 24
        elif frac < 0.50:
            nf, nF = 40, 40
        else:
            nf, nF = 64, 64
    else:
        nf, nF = args.n_fast, args.n_full

    if frac < 0.06:
        return (0.50, 0.25, 0.12, 0.13, 120, 2.0, 0.50, nf, nF, args.p_full, 16, args.td_lambda)
    elif frac < 0.17:
        return (0.20, 0.20, 0.30, 0.30, 180, 2.0, 0.48, nf, nF, args.p_full, 16, args.td_lambda)
    elif frac < 0.50:
        return (0.06, 0.10, 0.42, 0.42, 230, 2.0, 0.42, nf, nF, args.p_full, 16, args.td_lambda)
    else:
        return (0.03, 0.05, 0.46, 0.46, 260, 2.0, 0.35, nf, nF, args.p_full, 16, args.td_lambda)


def compute_st_val_weight(frac: float, cd_start: float, base_weight: float = 0.50, cd_min: float = -1.0) -> float:
    """Linear cooldown decay for st_val aux head weight (cd_min < 0 -> exact constant legacy behavior)."""
    if cd_min < 0.0 or frac < cd_start:
        return float(base_weight)
    cd = min(1.0, max(0.0, (frac - cd_start) / max(1e-6, 1.0 - cd_start)))
    return float(base_weight + cd * (cd_min - base_weight))


def compute_loss(
    out: dict,
    pol_idx: torch.Tensor,
    pol_prob: torch.Tensor,
    has_policy: torch.Tensor,
    wdl_target: torch.Tensor,
    soft_wdl: torch.Tensor,
    st_wdl: torch.Tensor | None,
    mlh_target: torch.Tensor,
    fut_target: torch.Tensor,
    cq_idx: torch.Tensor,
    cq_val: torch.Tensor,
    cq_wt: torch.Tensor,
    tac_target: torch.Tensor | None = None,
    has_opp: torch.Tensor | None = None,
    opp_target: torch.Tensor | None = None,
    fut2_target: torch.Tensor | None = None,
    has_fut2: torch.Tensor | None = None,
    tac2_target: torch.Tensor | None = None,
    has_pv2: torch.Tensor | None = None,
    pv2_target: torch.Tensor | None = None,
    has_opp3: torch.Tensor | None = None,
    opp3_target: torch.Tensor | None = None,
    st4_wdl_q: torch.Tensor | None = None,
    st20_wdl_q: torch.Tensor | None = None,
    val_weight: torch.Tensor | None = None,
    use_aux: bool = True,
    surprise_alpha: float = 0.0,
    wdl_weight: float = 1.5,
    pol_weight: float = 1.0,
    st_val_weight: float | torch.Tensor = 0.50,
    pv2_weight: float = 0.15,
    opp3_weight: float = 0.15,
    st4_val_weight: float = 0.35,
    st20_val_weight: float = 0.35,
    hl_gauss_weight: float = 0.40,
    hl_edges: torch.Tensor | None = None,
    opt_pol_weight: float = 0.25,
    opt_pol_thresh: float = 0.15,
):
    # 1. Policy soft cross-entropy
    log_p = F.log_softmax(out["pol"].float(), dim=-1)
    gathered_lp = log_p.gather(1, pol_idx)
    ce_per = -(pol_prob * gathered_lp).sum(dim=-1)

    if surprise_alpha > 0.0:
        with torch.no_grad():
            ent_tgt = -(pol_prob * (pol_prob.clamp_min(1e-7)).log()).sum(dim=-1)
            kl = (ce_per.detach() - ent_tgt).clamp_min(0.0)
            kl_mean = kl.mean().clamp_min(1e-4)
            sw = (1.0 - surprise_alpha) + surprise_alpha * (kl / kl_mean).clamp(0.25, 3.0)
    else:
        sw = None

    pol_w = has_policy if sw is None else (has_policy * sw)
    pol_denom = pol_w.sum().clamp_min(1.0)
    loss_pol = (ce_per * pol_w).sum() / pol_denom

    # 2. Main WDL cross-entropy (with optional per-ply de-correlation val_weight!)
    log_w = F.log_softmax(out["wdl"].float(), dim=-1)
    wdl_per = -(wdl_target * log_w).sum(dim=-1)
    if surprise_alpha > 0.0:
        with torch.no_grad():
            ent_w = -(wdl_target * wdl_target.clamp_min(1e-7).log()).sum(dim=-1)
            wkl = (wdl_per.detach() - ent_w).clamp_min(0.0)
            wkl_mean = wkl.mean().clamp_min(1e-4)
            sw_v = (1.0 - surprise_alpha) + surprise_alpha * (wkl / wkl_mean).clamp(0.35, 3.0)
        vw_eff = sw_v if val_weight is None else (sw_v * val_weight)
        loss_wdl = (wdl_per * vw_eff).sum() / vw_eff.sum().clamp_min(1.0)
    elif val_weight is not None:
        loss_wdl = (wdl_per * val_weight).sum() / val_weight.sum().clamp_min(1.0)
    else:
        loss_wdl = wdl_per.mean()

    # 3. MLH Huber loss
    loss_mlh = F.smooth_l1_loss(out["mlh"].float(), mlh_target, beta=0.1)

    total = pol_weight * loss_pol + wdl_weight * loss_wdl + 0.20 * loss_mlh
    loss_qaux = torch.zeros((), device=total.device)
    loss_fut = torch.zeros((), device=total.device)
    loss_cq = torch.zeros((), device=total.device)
    loss_tac = torch.zeros((), device=total.device)

    if use_aux:
        log_qa = F.log_softmax(out["q_aux"].float(), dim=-1)
        loss_qaux = -(soft_wdl * log_qa).sum(dim=-1).mean()
        loss_fut = F.cross_entropy(out["fut"].float().reshape(-1, 13), fut_target.reshape(-1))
        pred_cq = out["child_q"].float().gather(1, cq_idx)
        cq_err = F.smooth_l1_loss(pred_cq, cq_val, reduction="none", beta=0.1)
        wt_sum = cq_wt.sum().clamp_min(1.0)
        loss_cq = (cq_err * cq_wt).sum() / wt_sum
        total = total + 0.35 * loss_qaux + 0.30 * loss_fut + 0.45 * loss_cq

        if tac_target is not None and "tac" in out:
            tac_smooth = tac_target * 0.99 + 0.005
            loss_tac = F.binary_cross_entropy_with_logits(out["tac"].float(), tac_smooth)
            total = total + 0.25 * loss_tac

        if opp_target is not None and has_opp is not None and "opp_pol" in out:
            opp_ce = F.cross_entropy(out["opp_pol"].float(), opp_target, reduction="none")
            loss_opp = (opp_ce * has_opp).sum() / has_opp.sum().clamp_min(1.0)
            total = total + 0.15 * loss_opp

        if pv2_target is not None and has_pv2 is not None and "pv2_pol" in out:
            pv2_ce = F.cross_entropy(out["pv2_pol"].float(), pv2_target, reduction="none")
            loss_pv2 = (pv2_ce * has_pv2).sum() / has_pv2.sum().clamp_min(1.0)
            total = total + pv2_weight * loss_pv2

        if opp3_target is not None and has_opp3 is not None and "opp3_pol" in out:
            opp3_ce = F.cross_entropy(out["opp3_pol"].float(), opp3_target, reduction="none")
            loss_opp3 = (opp3_ce * has_opp3).sum() / has_opp3.sum().clamp_min(1.0)
            total = total + opp3_weight * loss_opp3

        if "st_val" in out and st_wdl is not None:
            log_st = F.log_softmax(out["st_val"].float(), dim=-1)
            loss_st = -(st_wdl * log_st).sum(dim=-1).mean()
            total = total + st_val_weight * loss_st

        if "st4_val" in out and st4_wdl_q is not None:
            tgt4 = st4_wdl_q.float() / 255.0
            tgt4 = tgt4 / tgt4.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            loss_st4 = -(tgt4 * F.log_softmax(out["st4_val"].float(), dim=-1)).sum(dim=-1).mean()
            total = total + st4_val_weight * loss_st4

        if "st20_val" in out and st20_wdl_q is not None:
            tgt20 = st20_wdl_q.float() / 255.0
            tgt20 = tgt20 / tgt20.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            loss_st20 = -(tgt20 * F.log_softmax(out["st20_val"].float(), dim=-1)).sum(dim=-1).mean()
            total = total + st20_val_weight * loss_st20

        if "err" in out:
            with torch.no_grad():
                wp = F.softmax(out["wdl"].float(), dim=-1)
                q_pred = wp[:, 0] - wp[:, 2]
                q_tgt = wdl_target[:, 0] - wdl_target[:, 2]
                err_tgt = (q_pred - q_tgt).pow(2).clamp(0.0, 2.0)
            loss_err = F.smooth_l1_loss(out["err"].float(), err_tgt, beta=0.1)
            total = total + 0.25 * loss_err

        if fut2_target is not None and has_fut2 is not None and "fut2" in out:
            f2_ce = F.cross_entropy(
                out["fut2"].float().reshape(-1, 13), fut2_target.reshape(-1), reduction="none"
            ).view(-1, 64).mean(dim=1)
            loss_fut2 = (f2_ce * has_fut2).sum() / has_fut2.sum().clamp_min(1.0)
            total = total + 0.15 * loss_fut2

        if tac2_target is not None and "tac2" in out:
            tac2_smooth = tac2_target * 0.99 + 0.005
            loss_tac2 = F.binary_cross_entropy_with_logits(out["tac2"].float(), tac2_smooth)
            total = total + 0.15 * loss_tac2

        if "hl_val" in out and hl_gauss_weight > 0.0:
            with torch.no_grad():
                q_tgt = (wdl_target[:, 0] - wdl_target[:, 2]).clamp(-1.0, 1.0).unsqueeze(-1)
                e = hl_edges if hl_edges is not None else torch.linspace(
                    -1.0, 1.0, 32, device=q_tgt.device, dtype=torch.float32
                )
                sigma = 0.75 * (2.0 / 31.0)
                cdf = 0.5 * (1.0 + torch.erf((e.unsqueeze(0) - q_tgt) / (math.sqrt(2.0) * sigma)))
                p = (cdf[:, 1:] - cdf[:, :-1]).clamp_min(1e-7)
                p = p / p.sum(dim=-1, keepdim=True)
            loss_hl = -(p * F.log_softmax(out["hl_val"].float(), dim=-1)).sum(dim=-1).mean()
            total = total + hl_gauss_weight * loss_hl

        if "opt_pol" in out and opt_pol_weight > 0.0:
            with torch.no_grad():
                p_wdl = F.softmax(out["wdl"].float(), dim=-1)
                z_stm = wdl_target[:, 0] - wdl_target[:, 2]
                q_net_stm = p_wdl[:, 0] - p_wdl[:, 2]
                opt_mask = ((z_stm - q_net_stm) > opt_pol_thresh).float() * has_policy.float()
            opt_log_p = F.log_softmax(out["opt_pol"].float(), dim=-1)
            opt_ce = -(pol_prob * opt_log_p.gather(1, pol_idx)).sum(dim=-1)
            loss_opt_pol = (opt_ce * opt_mask).sum() / opt_mask.sum().clamp_min(1.0)
            total = total + opt_pol_weight * loss_opt_pol

    return total, torch.stack([
        total.detach(), loss_pol.detach(), loss_wdl.detach(), loss_mlh.detach(),
        loss_qaux.detach(), loss_fut.detach(), loss_cq.detach(), loss_tac.detach(),
    ])


def compute_cooldown_lr_scale(frac: float, cd_start: float, lr_sched: str = "cosine") -> float:
    """WSD cooldown LR multiplier after cd_start: cosine or 1 - sqrt (Hagele et al., NeurIPS 2024)."""
    if frac < cd_start:
        return 1.0
    cd = min(1.0, max(0.0, (frac - cd_start) / max(1e-6, 1.0 - cd_start)))
    if lr_sched == "sqrt":
        return 0.05 + 0.95 * (1.0 - math.sqrt(cd))
    return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * cd))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=str, required=True)
    ap.add_argument("--duration", type=float, default=3600.0, help="Strict wall-clock seconds")
    ap.add_argument("--arch", type=str, default="hybrid_6c2a_128")
    ap.add_argument("--in-c", type=int, default=34, choices=[34, 53])
    ap.add_argument("--tac-aux", action="store_true", help="Predict 16 rules-only tactical planes as aux head (0ms eval cost)")
    ap.add_argument("--opp-aux", action="store_true", help="Predict opponent reply move on ply t+1 as aux head (0ms eval cost)")
    ap.add_argument("--err-head", action="store_true", help="Train self-supervised value error head eval.e for uncertainty_weighting + F4b")
    ap.add_argument("--st-val-aux", action="store_true", help="Train KataGo +10-ply short-term tactical WDL aux head (0ms eval cost)")
    ap.add_argument("--st-val-weight", type=float, default=0.50, help="Base loss weight for st_val aux head (default 0.50)")
    ap.add_argument("--st-val-cd-min", type=float, default=-1.0, help="If >=0, linearly decay st_val weight to this min during cooldown (<0=constant legacy)")
    ap.add_argument("--pv2-aux", action="store_true", help="Predict own +2-ply continuation move as aux head (0ms eval cost, default OFF)")
    ap.add_argument("--pv2-weight", type=float, default=0.15, help="Loss weight for +2-ply own-continuation move aux head")
    ap.add_argument("--opp3-aux", action="store_true", help="Predict opponent +3-ply counter-reply move as aux head (0ms eval cost, default OFF)")
    ap.add_argument("--opp3-weight", type=float, default=0.15, help="Loss weight for +3-ply opponent counter-reply move aux head")
    ap.add_argument("--st4-val-aux", action="store_true", help="Train +4-ply tactical WDL aux head (0ms eval cost, default OFF)")
    ap.add_argument("--st4-val-weight", type=float, default=0.35, help="Loss weight for +4-ply tactical WDL aux head")
    ap.add_argument("--st20-val-aux", action="store_true", help="Train +20-ply strategic WDL aux head (0ms eval cost, default OFF)")
    ap.add_argument("--st20-val-weight", type=float, default=0.35, help="Loss weight for +20-ply strategic WDL aux head")
    ap.add_argument("--fut2-aux", action="store_true", help="Predict board occupancy +2 plies ahead as aux head (0ms eval cost)")
    ap.add_argument("--tac2-aux", action="store_true", help="Predict 6 pure-rules multi-attack/hanging planes as aux head (0ms eval cost)")
    ap.add_argument("--hl-gauss", action="store_true", help="Train 31-bin HL-Gauss categorical value aux head (0ms eval cost, default OFF)")
    ap.add_argument("--hl-gauss-weight", type=float, default=0.40, help="Loss weight for 31-bin HL-Gauss value aux head")
    ap.add_argument("--opt-pol-aux", action="store_true", help="Train KataGo/Lc0 optimistic policy aux head (0ms eval cost, default OFF)")
    ap.add_argument("--opt-pol-weight", type=float, default=0.25, help="Loss weight for optimistic policy aux head")
    ap.add_argument("--opt-pol-thresh", type=float, default=0.15, help="Advantage threshold (z - Q_net) for optimistic policy aux head")
    ap.add_argument("--global-stem", action="store_true", help="Enable Lc0 BT3/BT4 global-context board embedding stem (default OFF)")
    ap.add_argument("--unrect-conv", action="store_true", help="Unrectified conv residual highway in GlobalPoolSEResBlock (default OFF)")
    ap.add_argument("--x0-skips", action="store_true", help="Enable modded-nanogpt x0/U-Net conv skips + ResFormer value residual (default OFF)")
    ap.add_argument("--val-res", action="store_true", help="Enable isolated ResFormer v0->v1..vK value residual across attention layers only (default OFF)")
    ap.add_argument("--relu2-ffn", action="store_true", help="Replace SwiGLU with iso-parameter ReLU^2 MLP in ChessAttnBlock (default OFF)")
    ap.add_argument("--pol-softcap", type=float, default=0.0, help="Policy logit softcap (0.0=OFF, e.g. 15.0)")
    ap.add_argument("--play-noise", type=float, default=1.0, help="Gumbel play-noise weight after temp_plies (1.0=standard, 0.2=clean GM play)")
    ap.add_argument("--fp16-infer", action="store_true", help="Use FP16 for self-play inference shadow model")
    ap.add_argument("--fp8-infer", action="store_true", help="Use Blackwell FP8 (torch._scaled_mm) for self-play inference Linear layers")
    ap.add_argument("--int8-infer", action="store_true", help="Use fused Triton W8A8 INT8 for attention Linear layers in self-play inference (CUDA-Graph safe)")
    ap.add_argument("--int8-keep-w3", action="store_true", help="Keep FFN w3 in BF16 when --int8-infer is set")
    ap.add_argument("--max-autotune", action="store_true", help="Use Conv-BN fusion + max-autotune compilation for self-play inference")
    ap.add_argument("--inductor-tune", action="store_true", help="Enable Inductor aggressive_fusion + coordinate_descent_tuning for 4h+ runs (default OFF)")
    ap.add_argument("--no-sp-cudagraph", action="store_true", help="Disable raw dual-slot torch.cuda.CUDAGraph() in self-play inference (fallback to legacy torch.compile)")
    ap.add_argument("--grow-arch", type=str, default="", help="Comma-separated target arch(s) for exact Net2WiderNet mid-run width growth (e.g. hybrid_6c2a_160)")
    ap.add_argument("--grow-frac", type=str, default="0.33", help="Comma-separated wall-time fractions to trigger each --grow-arch stage")
    ap.add_argument("--grow-lr-scale", type=float, default=0.90, help="LR multiplier applied per growth stage")
    ap.add_argument("--grow-init-std", type=float, default=0.02, help="Init std for newly added Net2WiderNet channels")
    ap.add_argument("--grad-clip", type=float, default=2.0, help="Max global grad norm")
    ap.add_argument("--cd-start", type=float, default=0.0, help="Cosine LR cooldown start fraction (0=auto: 0.78 for v6 else 0.75)")
    ap.add_argument("--lr-sched", type=str, default="cosine", choices=["cosine", "sqrt"], help="WSD cooldown schedule after cd_start (default: cosine)")
    ap.add_argument("--mode", type=int, default=1, help="0=PUCT+PCR, 1=Gumbel")
    ap.add_argument("--num-games", type=int, default=1536, help="Total concurrent games across 2 ping-pong banks")
    ap.add_argument("--sp-infer-batch", type=int, default=0, help="Max self-play inference batch per bank (0=G_bank; <G_bank enables bank over-provisioning)")
    ap.add_argument("--sp-interleave", action="store_true", help="Interleave 4 self-play half-waves per burst and skip per-burst CUDA sync (default OFF)")
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--n-fast", type=int, default=24)
    ap.add_argument("--n-full", type=int, default=24)
    ap.add_argument("--p-full", type=float, default=1.0)
    ap.add_argument("--gumbel-m", type=int, default=12)
    ap.add_argument("--gumbel-c-visit", type=float, default=50.0, help="Gumbel c_visit constant")
    ap.add_argument("--gumbel-c-scale", type=float, default=0.50, help="Gumbel sigma scale (0.5 matches Danihelka [0,1] for q in [-1,1])")
    ap.add_argument("--gumbel-backweight", action="store_true", help="Allocate 15%/20%/25%/40% halving budget across Gumbel stages")
    ap.add_argument("--gumbel-tau", type=float, default=1.0, help="Gumbel regularized policy temperature (default 1.0=exact)")
    ap.add_argument("--gumbel-fresh-max-n", action="store_true", help="Count fresh root visits since init_gumbel_root for halving & max_n (default OFF)")
    ap.add_argument("--deblunder-visit-gate", action="store_true", help="Compute ApplyDeblunder best_q only over children with n >= max(3, max_n/4) or best_n_ci")
    ap.add_argument("--soft-min-n", type=int, default=1, help="Min child visits to include in soft_wdl softmax (fallback to all visited if none qualify)")
    ap.add_argument("--soft-beta", type=float, default=3.0, help="Post-hoc SoftTarget softmax temperature beta")
    ap.add_argument("--q-blend-swing-thresh", type=float, default=0.0, help="If >0 and |z_wl - soft_wl| > thresh, override q_blend to --q-blend-swing-val")
    ap.add_argument("--q-blend-swing-val", type=float, default=0.10, help="Override q_blend value on tactical swings")
    ap.add_argument("--q-blend-asym-thresh", type=float, default=0.0, help="Asymmetric loss-direction Q/Z blend: if >0 and (soft_wl - z_wl) > thresh, override q_blend to --q-blend-asym-val")
    ap.add_argument("--q-blend-asym-val", type=float, default=0.10, help="Override q_blend value on asymmetric loss-direction surprises")
    ap.add_argument("--sp-cpuct", type=float, default=1.50, help="Self-play internal PUCT c_puct")
    ap.add_argument("--sp-resign-frac", type=float, default=0.0, help="Wall-time frac to enable calibrated resign (0=disabled)")
    ap.add_argument("--sp-resign-thresh", type=float, default=0.95, help="Resign |Q| threshold when enabled")
    ap.add_argument("--sp-resign-disable-p", type=float, default=0.20, help="Fraction of games with resign disabled for calibration")
    ap.add_argument("--q-blend", type=float, default=0.38)
    ap.add_argument("--q-blend-late", type=float, default=0.0, help="If >0, override curriculum q_blend during cooldown (frac>=cd_start)")
    ap.add_argument("--val-stride", type=int, default=0, help="Strided value-only subsampling K>1 (1/K plies train loss_wdl; 100% train policy/aux)")
    ap.add_argument("--val-game-norm", type=float, default=0.0, help="Game-length normalized value weight C>0: w=min(1, C/T) on loss_wdl only")
    ap.add_argument("--val-info-weight", action="store_true", help="Downweight flat/decided plies (0.25x) vs swing/capture plies in loss_wdl only")
    ap.add_argument("--sp-draw-adj-d", type=float, default=0.0, help="Calibrated self-play draw adj D_prob threshold (0=OFF, e.g. 0.90)")
    ap.add_argument("--sp-draw-adj-q", type=float, default=0.05, help="Max |Q| for self-play draw adj (default 0.05)")
    ap.add_argument("--sp-draw-adj-plies", type=int, default=10, help="Consecutive plies for self-play draw adj")
    ap.add_argument("--sp-draw-adj-min-ply", type=int, default=70, help="Min ply before self-play draw adj triggers")
    ap.add_argument("--sp-draw-adj-frac", type=float, default=0.0, help="Wall-time frac to activate --sp-draw-adj-d (0.0=from start, e.g. 0.72=cooldown-only)")
    ap.add_argument("--lr-val", type=float, default=0.0, help="Optional decoupled AdamW LR for val_proj/val_fc/wdl_head (0=use --lr-adam)")
    ap.add_argument("--val-dropout", type=float, default=0.0, help="Optional training-only dropout on val_fc activations (0=OFF, 0% infer cost)")
    ap.add_argument("--val-dropout-cd", type=float, default=-1.0, help="Optional cooldown val_dropout override at frac>=cd_start (-1=keep --val-dropout; 0.0=sharpen Q in cooldown)")
    ap.add_argument("--shared-smol-d", type=int, default=0, help="Lc0 BT4-style ultra-lean shared-weight-gen Smolgen bottleneck dim (0=OFF, e.g. 32)")
    ap.add_argument("--val-glob", action="store_true", help="Add global [mean,rms] residual branch to value head (default OFF, zero-init)")
    ap.add_argument("--pol-weight", type=float, default=1.0, help="Policy loss multiplier")
    ap.add_argument("--wdl-weight", type=float, default=1.5)
    ap.add_argument("--fork-p", type=float, default=0.0, help="Prob of starting a new game forked from a recent sharp self-play position")
    ap.add_argument("--alt-fork-p", type=float, default=0.0, help="Fraction of forked games using counterfactual 2nd-best move positions")
    ap.add_argument("--fork-start", type=float, default=0.10, help="Wall-time frac to activate --fork-p")
    ap.add_argument("--fork-end", type=float, default=1.0, help="Wall-time frac to anneal --fork-p back to 0 (e.g. 0.72 for on-policy cooldown)")
    ap.add_argument("--reeval-frac", type=float, default=0.0, help="Fraction of slots doing pure deep root re-evaluation (no rollout)")
    ap.add_argument("--reeval-start", type=float, default=0.20, help="Wall-time frac to activate --reeval-frac")
    ap.add_argument("--reeval-sims", type=int, default=96, help="Gumbel playouts per deep root re-evaluation")
    ap.add_argument("--reeval-q-blend", type=float, default=0.55, help="Blend weight of fresh deep root SoftTarget Q vs original game z")
    ap.add_argument("--td-lambda", type=float, default=0.90, help="TD(lambda) decay (1.0=pure MC)")
    ap.add_argument("--surprise-weight", type=float, default=0.0, help="KataGo policy surprise weight alpha")
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--bs-early", type=int, default=0, help="Optional smaller early bootstrap batch size for frac < --bs-early-frac (0=OFF)")
    ap.add_argument("--bs-early-frac", type=float, default=0.0, help="Fraction of run to use --bs-early before switching to --batch-size")
    ap.add_argument("--lr-early-mult", type=float, default=1.0, help="Optional early LR surge multiplier decaying smoothly to 1.0 over --lr-early-frac (1.0=OFF)")
    ap.add_argument("--lr-early-frac", type=float, default=0.0, help="Fraction of run over which --lr-early-mult decays to 1.0")
    ap.add_argument("--sample-reuse", type=float, default=3.0)
    ap.add_argument("--sample-reuse-late", type=float, default=0.0, help="Optional late-run sample_reuse after --reuse-late-frac")
    ap.add_argument("--sample-reuse-cd", type=float, default=0.0, help="Optional cooldown sample_reuse after cd_start (0=keep late reuse)")
    ap.add_argument("--reuse-late-frac", type=float, default=0.36)
    ap.add_argument("--replay-cap", type=int, default=1_500_000)
    ap.add_argument("--replay-recency-pow", type=float, default=1.0, help="Replay offset sampling power (1.0=uniform, >1.0 weights recent samples higher)")
    ap.add_argument("--window-scale", type=float, default=12.0, help="KataGo growing window coefficient")
    ap.add_argument("--opt", type=str, default="muon", choices=["muon", "adamw"])
    ap.add_argument("--lr-muon", type=float, default=0.015)
    ap.add_argument("--wd-muon", type=float, default=0.004, help="Decoupled weight decay on Muon trunk matrices (prevents weight explosion without over-regularizing)")
    ap.add_argument("--val-fc-muon", action="store_true", help="Optimize val_fc.weight with Muon instead of AdamW (default OFF)")
    ap.add_argument("--cwd", action="store_true", help="Enable Cautious Weight Decay in MuonAdamW (default OFF)")
    ap.add_argument("--polar-express", action="store_true", help="Use 5-step Polar Express minimax orthogonalization in MuonAdamW (default OFF)")
    ap.add_argument("--normuon", action="store_true", help="Enable NorMuon row-wise neuron normalization in MuonAdamW (default OFF)")
    ap.add_argument("--muon-moonlight-scale", action="store_true", help="Use Moonlight RMS-matched aspect scaling sqrt(max(r,c)/160) in MuonAdamW (default OFF)")
    ap.add_argument("--muon-mom-warmup", type=int, default=0, help="Warm Muon momentum 0.85->0.95 over N steps from start & post-growth (0=OFF)")
    ap.add_argument("--lr-adam", type=float, default=1.5e-3)
    ap.add_argument("--wd-adam", type=float, default=1e-4, help="Decoupled weight decay for AdamW parameter groups")
    ap.add_argument("--val-wd", type=float, default=0.0, help="Decoupled AdamW weight decay specifically for val_proj/val_fc (0.0=use --wd-adam)")
    ap.add_argument("--rel-bias-wd", type=float, default=0.0, help="Decoupled AdamW weight decay specifically for attns.*.rel_bias (0.0=legacy nodecay)")
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--ema-decay-cd", type=float, default=0.0, help="EMA decay during cooldown (0.0=keep --ema-decay; >0 ramps SWA decay during cooldown)")
    ap.add_argument("--tail-swa-frac", type=float, default=0.0, help="If >0 (e.g. 0.88), reset EMA once at this frac and compute exact arithmetic mean over final tail")
    ap.add_argument("--no-swa-reset", action="store_true")
    ap.add_argument("--no-aux", action="store_true")
    ap.add_argument("--no-curriculum", action="store_true")
    ap.add_argument("--dynamic-sims", action="store_true")
    ap.add_argument("--schedule", type=str, default="v4", choices=["v1", "v2", "v3", "v4", "v5", "v6", "v7", "v7_nomid", "v7_n96", "v7_fresh", "v8", "v9", "v10_pcr", "v11_deep", "v12_2h", "v13_2h", "v14_2h", "v15_pcr", "v16_1h", "v17_15m", "v18_15m", "v17_30m", "v17_1h", "v17_1h_fb", "v18_1h", "v17_2h", "v18_2h", "v18_4h", "v18_4h_n192", "v18_4h_n256", "v18_4h_n256_fb", "v19_4h", "v19_4h_n192", "pcr1"])
    ap.add_argument("--resume-ckpt", type=str, default="", help="Checkpoint path to fork a continuation run from (loads model+EMA weights)")
    ap.add_argument("--resume-start-frac", type=float, default=0.0, help="Starting schedule fraction when resuming from --resume-ckpt (maps [0,duration] -> [start_frac,1.0])")
    ap.add_argument("--fens", type=str, default="curations/positions_v2.fen")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save-every", type=float, default=900.0)
    args = ap.parse_args()

    t_start = time.perf_counter()
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.inductor_tune:
        import torch._inductor.config as _icfg
        _icfg.aggressive_fusion = True
        _icfg.coordinate_descent_tuning = True
        print("[INDUCTOR] Enabled aggressive_fusion + coordinate_descent_tuning", flush=True)

    # 1. Build models (with optional --resume-ckpt continuation support)
    resume_ckpt = None
    if args.resume_ckpt:
        resume_ckpt = torch.load(args.resume_ckpt, map_location="cuda", weights_only=False)
        ckpt_args = resume_ckpt.get("args", {})
        ckpt_arch = ckpt_args.get("arch", "")
        if ckpt_arch and ckpt_arch != args.arch:
            print(f"[RESUME] Adopting checkpoint arch={ckpt_arch} (was {args.arch})", flush=True)
            args.arch = ckpt_arch
        ckpt_gstem = bool(resume_ckpt.get("global_stem", ckpt_args.get("global_stem", False)))
        if ckpt_gstem and not args.global_stem:
            print("[RESUME] Adopting checkpoint global_stem=True", flush=True)
            args.global_stem = True
        ckpt_x0 = bool(resume_ckpt.get("x0_skips", ckpt_args.get("x0_skips", False)))
        if ckpt_x0 and not args.x0_skips:
            print("[RESUME] Adopting checkpoint x0_skips=True", flush=True)
            args.x0_skips = True
        ckpt_vr = bool(resume_ckpt.get("val_res", ckpt_args.get("val_res", False)))
        if ckpt_vr and not args.val_res:
            print("[RESUME] Adopting checkpoint val_res=True", flush=True)
            args.val_res = True
        ckpt_relu2 = bool(resume_ckpt.get("relu2_ffn", ckpt_args.get("relu2_ffn", False)))
        if ckpt_relu2 and not args.relu2_ffn:
            print("[RESUME] Adopting checkpoint relu2_ffn=True", flush=True)
            args.relu2_ffn = True
        ckpt_softcap = float(resume_ckpt.get("pol_softcap", ckpt_args.get("pol_softcap", 0.0)))
        if ckpt_softcap > 0.0 and args.pol_softcap == 0.0:
            print(f"[RESUME] Adopting checkpoint pol_softcap={ckpt_softcap}", flush=True)
            args.pol_softcap = ckpt_softcap
        ckpt_unrect = bool(resume_ckpt.get("unrect_conv", ckpt_args.get("unrect_conv", False)))
        if ckpt_unrect and not args.unrect_conv:
            print("[RESUME] Adopting checkpoint unrect_conv=True", flush=True)
            args.unrect_conv = True
        ckpt_smol_d = int(resume_ckpt.get("shared_smol_d", ckpt_args.get("shared_smol_d", 0)))
        if ckpt_smol_d > 0 and args.shared_smol_d == 0:
            print(f"[RESUME] Adopting checkpoint shared_smol_d={ckpt_smol_d}", flush=True)
            args.shared_smol_d = ckpt_smol_d
        ckpt_vglob = bool(resume_ckpt.get("val_glob", ckpt_args.get("val_glob", False)))
        if ckpt_vglob and not args.val_glob:
            print("[RESUME] Adopting checkpoint val_glob=True", flush=True)
            args.val_glob = True
    (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    is_nhwc = args.arch.startswith("hybrid")
    model = build_model(args.arch, in_c=args.in_c, use_tac_aux=args.tac_aux, use_opp_aux=args.opp_aux,
                        use_err_head=args.err_head, use_st_val=args.st_val_aux,
                        use_fut2_aux=args.fut2_aux, use_tac2_aux=args.tac2_aux,
                        use_hl_gauss=args.hl_gauss, global_stem=args.global_stem,
                        x0_skips=args.x0_skips, val_res=args.val_res, relu2_ffn=args.relu2_ffn,
                        pol_softcap=args.pol_softcap, unrect_conv=args.unrect_conv,
                        use_opt_pol_aux=args.opt_pol_aux, use_pv2_aux=args.pv2_aux,
                        use_opp3_aux=args.opp3_aux, use_st4_val=args.st4_val_aux,
                        use_st20_val=args.st20_val_aux, val_dropout=args.val_dropout,
                        shared_smol_d=args.shared_smol_d, val_glob=args.val_glob).cuda()
    if is_nhwc:
        model = model.to(memory_format=torch.channels_last)
    ema_model = copy.deepcopy(model).eval()

    if resume_ckpt is not None:
        def _load_state_flex(mod: nn.Module, sd: dict, tag: str) -> None:
            try:
                mod.load_state_dict(sd, strict=True)
            except RuntimeError:
                res = mod.load_state_dict(sd, strict=False)
                print(
                    f"[RESUME] {tag} loaded with strict=False (missing={len(res.missing_keys)}, unexpected={len(res.unexpected_keys)})",
                    flush=True,
                )
        _load_state_flex(model, resume_ckpt["model"], "model")
        _load_state_flex(ema_model, resume_ckpt.get("ema", resume_ckpt["model"]), "ema")
        print(
            f"[RESUME] Loaded {args.resume_ckpt} (ckpt_steps={resume_ckpt.get('steps', 0)}, start_frac={args.resume_start_frac:.3f})",
            flush=True,
        )
        del resume_ckpt

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[INIT] arch={args.arch} in_c={args.in_c} tac_aux={args.tac_aux} params={n_params/1e6:.2f}M "
          f"mode={'Gumbel' if args.mode else 'PUCT'} opt={args.opt} dur={args.duration:.0f}s "
          f"games={args.num_games} (2x{args.num_games//2}) td_lam={args.td_lambda} reuse={args.sample_reuse} sched={args.schedule}",
          flush=True)

    infer_dtype = torch.float16 if (args.fp16_infer and not args.fp8_infer) else torch.bfloat16
    unpacker = BitboardUnpacker(in_c=args.in_c).cuda()

    class FusedInfer(nn.Module):
        def __init__(self, unp, core, nhwc, dt):
            super().__init__()
            self.unp = unp
            self.core = core
            self.nhwc = nhwc
            self.dt = dt
            self.register_buffer("arange_legal", torch.arange(MAX_LEGAL, dtype=torch.int64).unsqueeze(0))

        def forward(self, b_u8, leg_u16, leg_cnt_u16):
            x = self.unp(b_u8, dtype=self.dt)
            if self.nhwc:
                x = x.to(memory_format=torch.channels_last)
            pol_1858, wdl_logits, _ = self.core.forward_infer(x)
            li = leg_u16.to(torch.int64)
            lc = leg_cnt_u16.to(torch.int64).unsqueeze(1)
            leg_logits = pol_1858.float().gather(1, li)
            leg_logits = leg_logits.masked_fill(self.arange_legal >= lc, -1e9)
            leg_probs = F.softmax(leg_logits, dim=-1)
            wdl_probs = F.softmax(wdl_logits.float(), dim=-1)
            return leg_probs, wdl_probs

    def build_runtime(cur_model: nn.Module, cur_ema: nn.Module, lr_mult: float = 1.0):
        im = copy.deepcopy(cur_model).to(infer_dtype).eval()
        if is_nhwc:
            im = im.to(memory_format=torch.channels_last)
        fused_syncer = None
        if args.fp8_infer:
            n_fp8 = convert_to_fp8_infer(im, out_dtype=infer_dtype)
            print(f"[FP8] Converted {n_fp8} trunk Linear layers to Blackwell FP8 (_scaled_mm)", flush=True)
        else:
            if args.int8_infer:
                n_i8 = convert_to_int8_infer(im, quantize_w3=(not args.int8_keep_w3))
                print(f"[INT8] Converted {n_i8} attention Linear layers to Triton W8A8 INT8 (w3_q={not args.int8_keep_w3})", flush=True)
            if args.max_autotune or (not args.no_sp_cudagraph) or args.int8_infer:
                fused_syncer = FusedInferSyncer(im, cur_model, is_nhwc)
                print(f"[FUSE] Fused {len(fused_syncer.fused_pairs)} Conv+BN pairs (+{len(fused_syncer.int8_pairs)} INT8) for self-play infer", flush=True)
        eu = FastEmaUpdater(cur_ema, cur_model)
        tc = torch.compile(cur_model.forward_train)
        fim = FusedInfer(unpacker, im, is_nhwc, infer_dtype).cuda().eval()
        if args.int8_infer:
            ic = torch.compile(fim, mode="default")
        elif not args.no_sp_cudagraph:
            ic = torch.compile(fim, mode="max-autotune-no-cudagraphs")
        else:
            ic = torch.compile(fim, mode=("max-autotune" if args.max_autotune else "reduce-overhead"))
        if args.opt == "muon":
            o = MuonAdamW(
                cur_model,
                lr_muon=args.lr_muon * lr_mult,
                lr_adam=args.lr_adam * lr_mult,
                lr_val=args.lr_val * lr_mult,
                weight_decay=args.wd_adam,
                weight_decay_muon=args.wd_muon,
                weight_decay_val=args.val_wd,
                weight_decay_rel_bias=args.rel_bias_wd,
                cautious_wd=args.cwd,
                val_fc_muon=args.val_fc_muon,
                polar_express=args.polar_express,
                normuon=args.normuon,
                moonlight_scale=args.muon_moonlight_scale,
            )
        else:
            if args.val_wd > 0.0:
                val_p, other_p = [], []
                for n, p in cur_model.named_parameters():
                    if not p.requires_grad:
                        continue
                    if p.ndim >= 2 and "norm" not in n and "bias" not in n and ("val_proj" in n or "val_fc" in n or "val_q" in n):
                        val_p.append(p)
                    else:
                        other_p.append(p)
                o = torch.optim.AdamW(
                    [
                        {"params": other_p, "weight_decay": args.wd_adam},
                        {"params": val_p, "weight_decay": args.val_wd},
                    ],
                    lr=args.lr_adam * lr_mult,
                    betas=(0.9, 0.98),
                    fused=True,
                )
            else:
                o = torch.optim.AdamW(
                    cur_model.parameters(),
                    lr=args.lr_adam * lr_mult,
                    betas=(0.9, 0.98),
                    weight_decay=args.wd_adam,
                    fused=True,
                )
        return im, fused_syncer, eu, tc, fim, ic, o

    grow_stages = []
    if args.grow_arch.strip():
        g_archs = [a.strip() for a in args.grow_arch.split(",") if a.strip()]
        g_fracs = [float(f.strip()) for f in args.grow_frac.split(",") if f.strip()]
        assert len(g_archs) == len(g_fracs), f"--grow-arch ({len(g_archs)}) and --grow-frac ({len(g_fracs)}) must match"
        grow_stages = list(zip(g_fracs, g_archs))
        print(f"[GROW] Scheduled exact Net2WiderNet stages: {grow_stages} (lr_scale={args.grow_lr_scale}, std={args.grow_init_std})", flush=True)
    next_grow_idx = 0
    grow_lr_mult = 1.0
    if args.resume_ckpt and args.resume_start_frac > 0.0:
        while next_grow_idx < len(grow_stages) and grow_stages[next_grow_idx][0] <= args.resume_start_frac:
            grow_lr_mult *= args.grow_lr_scale
            next_grow_idx += 1
        if next_grow_idx > 0:
            print(
                f"[RESUME] Skipped {next_grow_idx} pre-growth stage(s) <= {args.resume_start_frac:.3f} (grow_lr_mult={grow_lr_mult:.3f})",
                flush=True,
            )
    grow_step_start = -10000

    infer_model, infer_syncer, ema_updater, train_compiled, fused_infer_mod, infer_compiled, opt = build_runtime(
        model, ema_model, lr_mult=grow_lr_mult
    )

    def set_lr(scale: float):
        if args.opt == "muon":
            opt.set_lr_scale(scale)
        else:
            for pg in opt.param_groups:
                pg["lr"] = args.lr_adam * grow_lr_mult * scale

    # Auto-decompress .fen.gz if plain .fen is not yet extracted
    if args.fens:
        fen_p = Path(args.fens)
        if not fen_p.exists() and Path(str(fen_p) + ".gz").exists():
            gz_p = Path(str(fen_p) + ".gz")
            print(f"[FENS] Decompressing {gz_p} -> {fen_p}...", flush=True)
            with gzip.open(gz_p, "rb") as f_in, open(fen_p, "wb") as f_out:
                shutil.copyfileobj(f_in, f_out)
        elif fen_p.suffix == ".gz" and fen_p.exists():
            plain_p = fen_p.with_suffix("")
            if not plain_p.exists():
                print(f"[FENS] Decompressing {fen_p} -> {plain_p}...", flush=True)
                with gzip.open(fen_p, "rb") as f_in, open(plain_p, "wb") as f_out:
                    shutil.copyfileobj(f_in, f_out)
            args.fens = str(plain_p)

    # 2. Init 2-Bank Ping-Pong C++ Self-Play Engines
    lib = load_lib()
    G_bank = max(64, args.num_games // 2)
    B_graph = min(G_bank, args.sp_infer_batch) if args.sp_infer_batch > 0 else G_bank
    engs = []
    init_frac = min(1.0, max(0.0, args.resume_start_frac))
    cd_start_init = args.cd_start if args.cd_start > 0.0 else (0.78 if args.schedule == "v6" else 0.75)
    def _stage_with_overrides(f: float):
        st_t = get_curriculum_stage(f, args)
        if args.q_blend_late > 0.0 and f >= cd_start_init:
            st_l = list(st_t)
            st_l[6] = float(args.q_blend_late)
            return tuple(st_l)
        return st_t
    cur_stage = _stage_with_overrides(init_frac)
    for b_idx in range(2):
        sp_cfg = SelfPlayConfig(
            mode=args.mode,
            n_fast=args.n_fast,
            n_full=args.n_full,
            p_full=args.p_full,
            cpuct=args.sp_cpuct,
            cpuct_root=max(1.80, args.sp_cpuct),
            fpu_red=0.25,
            fpu_red_root=0.10,
            dir_alpha=0.30,
            dir_eps=0.25,
            forced_k=2.0,
            p6_blunder_tau=0.15,
            gumbel_m=args.gumbel_m,
            gumbel_c_visit=args.gumbel_c_visit,
            gumbel_c_scale=args.gumbel_c_scale,
            soft_beta=args.soft_beta,
            deblunder_tau=0.18,
            q_blend=args.q_blend,
            td_lambda=args.td_lambda,
            temp_open=1.0,
            temp_plies=14,
            temp_late=args.play_noise if args.mode == 1 else 0.15,
            resign_thresh=2.0,
            resign_plies=5,
            resign_disable_p=args.sp_resign_disable_p,
            max_plies=140,
            detect_mate_in_1=1,
            tree_reuse=1,
            compute_leaf_tac=1 if args.in_c == 53 else 0,
            num_threads=args.threads,
            seed=args.seed + b_idx * 1_000_003,
            deblunder_visit_gate=1 if args.deblunder_visit_gate else 0,
            soft_min_n=max(1, args.soft_min_n),
            q_blend_swing_thresh=(-args.q_blend_asym_thresh if args.q_blend_asym_thresh > 0.0 else args.q_blend_swing_thresh),
            q_blend_swing_val=(args.q_blend_asym_val if args.q_blend_asym_thresh > 0.0 else args.q_blend_swing_val),
            gumbel_backweight=1 if args.gumbel_backweight else 0,
            gumbel_tau=args.gumbel_tau,
            gumbel_fresh_max_n=1 if args.gumbel_fresh_max_n else 0,
        )
        e = lib.sp_create(G_bank, ctypes.byref(sp_cfg))
        if args.sp_infer_batch > 0:
            lib.sp_set_max_batch(e, B_graph)
        if args.val_stride > 1 or args.val_game_norm > 0.0 or args.val_info_weight:
            lib.sp_set_val_weighting(e, args.val_stride, args.val_game_norm, 1 if args.val_info_weight else 0)
        if args.sp_draw_adj_d > 0.0 and args.sp_draw_adj_frac <= init_frac:
            lib.sp_set_draw_adj(e, args.sp_draw_adj_d, args.sp_draw_adj_q, args.sp_draw_adj_plies, args.sp_draw_adj_min_ply)
        if args.fens and Path(args.fens).exists():
            counts = (ctypes.c_int * 3)()
            lib.sp_load_fens(e, args.fens.encode(), counts)
            if b_idx == 0:
                print(f"[FENS] loaded end={counts[0]} mid={counts[1]} open={counts[2]}", flush=True)
        lib.sp_set_curriculum(e, *cur_stage)
        lib.sp_reset_all_games(e)
        engs.append(e)

    # 3. Pre-allocate 2-slot ping-pong pinned host & GPU wave buffers + dedicated CUDA stream
    sp_stream = torch.cuda.Stream()
    sp_events = [torch.cuda.Event(), torch.cuda.Event()]
    h_boards = [torch.zeros((B_graph, PACKED_BYTES), dtype=torch.uint8, pin_memory=True) for _ in range(2)]
    h_legal_idx = [torch.zeros((B_graph, MAX_LEGAL), dtype=torch.uint16, pin_memory=True) for _ in range(2)]
    h_legal_cnt = [torch.ones((B_graph,), dtype=torch.uint16, pin_memory=True) for _ in range(2)]
    h_game_ids = [torch.zeros((B_graph,), dtype=torch.int32, pin_memory=True) for _ in range(2)]
    h_legal_probs = [torch.empty((B_graph, MAX_LEGAL), dtype=torch.float32, pin_memory=True) for _ in range(2)]
    h_wdl = [torch.empty((B_graph, 3), dtype=torch.float32, pin_memory=True) for _ in range(2)]

    h_boards_ptr = [t.data_ptr() for t in h_boards]
    h_legal_idx_ptr = [t.data_ptr() for t in h_legal_idx]
    h_legal_cnt_ptr = [t.data_ptr() for t in h_legal_cnt]
    h_game_ids_ptr = [t.data_ptr() for t in h_game_ids]
    h_legal_probs_ptr = [t.data_ptr() for t in h_legal_probs]
    h_wdl_ptr = [t.data_ptr() for t in h_wdl]
    sp_select_fn = lib.sp_step_select
    sp_backprop_fn = lib.sp_step_backprop
    sp_pop_fn = lib.sp_pop_samples

    d_boards = [torch.empty((B_graph, PACKED_BYTES), dtype=torch.uint8, device="cuda") for _ in range(2)]
    d_legal_idx = [torch.empty((B_graph, MAX_LEGAL), dtype=torch.uint16, device="cuda") for _ in range(2)]
    d_legal_cnt = [torch.empty((B_graph,), dtype=torch.uint16, device="cuda") for _ in range(2)]

    pop_cap = 65536
    pop_raw = torch.empty((pop_cap, SAMPLE_BYTES), dtype=torch.uint8, pin_memory=True)
    pop_raw_ptr = pop_raw.data_ptr()
    pop_staged = 0
    pop_flush_min = max(512, args.batch_size // 2)
    replay = GpuReplayBuffer(
        capacity=args.replay_cap,
        min_window=32_768,
        window_scale=args.window_scale,
        use_st_val=args.st_val_aux,
        use_fut2_aux=args.fut2_aux,
        use_tac2_aux=args.tac2_aux,
        use_pv2_aux=args.pv2_aux,
        use_opp3_aux=args.opp3_aux,
        use_st4_val=args.st4_val_aux,
        use_st20_val=args.st20_val_aux,
        use_val_weight=(args.val_stride > 1 or args.val_game_norm > 0.0 or args.val_info_weight),
        recency_pow=args.replay_recency_pow,
    )
    loss_compiled = torch.compile(compute_loss)
    st_val_w_gpu = torch.tensor(args.st_val_weight, device="cuda", dtype=torch.float32)
    last_st_val_w = float(args.st_val_weight)

    sp_graphs = [None, None]

    def capture_sp_graphs():
        nonlocal sp_graphs
        sp_graphs = [None, None]
        torch.cuda.synchronize()
        with torch.cuda.stream(sp_stream), torch.no_grad():
            for s in range(2):
                h_boards[s].zero_()
                h_legal_idx[s].zero_()
                h_legal_cnt[s].fill_(1)
                d_boards[s].zero_()
                d_legal_idx[s].zero_()
                d_legal_cnt[s].fill_(1)
            for _ in range(5):
                _ = infer_compiled(d_boards[0], d_legal_idx[0], d_legal_cnt[0])
            sp_stream.synchronize()
            if not args.no_sp_cudagraph:
                for s in range(2):
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, stream=sp_stream):
                        d_boards[s].copy_(h_boards[s], non_blocking=True)
                        d_legal_idx[s].copy_(h_legal_idx[s], non_blocking=True)
                        d_legal_cnt[s].copy_(h_legal_cnt[s], non_blocking=True)
                        lp, wp = infer_compiled(d_boards[s], d_legal_idx[s], d_legal_cnt[s])
                        h_legal_probs[s].copy_(lp, non_blocking=True)
                        h_wdl[s].copy_(wp, non_blocking=True)
                    sp_graphs[s] = g
                sp_stream.synchronize()

    capture_sp_graphs()
    cg_tag = "Dual-Slot Raw CUDAGraph" if (not args.no_sp_cudagraph) else "torch.compile fallback"
    print(f"[WARMUP] 2-bank async {cg_tag} + VRAM Replay ({args.replay_cap//1000}k) ready at t={time.perf_counter()-t_start:.1f}s", flush=True)

    def launch_sp_gpu(slot: int, B: int):
        g = sp_graphs[slot]
        if g is not None:
            with torch.cuda.stream(sp_stream):
                g.replay()
                sp_events[slot].record(sp_stream)
            return
        with torch.cuda.stream(sp_stream), torch.no_grad():
            d_boards[slot].copy_(h_boards[slot], non_blocking=True)
            d_legal_idx[slot].copy_(h_legal_idx[slot], non_blocking=True)
            d_legal_cnt[slot].copy_(h_legal_cnt[slot], non_blocking=True)
            lp, wp = infer_compiled(d_boards[slot], d_legal_idx[slot], d_legal_cnt[slot])
            h_legal_probs[slot][:B].copy_(lp[:B], non_blocking=True)
            h_wdl[slot][:B].copy_(wp[:B], non_blocking=True)
            sp_events[slot].record(sp_stream)

    grad_steps = 0
    steps_since_reset = 0
    hl_edges = torch.linspace(-1.0, 1.0, 32, device="cuda", dtype=torch.float32) if args.hl_gauss else None
    pending_new_samples = 0.0
    last_log_t = t_start
    last_save_t = t_start
    last_sync_step = 0
    swa_reset_done = args.no_swa_reset
    tail_swa_reset_done = False
    swa_cd_steps = 0
    tr_timing_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
    inflight_slot = -1
    inflight_B = 0
    next_slot = 0
    t_sp_acc = 0.0
    t_tr_acc = 0.0
    t_sel_acc = 0.0
    t_gpuw_acc = 0.0
    t_bp_acc = 0.0
    t_pop_acc = 0.0
    t_sync_acc = 0.0
    loss_acc_gpu = torch.zeros(8, device="cuda", dtype=torch.float32)
    gn_acc_gpu = torch.zeros(2, device="cuda", dtype=torch.float32)  # [sum_grad_norm, clip_count]
    loss_cnt = 0
    cur_lr_s = 1.0
    prev_st = SelfPlayStats()
    prev_steps = 0
    prev_samples = 0
    metrics_log = []

    def drain_sp_pipeline():
        nonlocal inflight_slot, inflight_B, t_gpuw_acc, t_bp_acc, t_sp_acc
        if inflight_slot >= 0:
            td0 = time.perf_counter()
            if inflight_B > 0:
                sp_events[inflight_slot].synchronize()
                t_gpuw_acc += time.perf_counter() - td0
                tb0 = time.perf_counter()
                lib.sp_step_backprop(
                    engs[inflight_slot], inflight_B, h_game_ids[inflight_slot].data_ptr(),
                    h_legal_probs[inflight_slot].data_ptr(), h_wdl[inflight_slot].data_ptr(),
                )
                t_bp_acc += time.perf_counter() - tb0
            inflight_slot = -1
            inflight_B = 0
            t_sp_acc += time.perf_counter() - td0

    def get_combined_stats():
        tot = SelfPlayStats()
        for e in engs:
            s = SelfPlayStats()
            lib.sp_get_stats(e, ctypes.byref(s))
            tot.total_evals += s.total_evals
            tot.total_moves += s.total_moves
            tot.total_games += s.total_games
            tot.games_win += s.games_win
            tot.games_draw += s.games_draw
            tot.games_resign += s.games_resign
            tot.games_maxply += s.games_maxply
            tot.games_mate += s.games_mate
            tot.total_plies += s.total_plies
            tot.full_moves += s.full_moves
            tot.samples_pushed += s.samples_pushed
            tot.samples_dropped += s.samples_dropped
            tot.games_draw_rep += s.games_draw_rep
            tot.games_draw_50 += s.games_draw_50
            tot.games_draw_insuf += s.games_draw_insuf
            tot.games_draw_stale += s.games_draw_stale
            tot.games_fork += s.games_fork
            tot.games_alt_fork += s.games_alt_fork
            tot.resign_cal_trig += s.resign_cal_trig
            tot.resign_cal_false += s.resign_cal_false
            tot.cache_hits += s.cache_hits
            tot.kl_count += s.kl_count
            tot.kl_pi_p_sum += s.kl_pi_p_sum
            tot.q_shift_sum += s.q_shift_sum
            tot.pol_ent_sum += s.pol_ent_sum
        return tot

    try:
        while True:
            now = time.perf_counter()
            elapsed = now - t_start
            if elapsed >= args.duration - 15.0:
                break
            frac = min(1.0, init_frac + (1.0 - init_frac) * (elapsed / args.duration))

            new_stage = _stage_with_overrides(frac)
            if new_stage != cur_stage:
                cur_stage = new_stage
                for e in engs:
                    lib.sp_set_curriculum(e, *cur_stage)

            if args.sp_draw_adj_d > 0.0 and args.sp_draw_adj_frac > init_frac and frac >= args.sp_draw_adj_frac and not getattr(args, "_draw_adj_on", False):
                args._draw_adj_on = True
                for e in engs:
                    lib.sp_set_draw_adj(e, args.sp_draw_adj_d, args.sp_draw_adj_q, args.sp_draw_adj_plies, args.sp_draw_adj_min_ply)
                print(f"[DRAW-ADJ] Enabled d>={args.sp_draw_adj_d:.2f} |Q|<={args.sp_draw_adj_q:.2f} at frac={frac:.3f} (t={elapsed:.1f}s)", flush=True)

            if args.val_dropout_cd >= 0.0 and frac >= cd_start_init and not getattr(args, "_vdrop_cd_set", False):
                args._vdrop_cd_set = True
                if model.val_dropout != args.val_dropout_cd:
                    old_vd = model.val_dropout
                    model.val_dropout = float(args.val_dropout_cd)
                    print(f"[VAL-DROP] Switched val_dropout {old_vd:.2f} -> {model.val_dropout:.2f} at frac={frac:.3f} (t={elapsed:.1f}s)", flush=True)

            eff_fork = args.fork_p if (args.fork_p > 0.0 and args.fork_start <= frac < args.fork_end) else 0.0
            eff_reeval = args.reeval_frac if (args.reeval_frac > 0.0 and frac >= args.reeval_start) else 0.0
            if (eff_fork, eff_reeval) != getattr(args, "_last_re", (0.0, 0.0)):
                args._last_re = (eff_fork, eff_reeval)
                for e in engs:
                    lib.sp_set_reeval(e, eff_fork, eff_reeval, args.reeval_sims, args.reeval_q_blend, args.alt_fork_p)
                print(
                    f"[REEVAL] t={elapsed:.1f}s fork_p={eff_fork:.2f} (alt={args.alt_fork_p:.2f}) "
                    f"reeval_frac={eff_reeval:.2f} (sims={args.reeval_sims}, qb={args.reeval_q_blend:.2f})",
                    flush=True,
                )

            # ---- Exact Function-Preserving Net2WiderNet Mid-Run Width Growth ----
            if next_grow_idx < len(grow_stages) and frac >= grow_stages[next_grow_idx][0]:
                drain_sp_pipeline()
                tg0 = time.perf_counter()
                target_arch = grow_stages[next_grow_idx][1]
                next_grow_idx += 1
                old_arch = args.arch
                new_model = build_model(
                    target_arch, in_c=args.in_c, use_tac_aux=args.tac_aux, use_opp_aux=args.opp_aux,
                    use_err_head=args.err_head, use_st_val=args.st_val_aux,
                    use_fut2_aux=args.fut2_aux, use_tac2_aux=args.tac2_aux,
                    use_hl_gauss=args.hl_gauss, global_stem=args.global_stem,
                    x0_skips=args.x0_skips, val_res=args.val_res, relu2_ffn=args.relu2_ffn, pol_softcap=args.pol_softcap,
                    unrect_conv=args.unrect_conv, use_opt_pol_aux=args.opt_pol_aux, use_pv2_aux=args.pv2_aux,
                    use_opp3_aux=args.opp3_aux, use_st4_val=args.st4_val_aux, use_st20_val=args.st20_val_aux,
                    val_dropout=args.val_dropout, shared_smol_d=args.shared_smol_d, val_glob=args.val_glob,
                ).cuda()
                if is_nhwc:
                    new_model = new_model.to(memory_format=torch.channels_last)
                widen_hybrid_model(model, new_model, init_std=args.grow_init_std)
                new_ema = copy.deepcopy(new_model).eval()
                widen_hybrid_model(ema_model, new_ema, init_std=0.0)

                torch.cuda.synchronize()
                sp_graphs = [None, None]
                del model, ema_model, infer_model, infer_syncer, ema_updater, train_compiled, fused_infer_mod, infer_compiled, opt
                torch._dynamo.reset()
                torch.cuda.empty_cache()

                model, ema_model = new_model, new_ema
                args.arch = target_arch
                grow_lr_mult *= args.grow_lr_scale
                grow_step_start = grad_steps
                steps_since_reset = 0
                infer_model, infer_syncer, ema_updater, train_compiled, fused_infer_mod, infer_compiled, opt = build_runtime(
                    model, ema_model, lr_mult=grow_lr_mult
                )
                loss_compiled = torch.compile(compute_loss)
                capture_sp_graphs()
                for e in engs:
                    lib.sp_clear_cache(e)
                n_new_p = sum(p.numel() for p in model.parameters())
                print(
                    f"[GROW] Widened {old_arch} -> {target_arch} ({n_new_p/1e6:.2f}M) at t={elapsed:.1f}s "
                    f"step={grad_steps} in {time.perf_counter()-tg0:.1f}s (replay={replay.size//1000}k preserved!)",
                    flush=True,
                )

            # ---- A. Persistent 2-Bank Ping-Pong Async Self-Play Burst (4 half-waves if --sp-interleave else 16) ----
            # Enqueue cur_slot BEFORE syncing prev_slot so sp_stream runs 100% back-to-back with ZERO GPU bubble!
            t0 = time.perf_counter()
            n_half_waves = 4 if args.sp_interleave else 16
            with torch.cuda.stream(sp_stream):
                for _ in range(n_half_waves):
                    cur_slot = next_slot
                    next_slot ^= 1
                    # CPU selects leaves for cur_slot WHILE GPU evaluates inflight_slot!
                    ts0 = time.perf_counter()
                    B_cur = sp_select_fn(
                        engs[cur_slot], h_boards_ptr[cur_slot], h_legal_idx_ptr[cur_slot],
                        h_legal_cnt_ptr[cur_slot], h_game_ids_ptr[cur_slot],
                    )
                    t_sel_acc += time.perf_counter() - ts0
                    prev_slot = inflight_slot
                    prev_B = inflight_B
                    # Enqueue cur_slot onto sp_stream BEFORE waiting for prev_slot (zero GPU idle gap!)
                    if B_cur > 0:
                        g = sp_graphs[cur_slot]
                        if g is not None:
                            g.replay()
                            sp_events[cur_slot].record(sp_stream)
                        else:
                            launch_sp_gpu(cur_slot, B_cur)
                        inflight_slot = cur_slot
                        inflight_B = B_cur
                    else:
                        inflight_slot = -1
                        inflight_B = 0
                    # Wait for prev_slot GPU eval, then CPU backprops prev_slot WHILE GPU evaluates cur_slot!
                    if prev_slot >= 0 and prev_B > 0:
                        tw0 = time.perf_counter()
                        sp_events[prev_slot].synchronize()
                        t_gpuw_acc += time.perf_counter() - tw0
                        tb0 = time.perf_counter()
                        sp_backprop_fn(
                            engs[prev_slot], prev_B, h_game_ids_ptr[prev_slot],
                            h_legal_probs_ptr[prev_slot], h_wdl_ptr[prev_slot],
                        )
                        t_bp_acc += time.perf_counter() - tb0
            t_sp_acc += time.perf_counter() - t0

            # Drain completed samples from BOTH banks into pinned pop_raw; flush in >=512 chunks via single DMA + GPU unpack!
            tp0 = time.perf_counter()
            if pop_staged == 0:
                replay.wait_stage()
            for e in engs:
                while True:
                    rem = pop_cap - pop_staged
                    if rem <= 0:
                        replay.add_pinned(pop_raw, pop_staged)
                        pending_new_samples += pop_staged
                        replay.wait_stage()
                        pop_staged = 0
                        rem = pop_cap
                    n_pop = sp_pop_fn(e, pop_raw_ptr + pop_staged * SAMPLE_BYTES, rem)
                    if n_pop == 0:
                        break
                    pop_staged += n_pop
            if pop_staged > 0 and (pop_staged >= pop_flush_min or replay.size < 4096):
                replay.add_pinned(pop_raw, pop_staged)
                pending_new_samples += pop_staged
                pop_staged = 0
            t_pop_acc += time.perf_counter() - tp0

            # ---- B. Zero-Stall GPU Training Steps ----
            cd_start = args.cd_start if args.cd_start > 0.0 else (0.78 if args.schedule == "v6" else 0.75)
            if args.sample_reuse_cd > 0.0 and frac >= cd_start:
                cur_reuse = args.sample_reuse_cd
            elif args.sample_reuse_late > 0.0 and frac >= args.reuse_late_frac:
                cur_reuse = args.sample_reuse_late
            else:
                cur_reuse = args.sample_reuse
            cur_bs = args.bs_early if (args.bs_early > 0 and args.bs_early_frac > 0.0 and frac < args.bs_early_frac) else args.batch_size
            if replay.size >= 4096 and pending_new_samples * cur_reuse >= cur_bs:
                t1 = time.perf_counter()
                if args.sp_interleave:
                    ev_tr_s = torch.cuda.Event(enable_timing=True)
                    ev_tr_e = torch.cuda.Event(enable_timing=True)
                    ev_tr_s.record()
                n_steps = min(64, int((pending_new_samples * cur_reuse) // cur_bs))
                pending_new_samples -= (n_steps * cur_bs) / cur_reuse

                model.train()
                eff_st_val_w = compute_st_val_weight(frac, cd_start, args.st_val_weight, args.st_val_cd_min)
                if eff_st_val_w != last_st_val_w:
                    st_val_w_gpu.fill_(eff_st_val_w)
                    last_st_val_w = eff_st_val_w
                for _ in range(n_steps):
                    base_lr_s = compute_cooldown_lr_scale(frac, cd_start, args.lr_sched)
                    if args.lr_early_mult > 1.0 and args.lr_early_frac > 0.0 and frac < args.lr_early_frac:
                        e_p = max(0.0, min(1.0, frac / args.lr_early_frac))
                        base_lr_s *= 1.0 + (args.lr_early_mult - 1.0) * 0.5 * (1.0 + math.cos(math.pi * e_p))
                    lr_s = base_lr_s * ((grad_steps + 1) / 200.0) if grad_steps < 200 else base_lr_s
                    if grad_steps - grow_step_start < 250:
                        g_warm = 0.15 + 0.85 * ((grad_steps - grow_step_start + 1) / 250.0)
                        lr_s *= g_warm
                    set_lr(lr_s)
                    cur_lr_s = lr_s
                    if args.opt == "muon" and args.muon_mom_warmup > 0:
                        opt.set_momentum(0.85 + 0.10 * min(1.0, steps_since_reset / args.muon_mom_warmup))

                    (b_raw, pol_idx, pol_prob, has_pol, wdl_t, soft_t, st_t,
                     mlh_t, fut_t, cq_idx, cq_val, cq_wt, has_opp, opp_t,
                     fut2_t, has_fut2_t, tac2_raw, has_pv2, pv2_t,
                     has_opp3, opp3_t, st4_q_t, st20_q_t, val_w_t) = replay.sample_tensors(cur_bs)
                    x_in = unpacker(b_raw, dtype=torch.bfloat16)
                    if is_nhwc:
                        x_in = x_in.to(memory_format=torch.channels_last)
                    tac_t = unpacker.extract_tactical_targets(b_raw) if (args.tac_aux and not args.no_aux) else None
                    tac2_t = unpacker.extract_tac2_targets(tac2_raw) if (args.tac2_aux and tac2_raw is not None and not args.no_aux) else None

                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        out = train_compiled(x_in)
                    loss, lvec = loss_compiled(
                        out, pol_idx, pol_prob, has_pol, wdl_t, soft_t, st_t,
                        mlh_t, fut_t, cq_idx, cq_val, cq_wt,
                        tac_target=tac_t, has_opp=has_opp, opp_target=opp_t,
                        fut2_target=fut2_t, has_fut2=has_fut2_t, tac2_target=tac2_t,
                        has_pv2=has_pv2, pv2_target=pv2_t,
                        has_opp3=has_opp3, opp3_target=opp3_t,
                        st4_wdl_q=st4_q_t, st20_wdl_q=st20_q_t,
                        val_weight=val_w_t,
                        use_aux=(not args.no_aux),
                        surprise_alpha=args.surprise_weight,
                        wdl_weight=args.wdl_weight,
                        pol_weight=args.pol_weight,
                        st_val_weight=st_val_w_gpu,
                        pv2_weight=args.pv2_weight,
                        opp3_weight=args.opp3_weight,
                        st4_val_weight=args.st4_val_weight,
                        st20_val_weight=args.st20_val_weight,
                        hl_gauss_weight=args.hl_gauss_weight,
                        hl_edges=hl_edges,
                        opt_pol_weight=args.opt_pol_weight,
                        opt_pol_thresh=args.opt_pol_thresh,
                    )
                    loss.backward()
                    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    gn_acc_gpu[0] += gn.float()
                    gn_acc_gpu[1] += (gn > args.grad_clip).float()
                    opt.step()

                    grad_steps += 1
                    steps_since_reset += 1
                    if args.tail_swa_frac > 0.0:
                        if not tail_swa_reset_done and frac >= args.tail_swa_frac:
                            sync_weights(ema_model, model)
                            tail_swa_reset_done = True
                            swa_cd_steps = 0
                            print(f"[TAIL-SWA] Reset EMA to live model at tail_swa_frac={args.tail_swa_frac:.2f} (t={elapsed:.1f}s, step={grad_steps})", flush=True)
                        elif tail_swa_reset_done:
                            swa_cd_steps += 1
                            eff_ema_decay = swa_cd_steps / (swa_cd_steps + 1.0)
                            ema_updater.update(eff_ema_decay)
                        else:
                            ema_updater.update(args.ema_decay)
                    else:
                        if not swa_reset_done and frac >= cd_start:
                            sync_weights(ema_model, model)
                            swa_reset_done = True
                            swa_cd_steps = 0
                            print(f"[SWA] Reset EMA to live model at cd_start={cd_start:.2f} (t={elapsed:.1f}s, step={grad_steps})", flush=True)
                        if frac >= cd_start and args.ema_decay_cd > 0.0:
                            swa_cd_steps += 1
                            if args.no_swa_reset:
                                eff_ema_decay = args.ema_decay_cd
                            else:
                                eff_ema_decay = min(args.ema_decay_cd, swa_cd_steps / (swa_cd_steps + 1.0))
                        else:
                            eff_ema_decay = args.ema_decay
                        ema_updater.update(eff_ema_decay)

                    loss_acc_gpu += lvec
                    loss_cnt += 1

                if args.sp_interleave:
                    ev_tr_e.record()
                    tr_timing_events.append((ev_tr_s, ev_tr_e))

                sync_every = max(8, 16384 // args.batch_size)
                if grad_steps - last_sync_step >= sync_every:
                    # Drain in-flight self-play bank cleanly BEFORE overwriting infer_model weights & clearing cache!
                    drain_sp_pipeline()
                    if args.sp_interleave:
                        ev_sy_s = torch.cuda.Event(enable_timing=True)
                        ev_sy_e = torch.cuda.Event(enable_timing=True)
                        ev_sy_s.record()
                    else:
                        tsy0 = time.perf_counter()
                    if args.fp8_infer:
                        sync_weights_fp8(infer_model, model)
                    elif infer_syncer is not None:
                        infer_syncer.sync()
                    else:
                        sync_weights(infer_model, model)
                    if args.sp_interleave:
                        ev_sy_e.record()
                        torch.cuda.synchronize()
                    for e in engs:
                        lib.sp_clear_cache(e)
                    last_sync_step = grad_steps
                    if args.sp_interleave:
                        dt_sync = ev_sy_s.elapsed_time(ev_sy_e) * 1e-3
                        t_sync_acc += dt_sync
                        t_tr_acc += dt_sync
                        for es, ee in tr_timing_events:
                            t_tr_acc += es.elapsed_time(ee) * 1e-3
                        tr_timing_events.clear()
                    else:
                        t_sync_acc += time.perf_counter() - tsy0
                if not args.sp_interleave:
                    torch.cuda.synchronize()
                    t_tr_acc += time.perf_counter() - t1

            # ---- C. Periodic telemetry (every 30s) & checkpoints ----
            now = time.perf_counter()
            if now - last_log_t >= 30.0:
                if tr_timing_events:
                    torch.cuda.synchronize()
                    for es, ee in tr_timing_events:
                        t_tr_acc += es.elapsed_time(ee) * 1e-3
                    tr_timing_events.clear()
                st = get_combined_stats()
                el = now - t_start
                dt = max(1e-3, now - last_log_t)
                g_tot = max(1, st.total_games)
                dg = max(1, st.total_games - prev_st.total_games)
                de = max(1, st.total_evals - prev_st.total_evals)
                dkl = max(1, st.kl_count - prev_st.kl_count)
                dcal = st.resign_cal_trig - prev_st.resign_cal_trig
                dfalse = st.resign_cal_false - prev_st.resign_cal_false
                dsteps = grad_steps - prev_steps
                dsamp = max(1, replay.total_added - prev_samples)

                avg_ply = (st.total_plies - prev_st.total_plies) / dg
                win_pct = 100.0 * (st.games_win - prev_st.games_win) / dg
                mate_pct = 100.0 * (st.games_mate - prev_st.games_mate) / dg
                res_pct = 100.0 * (st.games_resign - prev_st.games_resign) / dg
                fork_pct = 100.0 * (st.games_fork - prev_st.games_fork) / dg
                alt_pct = 100.0 * (st.games_alt_fork - prev_st.games_alt_fork) / dg
                false_res_pct = (100.0 * dfalse / dcal) if dcal > 0 else -1.0
                cache_pct = 100.0 * (st.cache_hits - prev_st.cache_hits) / de
                kl_pi_p = (st.kl_pi_p_sum - prev_st.kl_pi_p_sum) / dkl
                q_shift = (st.q_shift_sum - prev_st.q_shift_sum) / dkl
                pol_ent = (st.pol_ent_sum - prev_st.pol_ent_sum) / dkl
                evals_s = de / dt
                games_s = (st.total_games - prev_st.total_games) / dt
                eff_reuse = (dsteps * args.batch_size) / dsamp

                tot_t = max(1e-3, t_sp_acc + t_tr_acc + t_pop_acc)
                sp_pct = 100.0 * t_sp_acc / tot_t
                sel_pct = 100.0 * t_sel_acc / tot_t
                gpuw_pct = 100.0 * t_gpuw_acc / tot_t
                bp_pct = 100.0 * t_bp_acc / tot_t
                tr_pct = 100.0 * max(0.0, t_tr_acc - t_sync_acc) / tot_t
                sync_pct = 100.0 * t_sync_acc / tot_t
                t_sp_acc = t_tr_acc = t_sel_acc = t_gpuw_acc = t_bp_acc = t_pop_acc = t_sync_acc = 0.0

                lc = max(1, loss_cnt)
                lv = (loss_acc_gpu / lc).cpu().tolist()
                gv = (gn_acc_gpu / lc).cpu().tolist()
                loss_acc_gpu.zero_()
                gn_acc_gpu.zero_()
                loss_cnt = 0
                row = {
                    "t": round(el, 1),
                    "steps": grad_steps,
                    "evals": int(st.total_evals),
                    "evals_s": round(evals_s, 0),
                    "games": int(st.total_games),
                    "games_s": round(games_s, 1),
                    "samples": replay.total_added,
                    "win_w": replay.active_window(),
                    "avg_ply": round(avg_ply, 1),
                    "dec_pct": round(win_pct, 1),
                    "mate_pct": round(mate_pct, 1),
                    "res_pct": round(res_pct, 1),
                    "false_res_pct": round(false_res_pct, 2),
                    "draw_rep_pct": round(100.0 * (st.games_draw_rep - prev_st.games_draw_rep) / dg, 1),
                    "draw_50_pct": round(100.0 * (st.games_draw_50 - prev_st.games_draw_50) / dg, 1),
                    "draw_insuf_pct": round(100.0 * (st.games_draw_insuf - prev_st.games_draw_insuf) / dg, 1),
                    "draw_stale_pct": round(100.0 * (st.games_draw_stale - prev_st.games_draw_stale) / dg, 1),
                    "draw_maxply_pct": round(100.0 * (st.games_maxply - prev_st.games_maxply) / dg, 1),
                    "fork_pct": round(fork_pct, 1),
                    "alt_fork_pct": round(alt_pct, 1),
                    "cache_pct": round(cache_pct, 1),
                    "kl_pi_p": round(kl_pi_p, 4),
                    "q_shift": round(q_shift, 4),
                    "pol_ent": round(pol_ent, 4),
                    "grad_norm": round(gv[0], 3),
                    "clip_pct": round(100.0 * gv[1], 1),
                    "lr_muon": round(args.lr_muon * grow_lr_mult * cur_lr_s, 5),
                    "eff_reuse": round(eff_reuse, 2),
                    "sp_pct": round(sp_pct, 1),
                    "sel_pct": round(sel_pct, 1),
                    "gpuw_pct": round(gpuw_pct, 1),
                    "bp_pct": round(bp_pct, 1),
                    "tr_pct": round(tr_pct, 1),
                    "sync_pct": round(sync_pct, 1),
                    "pol": round(lv[1], 4),
                    "wdl": round(lv[2], 4),
                    "mlh": round(lv[3], 4),
                    "fut": round(lv[5], 4),
                    "cq": round(lv[6], 4),
                    "tac": round(lv[7], 4),
                }
                metrics_log.append(row)
                fr_str = f"{false_res_pct:.1f}%" if false_res_pct >= 0 else "n/a"
                print(
                    f"[t={el:6.1f}s] steps={grad_steps:6d} | evals/s={evals_s:7,.0f} games={st.total_games:7,d} ({games_s:5.1f}/s) "
                    f"| ply={avg_ply:4.1f} dec={win_pct:4.1f}% mate={mate_pct:4.1f}% res={res_pct:4.1f}%(f={fr_str}) "
                    f"| KL={kl_pi_p:.3f} dQ={q_shift:.3f} gn={gv[0]:.2f}({100*gv[1]:.0f}%) "
                    f"| L(pol={row['pol']:.3f} wdl={row['wdl']:.3f} fut={row['fut']:.3f} cq={row['cq']:.3f} tac={row['tac']:.3f}) "
                    f"| T(sel={sel_pct:.0f} gw={gpuw_pct:.0f} bp={bp_pct:.0f} tr={tr_pct:.0f}%)",
                    flush=True,
                )
                prev_st = st
                prev_steps = grad_steps
                prev_samples = replay.total_added
                last_log_t = now

            if args.save_every > 0 and (now - last_save_t >= args.save_every):
                mins = int(round((now - t_start) / 60.0))
                torch.save({"model": model.state_dict(), "ema": ema_model.state_dict(), "steps": grad_steps,
                            "global_stem": bool(args.global_stem), "x0_skips": bool(args.x0_skips), "val_res": bool(args.val_res),
                            "relu2_ffn": bool(args.relu2_ffn), "pol_softcap": float(args.pol_softcap),
                            "unrect_conv": bool(args.unrect_conv),
                            "shared_smol_d": int(args.shared_smol_d),
                            "val_glob": bool(args.val_glob),
                            "args": vars(args)},
                           run_dir / f"ckpt_{mins:02d}m.pt")
                print(f"[CKPT] saved ckpt_{mins:02d}m.pt at t={now-t_start:.1f}s", flush=True)
                last_save_t = now

        # Final export strictly within budget!
        drain_sp_pipeline()
        calibrate_bn(ema_model, replay, unpacker, is_nhwc, batches=32, batch_size=1024)
        st = get_combined_stats()
        torch.save({"model": model.state_dict(), "ema": ema_model.state_dict(), "steps": grad_steps,
                    "global_stem": bool(args.global_stem), "x0_skips": bool(args.x0_skips), "val_res": bool(args.val_res),
                    "relu2_ffn": bool(args.relu2_ffn), "pol_softcap": float(args.pol_softcap),
                    "unrect_conv": bool(args.unrect_conv),
                    "shared_smol_d": int(args.shared_smol_d),
                    "val_glob": bool(args.val_glob),
                    "args": vars(args)},
                   run_dir / "final.pt")
        if args.in_c == 34 and not args.tac_aux:
            try:
                export_to_lc0_pbgz(ema_model, run_dir / "final_ema.pb.gz", fp16=True)
            except Exception as ex:
                print(f"[WARN] export_to_lc0_pbgz skipped: {ex}", flush=True)
        (run_dir / "metrics.json").write_text(json.dumps(metrics_log, indent=2))
        total_el = time.perf_counter() - t_start
        dadj_str = ""
        if args.sp_draw_adj_d > 0.0:
            da = (ctypes.c_uint64 * 3)()
            tot_da, tot_ct, tot_cf = 0, 0, 0
            for e in engs:
                lib.sp_get_draw_adj_stats(e, da)
                tot_da += da[0]; tot_ct += da[1]; tot_cf += da[2]
            fd_pct = (100.0 * tot_cf / tot_ct) if tot_ct > 0 else -1.0
            dadj_str = f" | draw_adj={tot_da:,d} (cal_trig={tot_ct}, false={fd_pct:.1f}%)"
        print(
            f"[DONE] total_wall={total_el:.2f}s | steps={grad_steps} | games={st.total_games:,d} "
            f"| moves={st.total_moves:,d} | evals={st.total_evals:,d} ({st.total_evals/total_el:,.0f}/s){dadj_str} "
            f"| saved {run_dir/'final.pt'}",
            flush=True,
        )
    finally:
        drain_sp_pipeline()
        for e in engs:
            lib.sp_destroy(e)


if __name__ == "__main__":
    main()

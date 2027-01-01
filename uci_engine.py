#!/usr/bin/env python3
"""Native Ultra-Fast CUDA-Graph DAG MCTS UCI Engine v4 (34p & 53p models).
Upgrades in v4:
  - True DAG Transposition-Shared LowNode Graph (dag_classic-style TT)
  - Forced Single-Move (nm == 1) Zero-NN Pass-Through
  - Universal Check-Prefiltered 1-Ply Mate Detection + Exact Minimax Mate Solver
  - 2-Slot Async CPU/GPU Double-Buffering + 1M-entry Zobrist NNCache
  - Exact OpenBench SPRT-B Adaptive Time Manager (init_log_pace=1.00, sp_tol=0.08)
  - Optional Boltzmann SoftBackup (--soft-beta) + Q_agg-LCB (--ro-q-weight, --ro-lcb-k)
  - Value (--vst) and Policy (--pst) Softmax Temperature Calibration
"""
from __future__ import annotations

import argparse
import ctypes
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from fp8_utils import convert_to_fp8_infer
from int8_utils import convert_to_int8_infer
from model import BitboardUnpacker, build_model

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True

UCI_MAX_LEGAL = 218
PACKED_BYTES = 336


class UciConfig(ctypes.Structure):
    _fields_ = [
        ("cpuct", ctypes.c_float),
        ("cpuct_root", ctypes.c_float),
        ("cpuct_base", ctypes.c_float),
        ("cpuct_factor", ctypes.c_float),
        ("fpu_red", ctypes.c_float),
        ("fpu_red_root", ctypes.c_float),
        ("soft_beta", ctypes.c_float),
        ("ro_q_weight", ctypes.c_float),
        ("ro_lcb_k", ctypes.c_float),
        ("spf", ctypes.c_float),
        ("minibatch", ctypes.c_int),
        ("max_coll", ctypes.c_int),
        ("use_cache", ctypes.c_int),
        ("compute_tac", ctypes.c_int),
        ("use_dag", ctypes.c_int),
        ("use_unc_weight", ctypes.c_int),
        ("unc_mid", ctypes.c_float),
        ("unc_slope", ctypes.c_float),
        ("unc_base", ctypes.c_float),
        ("unc_scale", ctypes.c_float),
        ("unc_cap", ctypes.c_float),
        ("depth_alpha", ctypes.c_float),
        ("cert_beta", ctypes.c_float),
        ("vl_q", ctypes.c_float),
        ("pst_root", ctypes.c_float),
        ("pst", ctypes.c_float),
        ("puct_v_scale", ctypes.c_float),
        ("puct_v_prior_w", ctypes.c_float),
        ("prior_damp_beta", ctypes.c_float),
        ("prior_damp_margin", ctypes.c_float),
        ("prior_damp_min_visits", ctypes.c_int),
        ("prior_damp_ramp_k", ctypes.c_float),
        ("prior_damp_floor", ctypes.c_float),
        ("fresh_ro_min_share", ctypes.c_float),
        ("fresh_ro_max_leader_share", ctypes.c_float),
        ("fresh_ro_min_q_margin", ctypes.c_float),
        ("fresh_ro_min_nodes", ctypes.c_int),
        ("dyn_coll_min", ctypes.c_int),
        ("dyn_coll_max", ctypes.c_int),
        ("max_ooo_mult", ctypes.c_int),
        ("mlh_quad", ctypes.c_float),
        ("mlh_thresh", ctypes.c_float),
        ("mlh_max_eff", ctypes.c_float),
        ("mlh_slope", ctypes.c_float),
        ("cq_fpu_alpha", ctypes.c_float),
        ("cq_fpu_mode", ctypes.c_int),
    ]


def compute_kld_gain(prev_p: list[float] | None, visits, delta_v: int) -> tuple[list[float] | None, float]:
    """Compute root visit distribution p_now and KL-divergence gain per new visit."""
    total = 0
    for v in visits:
        total += int(v)
    if total <= 0:
        return None, float("inf")
    inv_t = 1.0 / float(total)
    p_now = [int(v) * inv_t for v in visits]
    if prev_p is None or len(prev_p) != len(p_now):
        return p_now, float("inf")
    kl = 0.0
    for pn, pp in zip(p_now, prev_p):
        if pn > 0.0:
            kl += pn * math.log((pn + 1e-9) / (pp + 1e-9))
    if kl < 0.0:
        kl = 0.0
    return p_now, kl / max(1, int(delta_v))


def load_uci_lib(lib_path: str | None = None) -> ctypes.CDLL:
    path = Path(lib_path) if lib_path else (Path(__file__).parent / "cpp" / "libucimcts.so")
    lib = ctypes.CDLL(str(path))
    lib.uci_create.argtypes = [ctypes.POINTER(UciConfig)]
    lib.uci_create.restype = ctypes.c_void_p
    lib.uci_destroy.argtypes = [ctypes.c_void_p]
    lib.uci_newgame.argtypes = [ctypes.c_void_p]
    lib.uci_set_position.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
    lib.uci_set_position.restype = ctypes.c_uint32
    lib.uci_gather_batch.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.uci_gather_batch.restype = ctypes.c_int
    lib.uci_scatter_batch.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    if hasattr(lib, "uci_scatter_batch_cq"):
        lib.uci_scatter_batch_cq.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.uci_get_summary.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    if hasattr(lib, "uci_get_root_meta"):
        lib.uci_get_root_meta.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_float)]
    if hasattr(lib, "uci_get_root_visits"):
        lib.uci_get_root_visits.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
        lib.uci_get_root_visits.restype = ctypes.c_int
    if hasattr(lib, "uci_get_root_conflict"):
        lib.uci_get_root_conflict.argtypes = [ctypes.c_void_p]
        lib.uci_get_root_conflict.restype = ctypes.c_int
    lib.uci_get_best.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
    lib.uci_get_stats.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.uci_get_stats_ex.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    return lib


def fuse_conv_bn_inplace(mod: nn.Module) -> None:
    """Bit-exact eval-time Conv2d + BatchNorm2d fusion for HybridConvAttnNet."""
    def _fuse(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
        w = conv.weight.detach().float()
        mean = bn.running_mean.float()
        var = bn.running_var.float()
        gamma = bn.weight.detach().float()
        beta = bn.bias.detach().float()
        scale = gamma / torch.sqrt(var + bn.eps)
        new_c = nn.Conv2d(
            conv.in_channels, conv.out_channels, conv.kernel_size,
            stride=conv.stride, padding=conv.padding, groups=conv.groups, bias=True,
        ).to(w.device)
        new_c.weight.data.copy_((w * scale.view(-1, 1, 1, 1)).to(conv.weight.dtype))
        new_c.bias.data.copy_((beta - mean * scale).to(conv.weight.dtype))
        return new_c

    if hasattr(mod, "stem") and isinstance(mod.stem, nn.Sequential) and len(mod.stem) >= 2:
        if isinstance(mod.stem[0], nn.Conv2d) and isinstance(mod.stem[1], nn.BatchNorm2d):
            mod.stem[0] = _fuse(mod.stem[0], mod.stem[1])
            mod.stem[1] = nn.Identity()
    if hasattr(mod, "convs"):
        for blk in mod.convs:
            pairs = (("dw", "n1"), ("p2", "n2")) if hasattr(blk, "dw") else (("c1", "n1"), ("c2", "n2"), ("p1", "n1"), ("p3", "n3"), ("c3", "n3"), ("p4", "n4"))
            for cname, bname in pairs:
                if hasattr(blk, cname) and hasattr(blk, bname):
                    c_m, b_m = getattr(blk, cname), getattr(blk, bname)
                    if isinstance(c_m, nn.Conv2d) and isinstance(b_m, nn.BatchNorm2d):
                        setattr(blk, cname, _fuse(c_m, b_m))
                        setattr(blk, bname, nn.Identity())


class FusedUciInfer(nn.Module):
    def __init__(self, unpacker: BitboardUnpacker, core: nn.Module, is_nhwc: bool,
                 inv_pst: float, inv_vst: float = 1.0, infer_dtype=torch.float16,
                 need_err: bool = False, cq_pol_beta: float = 0.0, need_cq_fpu: bool = False):
        super().__init__()
        self.unp = unpacker
        self.core = core
        self.nhwc = is_nhwc
        self.inv_pst = inv_pst
        self.inv_vst = inv_vst
        self.infer_dtype = infer_dtype
        self.need_err = need_err and hasattr(core, "forward_infer_full")
        self.cq_pol_beta = float(cq_pol_beta)
        has_cq = hasattr(core, "cq_q") and hasattr(core, "forward_infer_cq")
        self.need_cq_fpu = bool(need_cq_fpu) and has_cq
        self.use_cq = ((self.cq_pol_beta != 0.0) or self.need_cq_fpu) and has_cq
        self.register_buffer("arange_leg", torch.arange(UCI_MAX_LEGAL, dtype=torch.int64).unsqueeze(0))

    def forward(self, b_u8, leg_u16, leg_cnt_u16):
        x = self.unp(b_u8, dtype=self.infer_dtype)
        if self.nhwc:
            x = x.to(memory_format=torch.channels_last)
        cq = None
        if self.use_cq:
            if self.need_err and hasattr(self.core, "forward_infer_full_cq"):
                pol, wdl_l, mlh, err, cq = self.core.forward_infer_full_cq(x)
                err_sig = err.float().clamp_min(1e-4).sqrt().squeeze(-1)
            else:
                pol, wdl_l, mlh, cq = self.core.forward_infer_cq(x)
        elif self.need_err:
            pol, wdl_l, mlh, err = self.core.forward_infer_full(x)
            err_sig = err.float().clamp_min(1e-4).sqrt().squeeze(-1)
        else:
            pol, wdl_l, mlh = self.core.forward_infer(x)
        li = leg_u16.to(torch.int64)
        lc = leg_cnt_u16.to(torch.int64).unsqueeze(1)
        leg_logits = pol.float().gather(1, li) * self.inv_pst
        cq_leg = cq.float().gather(1, li) if cq is not None else None
        if cq_leg is not None and self.cq_pol_beta != 0.0:
            leg_logits = leg_logits + self.cq_pol_beta * cq_leg
        leg_logits = leg_logits.masked_fill(self.arange_leg >= lc, -1e9)
        leg_probs = F.softmax(leg_logits, dim=-1)
        wdl_probs = F.softmax(wdl_l.float() * self.inv_vst, dim=-1)
        if self.need_cq_fpu:
            cq_i8 = (cq_leg.clamp(-1.0, 1.0) * 127.0).round().to(torch.int8)
            if self.need_err:
                return leg_probs, wdl_probs, mlh.float().squeeze(-1), err_sig, cq_i8
            return leg_probs, wdl_probs, mlh.float().squeeze(-1), cq_i8
        if self.need_err:
            return leg_probs, wdl_probs, mlh.float().squeeze(-1), err_sig
        return leg_probs, wdl_probs, mlh.float().squeeze(-1)


class NativeUciRunner:
    def __init__(self, ckpt_path: str, use_ema: bool = True, minibatch: int = 128,
                 pst: float = 1.30, vst: float = 0.70, cpuct: float = 1.85,
                 cpuct_root: float = 1.85, cpuct_base: float = 38739.0, cpuct_factor: float = 2.0,
                 fpu_red: float = 0.20, fpu_red_root: float = 0.10,
                 soft_beta: float = 0.0, ro_q_weight: float = 0.0, ro_lcb_k: float = 0.7,
                 max_coll: int = 0, use_cache: bool = True, use_dag: bool = True,
                 compile_graph: bool = True, async_pipe: bool = True,
                 use_unc_weight: bool = False, depth_alpha: float = 0.35, cert_beta: float = 0.0,
                 fp16: bool = False, fp8: bool = False, spf: float = 1.50, sp_min_frac: float = 0.38,
                 tm_div: float = 15.5, tm_overhead: float = 45.0, sp_min_nodes: int = 14000,
                 dag_mode: int = 1, telemetry: bool = False, tm_open_curve: bool = False,
                 tm_phase_v2: bool = False,
                 lib_path: str | None = None, vl_q: float = 0.0, pst_root: float = 0.0,
                 sync_first_batch: bool = False,
                 puct_v_scale: float = 0.0, puct_v_prior_w: float = 2.0,
                 tm_smooth: bool = False, kld_min_gain: float = 0.0, kld_interval: int = 1500,
                 prior_damp_beta: float = 0.0, prior_damp_margin: float = 0.08,
                 prior_damp_min_visits: int = 8, prior_damp_ramp_k: float = 24.0,
                 prior_damp_floor: float = 0.05,
                 fresh_ro_min_share: float = 0.0, fresh_ro_max_leader_share: float = 0.10,
                 fresh_ro_min_q_margin: float = 0.015, fresh_ro_min_nodes: int = 64,
                 cq_pol_beta: float = 0.0,
                 sp_tol_ms: float = 45.0, sp_q_gap: float = 0.03, tm_mid_boost: float = 0.0,
                 dyn_coll_min: int = 0, dyn_coll_max: int = 384, max_ooo_mult: int = 0,
                 mlh_quad: float = 0.0, mlh_thresh: float = 0.50, mlh_max_eff: float = 0.025,
                 mlh_slope: float = 0.15, cq_fpu_alpha: float = 0.0, cq_fpu_mode: int = 0,
                 int8: bool = False):
        self.ckpt_path = ckpt_path
        self.use_ema = use_ema
        self.mb = minibatch
        self.pst = pst
        self.vst = vst
        self.cpuct = cpuct
        self.cpuct_root = cpuct_root
        self.cpuct_base = cpuct_base
        self.cpuct_factor = cpuct_factor
        self.fpu_red = fpu_red
        self.fpu_red_root = fpu_red_root
        self.soft_beta = soft_beta
        self.ro_q_weight = ro_q_weight
        self.ro_lcb_k = ro_lcb_k
        self.max_coll = max_coll if max_coll > 0 else (2 * minibatch)
        self.use_cache = use_cache
        self.use_dag = use_dag
        self.dag_mode = dag_mode if use_dag else 0
        self.compile_graph = compile_graph
        self.async_pipe = async_pipe
        self.use_unc_weight = use_unc_weight
        self.depth_alpha = depth_alpha
        self.cert_beta = cert_beta
        self.fp16 = fp16
        self.fp8 = fp8
        self.int8 = bool(int8)
        self.spf = spf
        self.sp_min_frac = sp_min_frac
        self.tm_div = tm_div
        self.tm_overhead = tm_overhead
        self.sp_min_nodes = sp_min_nodes
        self.telemetry = telemetry
        self.tm_open_curve = tm_open_curve
        self.tm_phase_v2 = tm_phase_v2
        self.lib_path = lib_path
        self.vl_q = vl_q
        self.pst_root = pst_root
        self.sync_first_batch = sync_first_batch
        self.puct_v_scale = puct_v_scale
        self.puct_v_prior_w = puct_v_prior_w
        self.tm_smooth = tm_smooth
        self.kld_min_gain = kld_min_gain
        self.kld_interval = max(1, int(kld_interval))
        self.prior_damp_beta = prior_damp_beta
        self.prior_damp_margin = prior_damp_margin
        self.prior_damp_min_visits = max(1, int(prior_damp_min_visits))
        self.prior_damp_ramp_k = prior_damp_ramp_k
        self.prior_damp_floor = prior_damp_floor
        self.fresh_ro_min_share = fresh_ro_min_share
        self.fresh_ro_max_leader_share = fresh_ro_max_leader_share
        self.fresh_ro_min_q_margin = fresh_ro_min_q_margin
        self.fresh_ro_min_nodes = max(1, int(fresh_ro_min_nodes))
        self.cq_pol_beta = float(cq_pol_beta)
        self.sp_tol_ms = float(sp_tol_ms)
        self.sp_q_gap = float(sp_q_gap)
        self.tm_mid_boost = float(tm_mid_boost)
        self.dyn_coll_min = int(dyn_coll_min)
        self.dyn_coll_max = int(dyn_coll_max)
        self.max_ooo_mult = int(max_ooo_mult)
        self.mlh_quad = float(mlh_quad)
        self.mlh_thresh = float(mlh_thresh)
        self.mlh_max_eff = float(mlh_max_eff)
        self.mlh_slope = float(mlh_slope)
        self.cq_fpu_alpha = float(cq_fpu_alpha)
        self.cq_fpu_mode = int(cq_fpu_mode)
        self.need_cq_fpu = False
        self.reuse_ema = 0.30
        self.nps_ema = 160000.0
        self.need_err = False
        self._pos_ms = 0.0
        self.move_num = 0
        self._ready = False
        self.eng = None

    def _ensure_ready(self):
        if self._ready:
            return
        ckpt = torch.load(self.ckpt_path, map_location="cuda", weights_only=False)
        args = ckpt.get("args", {})
        arch = args.get("arch", "hybrid_6c2a_128")
        in_c = int(args.get("in_c", 34))
        is_nhwc = arch.startswith("hybrid")

        state = ckpt["ema"] if (self.use_ema and "ema" in ckpt) else ckpt["model"]
        if any("smol_uv" in k for k in state.keys()):
            state = {k: v for k, v in state.items() if "smol_" not in k}
            arch_clean = arch.replace("_smol", "")
            if arch_clean == "hybrid_6c3a_160":
                from model import HybridConvAttnNet
                core = HybridConvAttnNet(in_c=in_c, c=160, n_conv=6, n_attn=3, heads=5, ffn=320, pol_d=64, smol_r=0, val_fc_d=192).cuda()
            elif arch_clean == "hybrid_6c3a_128":
                from model import HybridConvAttnNet
                core = HybridConvAttnNet(in_c=in_c, c=128, n_conv=6, n_attn=3, heads=4, ffn=256, pol_d=64, smol_r=0, val_fc_d=192).cuda()
            else:
                core = build_model(arch_clean, in_c=in_c).cuda()
            core.load_state_dict(state, strict=True)
        else:
            use_tac = bool(args.get("tac_aux", False)) or any("tac_head" in k for k in state.keys())
            use_opp = bool(args.get("opp_aux", False)) or any("opp_q" in k for k in state.keys())
            use_err = bool(args.get("err_head", False)) or any("err_head" in k for k in state.keys())
            use_st = bool(args.get("st_val_aux", False)) or any("st_val_head" in k for k in state.keys())
            use_fut2 = bool(args.get("fut2_aux", False)) or any("fut2_head" in k for k in state.keys())
            use_tac2 = bool(args.get("tac2_aux", False)) or any("tac2_head" in k for k in state.keys())
            use_hl = bool(args.get("hl_gauss", False)) or any("hl_val_head" in k for k in state.keys())
            use_gstem = bool(ckpt.get("global_stem", args.get("global_stem", False))) or any("gstem_fc1" in k for k in state.keys())
            use_x0 = bool(ckpt.get("x0_skips", args.get("x0_skips", False))) or any(
                k in ("conv_alpha", "conv_beta", "unet_gamma") for k in state.keys()
            )
            use_val_res = bool(ckpt.get("val_res", args.get("val_res", False))) or ("val_res_lambda" in state)
            use_relu2 = bool(ckpt.get("relu2_ffn", args.get("relu2_ffn", False))) or any(
                k.startswith("attns.") and k.endswith(".w1.weight") for k in state.keys()
            )
            pol_softcap = float(ckpt.get("pol_softcap", args.get("pol_softcap", 0.0)))
            use_unrect = bool(ckpt.get("unrect_conv", args.get("unrect_conv", False)))
            use_opt_pol = bool(args.get("opt_pol_aux", False)) or any("opt_pol_q" in k for k in state.keys())
            use_pv2 = bool(args.get("pv2_aux", False)) or any("pv2_q" in k for k in state.keys())
            use_opp3 = bool(args.get("opp3_aux", False)) or any("opp3_q" in k for k in state.keys())
            use_st4 = bool(args.get("st4_val_aux", False)) or any("st4_val_head" in k for k in state.keys())
            use_st20 = bool(args.get("st20_val_aux", False)) or any("st20_val_head" in k for k in state.keys())
            shared_smol_d = int(ckpt.get("shared_smol_d", args.get("shared_smol_d", 0)))
            if shared_smol_d == 0 and "smol_w.weight" in state:
                shared_smol_d = int(state["smol_w.weight"].shape[1])
            use_vglob = bool(ckpt.get("val_glob", args.get("val_glob", False))) or ("val_glob_fc.weight" in state)
            core = build_model(
                arch, in_c=in_c, use_tac_aux=use_tac, use_opp_aux=use_opp,
                use_err_head=use_err, use_st_val=use_st, use_fut2_aux=use_fut2, use_tac2_aux=use_tac2,
                use_hl_gauss=use_hl, global_stem=use_gstem,
                x0_skips=use_x0, val_res=use_val_res, relu2_ffn=use_relu2, pol_softcap=pol_softcap,
                unrect_conv=use_unrect, use_opt_pol_aux=use_opt_pol, use_pv2_aux=use_pv2,
                use_opp3_aux=use_opp3, use_st4_val=use_st4, use_st20_val=use_st20,
                shared_smol_d=shared_smol_d, val_glob=use_vglob,
            ).cuda()
            core.load_state_dict(state)
        infer_dtype = torch.float16 if (self.fp16 and not self.fp8) else torch.bfloat16
        has_err = bool(getattr(core, "use_err_head", False))
        core = core.eval()
        fuse_conv_bn_inplace(core)
        core = core.to(infer_dtype).eval()
        if is_nhwc:
            core = core.to(memory_format=torch.channels_last)
        if self.fp8:
            convert_to_fp8_infer(core, out_dtype=infer_dtype)
        elif self.int8:
            convert_to_int8_infer(core, quantize_w3=True)

        self.need_err = (self.use_unc_weight or self.cert_beta > 0.0) and has_err and hasattr(core, "forward_infer_full")
        self.need_cq_fpu = (self.cq_fpu_alpha > 0.0) and hasattr(core, "cq_q") and hasattr(core, "forward_infer_cq")
        unpacker = BitboardUnpacker(in_c=in_c).cuda()
        fused = FusedUciInfer(
            unpacker, core, is_nhwc, 1.0 / self.pst, 1.0 / self.vst,
            infer_dtype=infer_dtype, need_err=self.need_err, cq_pol_beta=self.cq_pol_beta,
            need_cq_fpu=self.need_cq_fpu,
        ).cuda().eval()
        if self.compile_graph:
            self.infer = torch.compile(fused, mode=("default" if self.int8 else "max-autotune-no-cudagraphs"))
        else:
            self.infer = fused
        mb = self.mb

        self.stream = torch.cuda.Stream()
        self.events = [torch.cuda.Event(), torch.cuda.Event()]

        self.h_b = [torch.empty((mb, PACKED_BYTES), dtype=torch.uint8, pin_memory=True) for _ in range(2)]
        self.h_li = [torch.empty((mb, UCI_MAX_LEGAL), dtype=torch.uint16, pin_memory=True) for _ in range(2)]
        self.h_lc = [torch.empty((mb,), dtype=torch.uint16, pin_memory=True) for _ in range(2)]
        self.h_lp = [torch.empty((mb, UCI_MAX_LEGAL), dtype=torch.float32, pin_memory=True) for _ in range(2)]
        self.h_wdl = [torch.empty((mb, 3), dtype=torch.float32, pin_memory=True) for _ in range(2)]
        self.h_mlh = [torch.empty((mb,), dtype=torch.float32, pin_memory=True) for _ in range(2)]
        self.h_err = [torch.empty((mb,), dtype=torch.float32, pin_memory=True) for _ in range(2)] if self.need_err else None
        self.h_cq = [torch.empty((mb, UCI_MAX_LEGAL), dtype=torch.int8, pin_memory=True) for _ in range(2)] if self.need_cq_fpu else None

        self.h_b_ptr = [t.data_ptr() for t in self.h_b]
        self.h_li_ptr = [t.data_ptr() for t in self.h_li]
        self.h_lc_ptr = [t.data_ptr() for t in self.h_lc]
        self.h_lp_ptr = [t.data_ptr() for t in self.h_lp]
        self.h_wdl_ptr = [t.data_ptr() for t in self.h_wdl]
        self.h_mlh_ptr = [t.data_ptr() for t in self.h_mlh]
        self.h_err_ptr = [t.data_ptr() for t in self.h_err] if self.h_err is not None else [0, 0]
        self.h_cq_ptr = [t.data_ptr() for t in self.h_cq] if self.h_cq is not None else [0, 0]

        self.d_b = [torch.empty((mb, PACKED_BYTES), dtype=torch.uint8, device="cuda") for _ in range(2)]
        self.d_li = [torch.empty((mb, UCI_MAX_LEGAL), dtype=torch.uint16, device="cuda") for _ in range(2)]
        self.d_lc = [torch.empty((mb,), dtype=torch.uint16, device="cuda") for _ in range(2)]

        self.graphs = [None, None]
        # Chunk D2H policy copies to <=64 rows (~55.8 KB) when mb > 96 to stay on CUDA's fast DMA path (-71us/batch at B=128!)
        lp_chunk = 64 if mb > 96 else mb
        with torch.cuda.stream(self.stream), torch.no_grad():
            for s in range(2):
                self.h_b[s].zero_()
                self.h_li[s].zero_()
                self.h_lc[s].fill_(1)
                self.d_b[s].zero_()
                self.d_li[s].zero_()
                self.d_lc[s].fill_(1)
            for _ in range(5):
                _ = self.infer(self.d_b[0], self.d_li[0], self.d_lc[0])
            self.stream.synchronize()
            if self.compile_graph:
                for s in range(2):
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, stream=self.stream):
                        self.d_b[s].copy_(self.h_b[s], non_blocking=True)
                        self.d_li[s].copy_(self.h_li[s], non_blocking=True)
                        self.d_lc[s].copy_(self.h_lc[s], non_blocking=True)
                        if self.need_cq_fpu:
                            if self.need_err:
                                lp, wdl, mlh, err_sig, cq_i8 = self.infer(self.d_b[s], self.d_li[s], self.d_lc[s])
                                self.h_err[s].copy_(err_sig, non_blocking=True)
                            else:
                                lp, wdl, mlh, cq_i8 = self.infer(self.d_b[s], self.d_li[s], self.d_lc[s])
                            for off in range(0, mb, lp_chunk):
                                end = min(mb, off + lp_chunk)
                                self.h_lp[s][off:end].copy_(lp[off:end], non_blocking=True)
                            self.h_wdl[s].copy_(wdl, non_blocking=True)
                            self.h_mlh[s].copy_(mlh, non_blocking=True)
                            self.h_cq[s].copy_(cq_i8, non_blocking=True)
                        elif self.need_err:
                            lp, wdl, mlh, err_sig = self.infer(self.d_b[s], self.d_li[s], self.d_lc[s])
                            for off in range(0, mb, lp_chunk):
                                end = min(mb, off + lp_chunk)
                                self.h_lp[s][off:end].copy_(lp[off:end], non_blocking=True)
                            self.h_wdl[s].copy_(wdl, non_blocking=True)
                            self.h_mlh[s].copy_(mlh, non_blocking=True)
                            self.h_err[s].copy_(err_sig, non_blocking=True)
                        else:
                            lp, wdl, mlh = self.infer(self.d_b[s], self.d_li[s], self.d_lc[s])
                            for off in range(0, mb, lp_chunk):
                                end = min(mb, off + lp_chunk)
                                self.h_lp[s][off:end].copy_(lp[off:end], non_blocking=True)
                            self.h_wdl[s].copy_(wdl, non_blocking=True)
                            self.h_mlh[s].copy_(mlh, non_blocking=True)
                    self.graphs[s] = g
                self.stream.synchronize()

        self.lib = load_uci_lib(self.lib_path)
        cfg = UciConfig(
            cpuct=self.cpuct, cpuct_root=self.cpuct_root,
            cpuct_base=self.cpuct_base, cpuct_factor=self.cpuct_factor,
            fpu_red=self.fpu_red, fpu_red_root=self.fpu_red_root,
            soft_beta=self.soft_beta, ro_q_weight=self.ro_q_weight, ro_lcb_k=self.ro_lcb_k,
            spf=1.33, minibatch=mb, max_coll=self.max_coll,
            use_cache=1 if self.use_cache else 0,
            compute_tac=1 if in_c == 53 else 0,
            use_dag=self.dag_mode,
            use_unc_weight=1 if (self.use_unc_weight and has_err) else 0,
            unc_mid=0.215, unc_slope=25.0, unc_base=0.54, unc_scale=0.65, unc_cap=1.22,
            depth_alpha=self.depth_alpha,
            cert_beta=self.cert_beta,
            vl_q=self.vl_q,
            pst_root=self.pst_root,
            pst=self.pst,
            puct_v_scale=self.puct_v_scale,
            puct_v_prior_w=self.puct_v_prior_w,
            prior_damp_beta=self.prior_damp_beta,
            prior_damp_margin=self.prior_damp_margin,
            prior_damp_min_visits=self.prior_damp_min_visits,
            prior_damp_ramp_k=self.prior_damp_ramp_k,
            prior_damp_floor=self.prior_damp_floor,
            fresh_ro_min_share=self.fresh_ro_min_share,
            fresh_ro_max_leader_share=self.fresh_ro_max_leader_share,
            fresh_ro_min_q_margin=self.fresh_ro_min_q_margin,
            fresh_ro_min_nodes=self.fresh_ro_min_nodes,
            dyn_coll_min=self.dyn_coll_min,
            dyn_coll_max=self.dyn_coll_max,
            max_ooo_mult=self.max_ooo_mult,
            mlh_quad=self.mlh_quad,
            mlh_thresh=self.mlh_thresh,
            mlh_max_eff=self.mlh_max_eff,
            mlh_slope=self.mlh_slope,
            cq_fpu_alpha=self.cq_fpu_alpha if self.need_cq_fpu else 0.0,
            cq_fpu_mode=self.cq_fpu_mode,
        )
        self.eng = self.lib.uci_create(ctypes.byref(cfg))
        self.stm_white = True
        self.log_pace = 1.00  # Exact OpenBench SPRT-B init_log_pace!
        self.summary_u32 = (ctypes.c_uint32 * 3)()
        self.summary_f32 = (ctypes.c_float * 4)()
        self.summary_i32 = (ctypes.c_int * 3)()
        self.stats_u64 = (ctypes.c_uint64 * 10)()
        self.root_visits_u32 = (ctypes.c_uint32 * UCI_MAX_LEGAL)()
        self._ready = True

    def _launch_gpu(self, slot: int, B: int):
        g = self.graphs[slot]
        if g is not None:
            g.replay()
            self.events[slot].record(self.stream)
            return
        with torch.no_grad():
            self.d_b[slot].copy_(self.h_b[slot], non_blocking=True)
            self.d_li[slot].copy_(self.h_li[slot], non_blocking=True)
            self.d_lc[slot].copy_(self.h_lc[slot], non_blocking=True)
            if self.need_cq_fpu:
                if self.need_err:
                    lp, wdl, mlh, err_sig, cq_i8 = self.infer(self.d_b[slot], self.d_li[slot], self.d_lc[slot])
                    self.h_err[slot][:B].copy_(err_sig[:B], non_blocking=True)
                else:
                    lp, wdl, mlh, cq_i8 = self.infer(self.d_b[slot], self.d_li[slot], self.d_lc[slot])
                self.h_lp[slot][:B].copy_(lp[:B], non_blocking=True)
                self.h_wdl[slot][:B].copy_(wdl[:B], non_blocking=True)
                self.h_mlh[slot][:B].copy_(mlh[:B], non_blocking=True)
                self.h_cq[slot][:B].copy_(cq_i8[:B], non_blocking=True)
            elif self.need_err:
                lp, wdl, mlh, err_sig = self.infer(self.d_b[slot], self.d_li[slot], self.d_lc[slot])
                self.h_lp[slot][:B].copy_(lp[:B], non_blocking=True)
                self.h_wdl[slot][:B].copy_(wdl[:B], non_blocking=True)
                self.h_mlh[slot][:B].copy_(mlh[:B], non_blocking=True)
                self.h_err[slot][:B].copy_(err_sig[:B], non_blocking=True)
            else:
                lp, wdl, mlh = self.infer(self.d_b[slot], self.d_li[slot], self.d_lc[slot])
                self.h_lp[slot][:B].copy_(lp[:B], non_blocking=True)
                self.h_wdl[slot][:B].copy_(wdl[:B], non_blocking=True)
                self.h_mlh[slot][:B].copy_(mlh[:B], non_blocking=True)
            self.events[slot].record(self.stream)

    def _err_ptr(self, slot: int) -> int:
        return self.h_err_ptr[slot]

    def _finish_slot(self, slot: int, B: int):
        if self.telemetry:
            tw0 = time.perf_counter()
            self.events[slot].synchronize()
            tw1 = time.perf_counter()
            if self.need_cq_fpu and hasattr(self.lib, "uci_scatter_batch_cq"):
                self.lib.uci_scatter_batch_cq(
                    self.eng, slot, B,
                    self.h_lp_ptr[slot], self.h_wdl_ptr[slot],
                    self.h_mlh_ptr[slot], self.h_err_ptr[slot], self.h_cq_ptr[slot],
                )
            else:
                self.lib.uci_scatter_batch(
                    self.eng, slot, B,
                    self.h_lp_ptr[slot], self.h_wdl_ptr[slot],
                    self.h_mlh_ptr[slot], self.h_err_ptr[slot],
                )
            tw2 = time.perf_counter()
            self._t_gpuw += (tw1 - tw0)
            self._t_scat += (tw2 - tw1)
            return
        self.events[slot].synchronize()
        if self.need_cq_fpu and hasattr(self.lib, "uci_scatter_batch_cq"):
            self.lib.uci_scatter_batch_cq(
                self.eng, slot, B,
                self.h_lp_ptr[slot], self.h_wdl_ptr[slot],
                self.h_mlh_ptr[slot], self.h_err_ptr[slot], self.h_cq_ptr[slot],
            )
        else:
            self.lib.uci_scatter_batch(
                self.eng, slot, B,
                self.h_lp_ptr[slot], self.h_wdl_ptr[slot],
                self.h_mlh_ptr[slot], self.h_err_ptr[slot],
            )

    def _summary(self):
        self.lib.uci_get_summary(self.eng, self.summary_u32, self.summary_f32, self.summary_i32)
        return (
            int(self.summary_u32[0]), int(self.summary_u32[1]), int(self.summary_u32[2]),
            float(self.summary_f32[0]), float(self.summary_f32[1]), float(self.summary_f32[2]), float(self.summary_f32[3]),
            int(self.summary_i32[0]), int(self.summary_i32[1]), int(self.summary_i32[2]),
        )

    def _root_meta(self) -> tuple[int, float]:
        if hasattr(self.lib, "uci_get_root_meta"):
            pc = ctypes.c_int(32)
            mlh = ctypes.c_float(-1.0)
            self.lib.uci_get_root_meta(self.eng, ctypes.byref(pc), ctypes.byref(mlh))
            return int(pc.value), float(mlh.value)
        return 32, -1.0

    def _root_conflict(self, n1: int, n2: int, q1: float, q2: float) -> bool:
        if q2 > q1 + 0.015 and n2 >= 0.15 * max(1, n1):
            return True
        if hasattr(self.lib, "uci_get_root_conflict"):
            return bool(self.lib.uci_get_root_conflict(self.eng))
        return False

    def _apply_tm_smooth(self, raw_base_ms: float, usable: float, init_v: int) -> float:
        equiv_init_ms = 1000.0 * float(init_v) / max(30000.0, self.nps_ema)
        total_eq_ms = raw_base_ms / max(0.35, 1.0 - self.reuse_ema)
        hi_ms = min(usable * 0.42, 1.60 * raw_base_ms)
        lo_ms = min(hi_ms, min(raw_base_ms, max(45.0, 0.35 * raw_base_ms)))
        return max(lo_ms, min(hi_ms, total_eq_ms - 0.70 * equiv_init_ms))

    def _calc_phase_v2_budget(self, usable: float, inc: float, pc: int, raw_mlh: float) -> tuple[float, float]:
        if raw_mlh >= 0.0:
            mlh_plies = max(16.0, min(90.0, raw_mlh * 100.0))
            eff_div = 0.55 * self.tm_div + 0.45 * (mlh_plies * 0.50)
            eff_div = max(10.0, min(22.0, eff_div))
        else:
            eff_div = max(10.0, min(22.0, self.tm_div))
        base_ms = usable / eff_div + 0.90 * inc
        if pc >= 28 and self.move_num < 8:
            phase_mult = 0.55 + 0.45 * (self.move_num / 8.0)
        elif pc >= 28:
            phase_mult = 1.00
        elif pc == 27:
            phase_mult = 1.06
        elif pc >= 12:
            phase_mult = 1.12
        elif pc == 11:
            phase_mult = 0.985
        else:
            phase_mult = 0.85
        base_ms = base_ms * phase_mult
        base_ms = min(base_ms, usable * 0.42)
        hard_ms = min(usable * 0.50, base_ms * 2.40)
        return base_ms, hard_ms

    def search(self, max_nodes: int = 0, movetime_ms: int = 0, wtime: int = 0, btime: int = 0,
               winc: int = 0, binc: int = 0):
        t0 = time.perf_counter()
        if self.telemetry:
            self.lib.uci_get_stats_ex(self.eng, self.stats_u64)
            st0 = [int(self.stats_u64[k]) for k in range(10)]
            self._t_gath = 0.0
            self._t_gpuw = 0.0
            self._t_scat = 0.0
            smart_pruned = 0
        init_sum = self._summary()
        init_v = init_sum[0]
        init_q1 = init_sum[3]
        init_best = init_sum[7]
        init_nc = init_sum[8]
        init_mate = init_sum[9]

        root_pc = 32
        root_mlh = -1.0
        if self.tm_phase_v2:
            root_pc, root_mlh = self._root_meta()

        pos_ms = self._pos_ms
        self._pos_ms = 0.0
        timed = (max_nodes <= 0)
        usable = 0.0
        inc = 0.0
        mlh_resolved = (root_mlh >= 0.0)
        if movetime_ms > 0:
            base_ms = float(max(5.0, movetime_ms - 40.0 - pos_ms))
            hard_ms = base_ms
            adaptive = False
        elif timed:
            rem = float(wtime if self.stm_white else btime)
            inc = float(winc if self.stm_white else binc)
            overhead = self.tm_overhead
            usable = max(5.0, rem - overhead - pos_ms)
            if self.tm_phase_v2:
                base_ms, hard_ms = self._calc_phase_v2_budget(usable, inc, root_pc, root_mlh)
            else:
                base_ms = usable / self.tm_div + 0.90 * inc
                if self.tm_open_curve and self.move_num < 10:
                    open_mult = 0.50 + 0.05 * self.move_num
                    base_ms = base_ms * open_mult
                elif self.tm_mid_boost > 0.0 and usable > 800.0:
                    if 14 <= self.move_num <= 34:
                        base_ms = base_ms * (1.0 + self.tm_mid_boost)
                    elif self.move_num >= 38:
                        base_ms = base_ms * max(0.75, 1.0 - 0.60 * self.tm_mid_boost)
                base_ms = min(base_ms, usable * 0.42)
                hard_ms = min(usable * 0.50, base_ms * 2.40)
            adaptive = True
        else:
            base_ms = 1e9
            hard_ms = 1e9
            adaptive = False

        raw_base_ms = base_ms
        if adaptive and self.tm_smooth:
            base_ms = self._apply_tm_smooth(raw_base_ms, usable, init_v)
            hard_ms = min(usable * 0.50, max(raw_base_ms, base_ms) * 2.40)

        target_ms = base_ms
        last_best = init_best if init_v >= 64 else -1
        flips = 0
        # Minimum verification window prevents premature reused-tree blunders!
        sp_tol_ms = min(hard_ms, max(self.sp_tol_ms, self.sp_min_frac * base_ms)) if self.tm_smooth else max(self.sp_tol_ms, self.sp_min_frac * base_ms)
        kld_prev_p: list[float] | None = None
        kld_prev_v = 0
        kld_prev_q1 = init_q1

        use_async = (self.async_pipe and timed)
        first_sync_pending = (self.sync_first_batch and use_async and init_nc == 0)
        inflight_slot = -1
        inflight_B = 0
        cur_slot = 0

        h_b_ptr = self.h_b_ptr
        h_li_ptr = self.h_li_ptr
        h_lc_ptr = self.h_lc_ptr
        h_lp_ptr = self.h_lp_ptr
        h_wdl_ptr = self.h_wdl_ptr
        h_mlh_ptr = self.h_mlh_ptr
        h_err_ptr = self.h_err_ptr
        gather_fn = self.lib.uci_gather_batch
        scatter_fn = self.lib.uci_scatter_batch
        eng = self.eng
        graphs = self.graphs
        events = self.events
        stream = self.stream
        tel = self.telemetry

        with torch.cuda.stream(stream):
          try:
            # Instant exit if reused root is already expanded & guarded with forced single move or proven mate
            instant_done = (init_nc == 1) or (init_mate != 0 and init_v >= 1)
            while not instant_done:
                if max_nodes > 0:
                    total_v = self._summary()[0]
                    if max_nodes == 1 and total_v >= 1:
                        break
                    rem_n = max_nodes - total_v
                    if rem_n <= 0:
                        break
                    batch_lim = min(self.mb, rem_n)
                else:
                    batch_lim = self.mb

                if tel:
                    tg0 = time.perf_counter()
                B = gather_fn(eng, cur_slot, batch_lim, h_b_ptr[cur_slot], h_li_ptr[cur_slot], h_lc_ptr[cur_slot])
                if tel:
                    self._t_gath += (time.perf_counter() - tg0)

                if first_sync_pending:
                    first_sync_pending = False
                    if B > 0:
                        g = graphs[cur_slot]
                        if g is not None:
                            g.replay()
                            events[cur_slot].record(stream)
                        else:
                            self._launch_gpu(cur_slot, B)
                        self._finish_slot(cur_slot, B)
                        cur_slot ^= 1
                    else:
                        scatter_fn(eng, cur_slot, 0, h_lp_ptr[cur_slot], h_wdl_ptr[cur_slot], h_mlh_ptr[cur_slot], h_err_ptr[cur_slot])
                elif use_async:
                    if B > 0:
                        g = graphs[cur_slot]
                        if g is not None:
                            g.replay()
                            events[cur_slot].record(stream)
                        else:
                            self._launch_gpu(cur_slot, B)
                    if inflight_slot >= 0:
                        self._finish_slot(inflight_slot, inflight_B)
                        inflight_slot = -1
                        inflight_B = 0
                    if B > 0:
                        inflight_slot = cur_slot
                        inflight_B = B
                        cur_slot ^= 1
                    else:
                        scatter_fn(eng, cur_slot, 0, h_lp_ptr[cur_slot], h_wdl_ptr[cur_slot], h_mlh_ptr[cur_slot], h_err_ptr[cur_slot])
                else:
                    if B > 0:
                        g = graphs[0]
                        if g is not None:
                            g.replay()
                            events[0].record(stream)
                        else:
                            self._launch_gpu(0, B)
                        self._finish_slot(0, B)
                    else:
                        scatter_fn(eng, 0, 0, h_lp_ptr[0], h_wdl_ptr[0], h_mlh_ptr[0], h_err_ptr[0])

                el_ms = (time.perf_counter() - t0) * 1000.0
                root_v, n1, n2, q1, q2, d1, mlh, best_m, nc, mate_m = self._summary()

                if adaptive and self.tm_phase_v2 and (not mlh_resolved) and nc > 0:
                    mlh_resolved = True
                    raw_base_ms, hard_ms = self._calc_phase_v2_budget(usable, inc, root_pc, mlh)
                    if self.tm_smooth:
                        base_ms = self._apply_tm_smooth(raw_base_ms, usable, init_v)
                        hard_ms = min(usable * 0.50, max(raw_base_ms, base_ms) * 2.40)
                        sp_tol_ms = min(hard_ms, max(45.0, self.sp_min_frac * base_ms))
                    else:
                        base_ms = raw_base_ms
                        sp_tol_ms = max(45.0, self.sp_min_frac * base_ms)

                if nc == 1 or (mate_m != 0 and root_v >= 1):
                    break
                if max_nodes > 0:
                    if root_v >= max_nodes:
                        break
                    continue

                if best_m != last_best and last_best != -1 and root_v > init_v + 256:
                    flips += 1
                last_best = best_m

                if el_ms >= hard_ms:
                    break

                new_v = max(0, root_v - init_v)
                kld_stop = False
                if adaptive and self.kld_min_gain > 0.0 and nc > 1 and new_v >= 6000:
                    if kld_prev_p is None or (new_v - kld_prev_v) >= self.kld_interval:
                        if hasattr(self.lib, "uci_get_root_visits"):
                            knc = self.lib.uci_get_root_visits(self.eng, self.root_visits_u32, UCI_MAX_LEGAL)
                            if knc > 1:
                                p_now, kld_gain = compute_kld_gain(
                                    kld_prev_p, self.root_visits_u32[:knc], new_v - kld_prev_v
                                )
                                if p_now is not None:
                                    if kld_prev_p is not None and kld_gain < self.kld_min_gain:
                                        q_drop_init = max(0.0, init_q1 - q1) if init_v >= 64 else 0.0
                                        q_drop = max(q_drop_init, max(0.0, kld_prev_q1 - q1))
                                        no_conflict = (q2 <= q1 + 0.015) and (not self._root_conflict(n1, n2, q1, q2))
                                        if (flips == 0 and q_drop < 0.025 and
                                                el_ms >= max(sp_tol_ms, 0.45 * base_ms) and no_conflict):
                                            kld_stop = True
                                    kld_prev_p = p_now
                                    kld_prev_v = new_v
                                    kld_prev_q1 = q1

                if adaptive and el_ms >= sp_tol_ms and root_v >= 64:
                    ratio = n2 / max(1.0, float(n1))
                    q_gap = max(0.0, q1 - q2)
                    if init_v >= 64:
                        q_surprise = abs(q1 - init_q1) if self.tm_phase_v2 else max(0.0, init_q1 - q1)
                    else:
                        q_surprise = 0.0
                    # SPRT-B difficulty + tactical-surprise extension
                    diff = 0.70 + 1.15 * min(1.0, ratio / 0.55) + 0.45 * math.exp(-q_gap / 0.035) + 0.25 * min(2, flips)
                    if q_surprise > 0.03:
                        diff += min(0.60, 4.0 * q_surprise)
                    q_comp = 0.22 if (self.tm_phase_v2 and root_pc >= 12) else 0.35
                    diff *= (1.0 - q_comp * q1 * q1)
                    nq_conflict = self._root_conflict(n1, n2, q1, q2) if self.tm_smooth else False
                    if nq_conflict:
                        diff *= 1.35
                    diff = max(0.55, min(2.35, diff))
                    pace_mult = math.exp(0.20 * (self.log_pace - 1.00))
                    target_ms = min(hard_ms, base_ms * diff * pace_mult)

                    if el_ms >= target_ms:
                        break

                    if kld_stop:
                        if self.telemetry:
                            smart_pruned = 2
                        break

                    # Fixed SmartPruning: never double-shrink against reused tree; require >=8000 new nodes
                    if self.spf > 0.0 and not nq_conflict:
                        nps_est = max(10000.0, (new_v / max(1e-4, el_ms / 1000.0)))
                        sp_budget_ms = max(target_ms, 0.90 * base_ms)
                        rem_ms = max(0.0, sp_budget_ms - el_ms)
                        rem_nodes_est = nps_est * (rem_ms / 1000.0)
                        q_safe = (flips == 0) and (q_surprise < 0.025) and (q_gap > self.sp_q_gap)
                        if new_v >= self.sp_min_nodes and q_safe and n1 - n2 > rem_nodes_est / self.spf and n1 >= 64:
                            if self.telemetry:
                                smart_pruned = 1
                            break
                elif kld_stop:
                    if self.telemetry:
                        smart_pruned = 2
                    break
          finally:
            if inflight_slot >= 0:
                self._finish_slot(inflight_slot, inflight_B)
                inflight_slot = -1

        el_s = max(1e-4, time.perf_counter() - t0)
        root_v = self._summary()[0]
        if timed and adaptive and raw_base_ms > 1.0:
            if self.tm_smooth:
                self.reuse_ema = 0.85 * self.reuse_ema + 0.15 * min(0.75, init_v / max(1, root_v))
                new_v_final = max(0, root_v - init_v)
                if el_s >= 0.020 and new_v_final >= 500:
                    cur_nps = max(10000.0, min(2000000.0, new_v_final / el_s))
                    self.nps_ema = 0.80 * self.nps_ema + 0.20 * cur_nps
            if self.tm_phase_v2:
                if not (root_pc >= 28 and self.move_num < 8):
                    used_ratio = (el_s * 1000.0) / raw_base_ms
                    self.log_pace = max(0.3, min(2.0, self.log_pace - 0.08 * math.log(max(0.45, min(1.80, used_ratio)))))
            elif (not self.tm_open_curve or self.move_num >= 10):
                used_ratio = (el_s * 1000.0) / raw_base_ms
                self.log_pace = max(0.3, min(2.0, self.log_pace - 0.12 * math.log(max(0.2, min(3.0, used_ratio)))))
        self.move_num += 1

        out_uci = ctypes.create_string_buffer(16)
        out_cp = ctypes.c_int(0)
        out_depth = ctypes.c_int(1)
        self.lib.uci_get_best(self.eng, out_uci, ctypes.byref(out_cp), ctypes.byref(out_depth))
        nps = int(max(1, root_v - init_v) / el_s)
        mv = out_uci.value.decode()
        print(f"info depth {out_depth.value} nodes {root_v} nps {nps} time {int(el_s*1000)} score cp {out_cp.value} pv {mv}", flush=True)
        if self.telemetry:
            self.lib.uci_get_stats_ex(self.eng, self.stats_u64)
            st1 = [int(self.stats_u64[k]) for k in range(10)]
            d = [st1[k] - st0[k] for k in range(10)]
            nb = max(1, d[4])
            fill = 100.0 * d[5] / (nb * self.mb)
            coll_b = d[6] / nb
            avg_d = d[8] / max(1, d[9])
            reuse = 100.0 * init_v / max(1, root_v)
            ch_pct = 100.0 * d[0] / max(1, d[1])
            print(
                f"info string tel batches={d[4]} fill={fill:.1f}% coll/b={coll_b:.1f} depth={avg_d:.1f} "
                f"reuse={reuse:.1f}% cache={ch_pct:.1f}% dag={d[2]} fskip={d[3]} sp={smart_pruned} "
                f"ms(g={self._t_gath*1000:.1f} w={self._t_gpuw*1000:.1f} s={self._t_scat*1000:.1f})",
                flush=True,
            )
        print(f"bestmove {mv}", flush=True)

    def run_uci(self):
        for raw in sys.stdin:
            line = raw.strip()
            if not line:
                continue
            parts = line.split()
            cmd = parts[0]
            if cmd == "uci":
                print("id name nano-chesszero-NativeCUDA-v9-DAG", flush=True)
                print("id author nano-chesszero", flush=True)
                print("uciok", flush=True)
            elif cmd == "isready":
                self._ensure_ready()
                print("readyok", flush=True)
            elif cmd == "ucinewgame":
                self._ensure_ready()
                self.lib.uci_newgame(self.eng)
                self.log_pace = 1.00
                self.move_num = 0
                self.reuse_ema = 0.30
                self.nps_ema = 160000.0
            elif cmd == "position":
                self._ensure_ready()
                fen = "startpos"
                moves = ""
                if "moves" in parts:
                    mi = parts.index("moves")
                    moves = " ".join(parts[mi + 1:])
                    head = parts[1:mi]
                else:
                    head = parts[1:]
                if head and head[0] == "fen":
                    fen = " ".join(head[1:])
                elif head and head[0] == "startpos":
                    fen = "startpos"
                if fen == "startpos":
                    start_w = True
                else:
                    ftoks = fen.split()
                    start_w = (len(ftoks) < 2 or ftoks[1] == "w")
                n_mv = len(moves.split()) if moves else 0
                self.stm_white = start_w if (n_mv % 2 == 0) else (not start_w)
                tp0 = time.perf_counter()
                self.lib.uci_set_position(self.eng, fen.encode(), moves.encode())
                self._pos_ms = (time.perf_counter() - tp0) * 1000.0
            elif cmd == "go":
                kw = {}
                i = 1
                while i < len(parts):
                    k = parts[i]
                    if k in ("nodes", "movetime", "wtime", "btime", "winc", "binc") and i + 1 < len(parts):
                        kw[k] = int(parts[i + 1])
                        i += 2
                    else:
                        i += 1
                self.search(
                    max_nodes=kw.get("nodes", 0),
                    movetime_ms=kw.get("movetime", 0),
                    wtime=kw.get("wtime", 0),
                    btime=kw.get("btime", 0),
                    winc=kw.get("winc", 0),
                    binc=kw.get("binc", 0),
                )
            elif cmd == "quit":
                break
        if self.eng:
            self.lib.uci_destroy(self.eng)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--lib-path", type=str, default=None, help="Optional path to libucimcts .so for A/B testing")
    ap.add_argument("--latest", action="store_true")
    ap.add_argument("--minibatch", type=int, default=128)
    ap.add_argument("--max-coll", type=int, default=0)
    ap.add_argument("--pst", type=float, default=1.30)
    ap.add_argument("--vst", type=float, default=0.70)
    ap.add_argument("--pst-root", type=float, default=0.0, help="Root policy softmax temperature (0=use pst)")
    ap.add_argument("--vl-q", type=float, default=0.0, help="Q virtual loss penalty (0=Lc0 visit-only VL)")
    ap.add_argument("--cpuct", type=float, default=1.85)
    ap.add_argument("--cpuct-root", type=float, default=1.85)
    ap.add_argument("--cpuct-base", type=float, default=38739.0)
    ap.add_argument("--cpuct-factor", type=float, default=2.0)
    ap.add_argument("--fpu-red", type=float, default=0.20)
    ap.add_argument("--fpu-red-root", type=float, default=0.10)
    ap.add_argument("--soft-beta", type=float, default=0.0)
    ap.add_argument("--ro-q-weight", type=float, default=0.0)
    ap.add_argument("--ro-lcb-k", type=float, default=0.7)
    ap.add_argument("--unc-weight", action="store_true")
    ap.add_argument("--no-unc-weight", action="store_true")
    ap.add_argument("--depth-alpha", type=float, default=0.35)
    ap.add_argument("--cert-beta", type=float, default=0.0)
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--fp8", action="store_true")
    ap.add_argument("--int8", action="store_true", help="Use fused Triton W8A8 INT8 attention encoder inference")
    ap.add_argument("--spf", type=float, default=1.50)
    ap.add_argument("--sp-min-frac", type=float, default=0.38)
    ap.add_argument("--sp-min-nodes", type=int, default=14000)
    ap.add_argument("--tm-div", type=float, default=15.5)
    ap.add_argument("--tm-overhead", type=float, default=45.0)
    ap.add_argument("--dag-mode", type=int, default=1, help="0=tree, 1=DAG, 2=DAG+catchup")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--no-dag", action="store_true")
    ap.add_argument("--no-async", action="store_true")
    ap.add_argument("--sync-first-batch", action="store_true", help="Synchronously expand unexpanded root before async pipelining")
    ap.add_argument("--telemetry", action="store_true")
    ap.add_argument("--tm-open-curve", action="store_true", help="Enable opening time ramp (now default)")
    ap.add_argument("--no-tm-open-curve", action="store_true", help="Disable default opening time ramp")
    ap.add_argument("--tm-phase-v2", action="store_true", help="Opt-in phase/MLH-aware TM v2 (default OFF)")
    ap.add_argument("--puct-v-scale", type=float, default=0.0, help="Variance-aware PUCT scale (0=OFF)")
    ap.add_argument("--puct-v-prior-w", type=float, default=2.0, help="Variance-aware PUCT prior weight")
    ap.add_argument("--tm-smooth", action="store_true", help="Opt-in Lc0 Smooth reuse-compensated TM + N-vs-Q conflict extension (default OFF)")
    ap.add_argument("--kld-min-gain", type=float, default=0.0, help="Opt-in Lc0 KLDGain quiet-position early stopping min gain (0=OFF)")
    ap.add_argument("--kld-interval", type=int, default=1500, help="KLDGain visit check interval")
    ap.add_argument("--prior-damp-beta", type=float, default=0.0, help="Opt-in Tilps/lc0 prior_damp_blunder beta (0=OFF; Lc0 default 8.0)")
    ap.add_argument("--prior-damp-margin", type=float, default=0.08, help="prior_damp_blunder Q dead-zone margin below visit leader")
    ap.add_argument("--prior-damp-min-visits", type=int, default=8, help="prior_damp_blunder min visits gate")
    ap.add_argument("--prior-damp-ramp-k", type=float, default=24.0, help="prior_damp_blunder maturity ramp half-saturation visits")
    ap.add_argument("--prior-damp-floor", type=float, default=0.05, help="prior_damp_blunder minimum prior multiplier floor")
    ap.add_argument("--fresh-visit-readout", action="store_true", help="Enable Tilps/lc0 fresh_visit_readout with Lc0 defaults (min_share=0.65)")
    ap.add_argument("--fresh-ro-min-share", type=float, default=0.0, help="fresh_visit_readout min challenger fresh share (0=OFF unless --fresh-visit-readout)")
    ap.add_argument("--fresh-ro-max-leader-share", type=float, default=0.10, help="fresh_visit_readout max stale-leader fresh share")
    ap.add_argument("--fresh-ro-min-q-margin", type=float, default=0.015, help="fresh_visit_readout min Q advantage over stale leader")
    ap.add_argument("--fresh-ro-min-nodes", type=int, default=64, help="fresh_visit_readout min fresh visits on move and challenger")
    ap.add_argument("--cq-pol-beta", type=float, default=0.0, help="Opt-in child_q logit bonus added onto legal policy logits before softmax (0=OFF)")
    ap.add_argument("--sp-tol-ms", type=float, default=45.0, help="Minimum ms floor before SmartPruning/early stop (default 45.0)")
    ap.add_argument("--sp-q-gap", type=float, default=0.03, help="Minimum Q gap required for SmartPruning (default 0.03)")
    ap.add_argument("--tm-mid-boost", type=float, default=0.0, help="Opt-in middlegame clock boost (moves 15-35 +, moves 39+ -; 0=OFF)")
    ap.add_argument("--dyn-coll-min", type=int, default=0, help="Opt-in Lc0 MaxCollisionVisitsScaling min collisions at small trees (0=OFF)")
    ap.add_argument("--dyn-coll-max", type=int, default=384, help="MaxCollisionVisitsScaling max collisions at deep trees (default 384)")
    ap.add_argument("--max-ooo-mult", type=int, default=0, help="Opt-in cap on resolved_cnt <= max_ooo_mult * target_b per gather (0=OFF)")
    ap.add_argument("--mlh-quad", type=float, default=0.0, help="Opt-in Lc0 MovesLeftQuadraticFactor (0=OFF; e.g. 1.0)")
    ap.add_argument("--mlh-thresh", type=float, default=0.50, help="MovesLeftQuadraticFactor |Q| threshold (default 0.50)")
    ap.add_argument("--mlh-max-eff", type=float, default=0.025, help="MovesLeftQuadraticFactor max Q adjustment (default 0.025)")
    ap.add_argument("--mlh-slope", type=float, default=0.15, help="MovesLeftQuadraticFactor slope on normalized mlh diff (default 0.15)")
    ap.add_argument("--cq-fpu-alpha", type=float, default=0.0, help="Opt-in child_q FPU tilt/penalty weight (0=OFF; e.g. 0.20)")
    ap.add_argument("--cq-fpu-mode", type=int, default=0, help="child_q FPU mode: 0=blend, 1=penalty-only below (parent_q-0.08)")
    args = ap.parse_args()
    fresh_ro_min_share = args.fresh_ro_min_share if args.fresh_ro_min_share > 0.0 else (0.65 if args.fresh_visit_readout else 0.0)
    runner = NativeUciRunner(
        args.ckpt, use_ema=(not args.latest), minibatch=args.minibatch,
        pst=args.pst, vst=args.vst, cpuct=args.cpuct, cpuct_root=args.cpuct_root,
        cpuct_base=args.cpuct_base, cpuct_factor=args.cpuct_factor,
        fpu_red=args.fpu_red, fpu_red_root=args.fpu_red_root,
        soft_beta=args.soft_beta, ro_q_weight=args.ro_q_weight,
        ro_lcb_k=args.ro_lcb_k, max_coll=args.max_coll,
        use_cache=(not args.no_cache), use_dag=(not args.no_dag), async_pipe=(not args.no_async),
        use_unc_weight=(args.unc_weight and not args.no_unc_weight), depth_alpha=args.depth_alpha,
        cert_beta=args.cert_beta, fp16=(args.fp16 and not args.bf16), fp8=args.fp8, int8=args.int8,
        spf=args.spf, sp_min_frac=args.sp_min_frac,
        tm_div=args.tm_div, tm_overhead=args.tm_overhead, sp_min_nodes=args.sp_min_nodes,
        dag_mode=args.dag_mode, telemetry=args.telemetry, tm_open_curve=(not args.no_tm_open_curve),
        tm_phase_v2=args.tm_phase_v2,
        lib_path=args.lib_path, vl_q=args.vl_q, pst_root=args.pst_root,
        sync_first_batch=args.sync_first_batch,
        puct_v_scale=args.puct_v_scale, puct_v_prior_w=args.puct_v_prior_w,
        tm_smooth=args.tm_smooth, kld_min_gain=args.kld_min_gain, kld_interval=args.kld_interval,
        prior_damp_beta=args.prior_damp_beta, prior_damp_margin=args.prior_damp_margin,
        prior_damp_min_visits=args.prior_damp_min_visits, prior_damp_ramp_k=args.prior_damp_ramp_k,
        prior_damp_floor=args.prior_damp_floor,
        fresh_ro_min_share=fresh_ro_min_share,
        fresh_ro_max_leader_share=args.fresh_ro_max_leader_share,
        fresh_ro_min_q_margin=args.fresh_ro_min_q_margin,
        fresh_ro_min_nodes=args.fresh_ro_min_nodes,
        cq_pol_beta=args.cq_pol_beta,
        sp_tol_ms=args.sp_tol_ms,
        sp_q_gap=args.sp_q_gap,
        tm_mid_boost=args.tm_mid_boost,
        dyn_coll_min=args.dyn_coll_min,
        dyn_coll_max=args.dyn_coll_max,
        max_ooo_mult=args.max_ooo_mult,
        mlh_quad=args.mlh_quad,
        mlh_thresh=args.mlh_thresh,
        mlh_max_eff=args.mlh_max_eff,
        mlh_slope=args.mlh_slope,
        cq_fpu_alpha=args.cq_fpu_alpha,
        cq_fpu_mode=args.cq_fpu_mode,
    )
    runner.run_uci()


if __name__ == "__main__":
    main()

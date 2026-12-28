#!/usr/bin/env python3
"""Standalone Lc0 Format-7 ONNX (.pb.gz) export adapter for nano-chesszero checkpoints.

All Lc0 / TensorRT export transformations live strictly in this adapter (operating on a
deep copy of the loaded model without modifying core training/inference code in model.py):
  1. Eval-time Conv2d + BatchNorm2d fusion
  2. Exact power-of-2 (1/32) RMSNorm rescaling for FP16 exports (prevents x^2 > 65504
     overflow under TensorRT FP16 on high-magnitude residual streams)
  3. Sparse gather-dot policy head (q[from] . k[to] over the 1,858 Lc0 moves) avoiding a
     TensorRT 10.x dynamic-batch bmm(q, k.T) bug when stacked after >=2 attention blocks
  4. Exact Lc0 112-plane -> 34-plane slice + rule50*0.01 + WDL softmax(logits/vst) + MLH*100
  5. Optional ONNX graph validation, PyTorch vs ONNX Runtime parity check, and live lc0 check
"""
from __future__ import annotations

import argparse
import copy
import gzip
import io
import math
import re
import struct
import subprocess
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import Lc0AttentionPolicyHead, RMSNorm, build_model
from uci_engine import fuse_conv_bn_inplace


# ---- Export-Only Module Adapters (Never Mutate Core model.py!) ----
class _ExportRMSNorm(nn.Module):
    """ONNX/TensorRT-safe RMSNorm replacement for export copies.

    In FP16 mode, normalizes each token by its infinity norm m = max(|x|, 1e-4) before
    squaring (xs = x / m in [-1, 1], xs^2 in [0, 1]) and casts accumulation to FP32.
    This guarantees zero FP16 overflow for any representable FP16 activation up to 65,504
    even when TensorRT's weakly-typed trt_fp16_enable=1 strips Cast(FP32) nodes, while
    also avoiding underflow and 0/0 on all-zero padding rows.
    """

    def __init__(self, src: RMSNorm, fp16_safe: bool):
        super().__init__()
        self.weight = nn.Parameter(src.weight.detach().clone())
        self.eps = float(src.eps)
        self.fp16_safe = bool(fp16_safe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight if self.weight.dtype == x.dtype else self.weight.to(x.dtype)
        if self.fp16_safe:
            xf = x.float()
            m = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-4)
            xs = xf / m
            y = xs * torch.rsqrt(xs.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            return y.to(x.dtype) * w
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * w


class _ExportPolicyHead(nn.Module):
    """Exact sparse gather-dot replacement for Lc0AttentionPolicyHead during ONNX export.

    Computes (q[from] . k[to]) / sqrt(pd) directly over the 1,858 Lc0 move pairs instead
    of materializing a [B, 64, 64] bmm followed by a 4096-to-1858 Gather. Mathematically
    identical, 55% fewer dot products, and avoids a TensorRT 10.x dynamic-batch bmm bug.
    """

    def __init__(self, src: Lc0AttentionPolicyHead):
        super().__init__()
        self.pd = int(src.pd)
        self.pol_adapter = bool(src.pol_adapter)
        self.pol_softcap = float(src.pol_softcap)
        if self.pol_adapter:
            self.pol_ad1 = copy.deepcopy(src.pol_ad1)
            self.pol_ad2 = copy.deepcopy(src.pol_ad2)
            self.pol_bias = nn.Parameter(src.pol_bias.detach().clone())
        self.q_proj = copy.deepcopy(src.q_proj)
        self.k_proj = copy.deepcopy(src.k_proj)
        self.promo_proj = copy.deepcopy(src.promo_proj)

        from_idx = (src.flat_idx // 64).to(torch.long)
        to_idx = (src.flat_idx % 64).to(torch.long)
        promo_gather_idx = (src.promo_to_sq * 3 + src.promo_cls).to(torch.long)
        self.register_buffer("from_idx", from_idx)
        self.register_buffer("to_idx", to_idx)
        self.register_buffer("promo_gather_idx", promo_gather_idx)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        if self.pol_adapter:
            tokens = tokens + self.pol_ad2(F.silu(self.pol_ad1(tokens)))
        q = self.q_proj(tokens)  # [B, 64, pd]
        k = self.k_proj(tokens)  # [B, 64, pd]
        qf = q.index_select(1, self.from_idx)  # [B, 1858, pd]
        kt = k.index_select(1, self.to_idx)    # [B, 1858, pd]
        base = (qf * kt).sum(dim=-1) * (self.pd ** -0.5)  # [B, 1858]

        p_off = self.promo_proj(tokens).flatten(1)  # [B, 192]
        p_delta = p_off.index_select(1, self.promo_gather_idx)  # [B, 66]
        out = torch.cat([base[:, :1792], base[:, 1792:] + p_delta], dim=1)
        if self.pol_adapter:
            out = out + self.pol_bias
        if self.pol_softcap > 0.0:
            out = self.pol_softcap * torch.tanh(out / self.pol_softcap)
        return out


class _Lc0OnnxAdapter(nn.Module):
    """Wraps a core model's forward_infer() for Lc0's 112-plane ONNX interface."""

    def __init__(self, core: nn.Module, vst: float = 0.70):
        super().__init__()
        self.core = core
        self.inv_vst = 1.0 / float(vst)

    def forward(self, planes_112: torch.Tensor):
        # Exact Lc0 INPUT_CLASSICAL_112_PLANE slice -> our 34 planes:
        # [0..25] (T=0, T=1), [104..108] (castling + side-to-move), [109]*0.01 (rule50), [110..111] (0s, 1s)
        p_hist = planes_112[:, :26]
        p_cast = planes_112[:, 104:109]
        p_r50 = planes_112[:, 109:110] * 0.01
        p_tail = planes_112[:, 110:112]
        x34 = torch.cat([p_hist, p_cast, p_r50, p_tail], dim=1)
        pol, wdl_logits, mlh = self.core.forward_infer(x34)
        wdl_probs = F.softmax(wdl_logits.float() * self.inv_vst, dim=-1).to(pol.dtype)
        mlh_plies = F.relu(mlh) * 100.0
        return pol, wdl_probs, mlh_plies


def _adapt_module_inplace(mod: nn.Module, fp16_safe: bool) -> None:
    """Recursively replace RMSNorm & Lc0AttentionPolicyHead on an export copy."""
    for name, child in list(mod.named_children()):
        if isinstance(child, RMSNorm):
            setattr(mod, name, _ExportRMSNorm(child, fp16_safe=fp16_safe))
        elif isinstance(child, Lc0AttentionPolicyHead):
            setattr(mod, name, _ExportPolicyHead(child))
        else:
            _adapt_module_inplace(child, fp16_safe=fp16_safe)


# ---- Protobuf Wire Helpers for Lc0 Format-7 ONNX ----
def _varint(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _fvar(f: int, v: int) -> bytes:
    return _varint((f << 3) | 0) + _varint(v)


def _fbytes(f: int, d: bytes) -> bytes:
    return _varint((f << 3) | 2) + _varint(len(d)) + d


def _ffix32(f: int, v: int) -> bytes:
    return _varint((f << 3) | 5) + struct.pack("<I", v)


def load_checkpoint_model(ckpt_path: str | Path, use_ema: bool = True, device: str = "cuda") -> tuple[nn.Module, dict]:
    """Load a nano-chesszero checkpoint into an eval-mode core model."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    args = ckpt.get("args", {})
    arch = args.get("arch", "hybrid_6c2a_128")
    in_c = int(args.get("in_c", 34))
    if in_c != 34:
        raise ValueError(
            f"Checkpoint {ckpt_path} uses in_c={in_c}; Lc0 112-plane ONNX export requires in_c=34."
        )

    state = ckpt["ema"] if (use_ema and "ema" in ckpt and ckpt["ema"]) else ckpt["model"]
    state = {k.replace("_orig_mod.", ""): v for k, v in state.items()}

    use_tac = bool(args.get("tac_aux", False)) or any("tac_head" in k for k in state.keys())
    use_opp = bool(args.get("opp_aux", False)) or any("opp_q" in k for k in state.keys())
    use_err = bool(args.get("err_head", False)) or any("err_head" in k for k in state.keys())
    use_st = bool(args.get("st_val_aux", False)) or any("st_val_head" in k for k in state.keys())
    use_fut2 = bool(args.get("fut2_aux", False)) or any("fut2_head" in k for k in state.keys())
    use_tac2 = bool(args.get("tac2_aux", False)) or any("tac2_head" in k for k in state.keys())
    use_hl = bool(args.get("hl_gauss", False)) or any("hl_val_head" in k for k in state.keys())
    use_gstem = bool(ckpt.get("global_stem", args.get("global_stem", False))) or any(
        "gstem_fc1" in k for k in state.keys()
    )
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

    core = build_model(
        arch,
        in_c=in_c,
        use_tac_aux=use_tac,
        use_opp_aux=use_opp,
        use_err_head=use_err,
        use_st_val=use_st,
        use_fut2_aux=use_fut2,
        use_tac2_aux=use_tac2,
        use_hl_gauss=use_hl,
        global_stem=use_gstem,
        x0_skips=use_x0,
        val_res=use_val_res,
        relu2_ffn=use_relu2,
        pol_softcap=pol_softcap,
        unrect_conv=use_unrect,
        use_opt_pol_aux=use_opt_pol,
        use_pv2_aux=use_pv2,
        use_opp3_aux=use_opp3,
        use_st4_val=use_st4,
        use_st20_val=use_st20,
    ).to(device)
    core.load_state_dict(state, strict=True)
    core.eval()
    return core, args


def export_model_to_lc0_pbgz(
    core_model: nn.Module,
    out_path: str | Path,
    fp16: bool = True,
    vst: float = 0.70,
    opset: int = 17,
    device: str = "cuda",
) -> bytes:
    """Export a 34-plane core model to Lc0 Format-7 ONNX .pb.gz without mutating core_model.

    Returns the serialized raw ONNX bytes (for optional verification).
    """
    if getattr(core_model, "in_c", 34) != 34:
        raise ValueError(f"Lc0 112-plane ONNX export requires in_c=34 (got {getattr(core_model, 'in_c', None)}).")
    if vst <= 0.0:
        raise ValueError(f"vst must be > 0 (got {vst}).")

    m_copy = copy.deepcopy(core_model).to(device).eval()
    fuse_conv_bn_inplace(m_copy)
    _adapt_module_inplace(m_copy, fp16_safe=fp16)

    dtype = torch.float16 if fp16 else torch.float32
    adapter = _Lc0OnnxAdapter(m_copy, vst=vst).to(device=device, dtype=dtype).eval()
    dummy = torch.zeros((2, 112, 8, 8), dtype=dtype, device=device)

    buf = io.BytesIO()
    with torch.no_grad():
        torch.onnx.export(
            adapter,
            (dummy,),
            buf,
            opset_version=opset,
            input_names=["/input/planes"],
            output_names=["/output/policy", "/output/wdl", "/output/mlh"],
            dynamic_axes={
                "/input/planes": {0: "batch"},
                "/output/policy": {0: "batch"},
                "/output/wdl": {0: "batch"},
                "/output/mlh": {0: "batch"},
            },
            do_constant_folding=True,
            dynamo=False,
        )
    onnx_bytes = buf.getvalue()

    net_fmt = (
        _fvar(1, 1)  # INPUT_CLASSICAL_112_PLANE
        + _fvar(2, 2)  # OUTPUT_WDL
        + _fvar(3, 5)  # NETWORK_ONNX
        + _fvar(4, 3)  # POLICY_ATTENTION
        + _fvar(5, 2)  # VALUE_WDL
        + _fvar(6, 1)  # MOVES_LEFT_V1
    )
    fmt = _fbytes(2, net_fmt)
    min_ver = _fvar(1, 0) + _fvar(2, 31) + _fvar(3, 0)
    onnx_m = (
        _fbytes(1, onnx_bytes)
        + _fvar(2, 10 if fp16 else 1)  # FLOAT16=10, FLOAT=1
        + _fbytes(3, b"/input/planes")
        + _fbytes(5, b"/output/wdl")
        + _fbytes(6, b"/output/policy")
        + _fbytes(7, b"/output/mlh")
    )
    net = _ffix32(1, 0x1C0) + _fbytes(3, min_ver) + _fbytes(4, fmt) + _fbytes(11, onnx_m)
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_p, "wb", compresslevel=1) as f:
        f.write(net)
    return onnx_bytes


def _make_startpos_112() -> np.ndarray:
    x = np.zeros((1, 112, 8, 8), dtype=np.float32)
    x[:, 0, 1, :] = 1.0
    x[:, 1, 0, [1, 6]] = 1.0
    x[:, 2, 0, [2, 5]] = 1.0
    x[:, 3, 0, [0, 7]] = 1.0
    x[:, 4, 0, 3] = 1.0
    x[:, 5, 0, 4] = 1.0
    x[:, 6, 6, :] = 1.0
    x[:, 7, 7, [1, 6]] = 1.0
    x[:, 8, 7, [2, 5]] = 1.0
    x[:, 9, 7, [0, 7]] = 1.0
    x[:, 10, 7, 3] = 1.0
    x[:, 11, 7, 4] = 1.0
    x[:, 104:108] = 1.0
    x[:, 111] = 1.0
    return x


def verify_export(
    core_model: nn.Module,
    onnx_bytes: bytes,
    fp16: bool,
    vst: float,
    out_path: Path,
    lc0_bin: str = "",
    lc0_backend: str = "onnx-cpu",
    lc0_backend_opts: str = "",
) -> dict:
    """Validate exported ONNX graph and check PyTorch FP32 vs ONNX Runtime (and optional lc0) parity."""
    import onnx

    om = onnx.load_from_string(onnx_bytes)
    onnx.checker.check_model(om)

    # Build a 4-position test batch: startpos + 3 realistic sparse random boards (with rule50 & history)
    rng = np.random.default_rng(12345)
    x_sp = _make_startpos_112()
    x_rand = np.zeros((3, 112, 8, 8), dtype=np.float32)
    x_rand[:, :26] = (rng.random((3, 26, 8, 8)) < 0.08).astype(np.float32)
    x_rand[:, 104:109] = rng.integers(0, 2, size=(3, 5, 1, 1)).astype(np.float32)
    x_rand[:, 109:110] = rng.integers(0, 60, size=(3, 1, 1, 1)).astype(np.float32)
    x_rand[:, 111:112] = 1.0
    x112 = np.concatenate([x_sp, x_rand], axis=0)

    # PyTorch IEEE FP32 CPU reference using untouched core_model
    ref_core = copy.deepcopy(core_model).float().cpu().eval()
    with torch.no_grad():
        xt = torch.from_numpy(x112)
        x34 = torch.cat([xt[:, :26], xt[:, 104:109], xt[:, 109:110] * 0.01, xt[:, 110:112]], dim=1)
        ref_pol, ref_wdl_l, ref_mlh = ref_core.forward_infer(x34)
        ref_pol_np = ref_pol.numpy()
        ref_wdl_np = F.softmax(ref_wdl_l / float(vst), dim=-1).numpy()
        ref_mlh_np = (F.relu(ref_mlh) * 100.0).numpy()

    stats = {"onnx_check": "PASS"}

    try:
        import onnxruntime as ort

        sess = ort.InferenceSession(onnx_bytes, providers=["CPUExecutionProvider"])
        x_in = x112.astype(np.float16) if fp16 else x112
        o_pol, o_wdl, o_mlh = sess.run(None, {"/input/planes": x_in})
        o_pol = o_pol.astype(np.float32)
        o_wdl = o_wdl.astype(np.float32)
        o_mlh = o_mlh.astype(np.float32)

        assert not np.isnan(o_pol).any(), "NaN in exported ONNX policy!"
        assert not np.isnan(o_wdl).any(), "NaN in exported ONNX WDL!"
        assert not np.isnan(o_mlh).any(), "NaN in exported ONNX MLH!"

        max_wdl_err = float(np.max(np.abs(o_wdl - ref_wdl_np)))
        max_pol_err = float(np.max(np.abs(o_pol - ref_pol_np)))
        max_mlh_err = float(np.max(np.abs(o_mlh - ref_mlh_np)))
        stats.update(
            max_wdl_err=max_wdl_err,
            max_pol_err=max_pol_err,
            max_mlh_err=max_mlh_err,
        )
        wdl_tol = 0.02 if fp16 else 1e-4
        pol_tol = 0.25 if fp16 else 1e-3
        assert max_wdl_err < wdl_tol, f"WDL parity error {max_wdl_err:.5f} >= {wdl_tol}"
        assert max_pol_err < pol_tol, f"Policy parity error {max_pol_err:.5f} >= {pol_tol}"
    except ImportError:
        stats["ort_check"] = "SKIPPED (onnxruntime not installed)"

    if lc0_bin:
        cmd = [lc0_bin, f"--weights={out_path}", f"--backend={lc0_backend}"]
        if lc0_backend_opts:
            cmd.append(f"--backend-opts={lc0_backend_opts}")
        uci = (
            "uci\n"
            "setoption name PolicyTemperature value 1.0\n"
            "setoption name HistoryFill value no\n"
            "setoption name VerboseMoveStats value true\n"
            "setoption name UCI_ShowWDL value true\n"
            "setoption name Threads value 1\n"
            "isready\n"
            "position startpos\n"
            "go nodes 1\n"
        )
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
        proc.stdin.write(uci)
        proc.stdin.flush()
        out_lines: list[str] = []
        for ln in proc.stdout:
            out_lines.append(ln)
            if ln.startswith("bestmove"):
                break
        proc.stdin.write("quit\n")
        proc.stdin.flush()
        rest_out, err_txt = proc.communicate(timeout=180)
        stdout_txt = "".join(out_lines) + rest_out
        if proc.returncode != 0:
            raise RuntimeError(f"lc0 verification failed (rc={proc.returncode}):\n{err_txt[-500:]}")
        m_wdl = re.search(r"wdl (\d+) (\d+) (\d+)", stdout_txt)
        if not m_wdl:
            raise RuntimeError(f"lc0 produced no WDL output:\n{stdout_txt[-500:]}")
        lc0_wdl = np.array([int(x) / 1000.0 for x in m_wdl.groups()], dtype=np.float32)
        mvs = [
            (float(mm.group(3)), mm.group(1))
            for ln in stdout_txt.splitlines()
            for mm in [re.search(r"info string\s+(\S+)\s+\(\s*(\d+)\s*\).*?\(P:\s*([0-9.]+)%\)", ln)]
            if mm and mm.group(1) != "node"
        ]
        mvs.sort(reverse=True)
        lc0_wdl_err = float(np.max(np.abs(lc0_wdl - ref_wdl_np[0])))
        stats["lc0_startpos_wdl"] = tuple(round(float(v), 3) for v in lc0_wdl)
        stats["ref_startpos_wdl"] = tuple(round(float(v), 3) for v in ref_wdl_np[0])
        stats["lc0_wdl_err"] = lc0_wdl_err
        stats["lc0_top3"] = [(mv, round(pc, 2)) for pc, mv in mvs[:3]]
        assert lc0_wdl_err < (0.015 if fp16 else 0.002), (
            f"lc0 startpos WDL mismatch: lc0={lc0_wdl} vs ref={ref_wdl_np[0]}"
        )
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Export a nano-chesszero checkpoint to Lc0 Format-7 ONNX (.pb.gz).")
    ap.add_argument("--ckpt", required=True, help="Path to checkpoint (.pt)")
    ap.add_argument("--out", default="", help="Output .pb.gz path (default: alongside checkpoint)")
    prec = ap.add_mutually_exclusive_group()
    prec.add_argument("--fp16", dest="fp16", action="store_true", default=True, help="Export FP16 ONNX (default)")
    prec.add_argument("--fp32", dest="fp16", action="store_false", help="Export FP32 ONNX")
    ap.add_argument("--vst", type=float, default=0.70, help="Value softmax temperature baked into WDL head (default: 0.70)")
    ap.add_argument("--opset", type=int, default=17, help="ONNX opset version (default: 17)")
    ap.add_argument("--use-model", action="store_true", help="Export raw 'model' weights instead of 'ema'")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no-verify", action="store_true", help="Skip ONNX checker & parity verification")
    ap.add_argument("--lc0-bin", default="", help="Optional path to lc0 binary for live end-to-end verification")
    ap.add_argument("--lc0-backend", default="onnx-cpu", help="lc0 backend for --lc0-bin verification")
    ap.add_argument("--lc0-backend-opts", default="", help="lc0 --backend-opts for --lc0-bin verification")
    args = ap.parse_args()

    ckpt_path = Path(args.ckpt)
    if args.out:
        out_path = Path(args.out)
    else:
        tag = "fp16" if args.fp16 else "fp32"
        vst_tag = f"vst{int(round(args.vst * 100)):03d}"
        out_path = ckpt_path.with_name(f"{ckpt_path.stem}_lc0_{tag}_{vst_tag}.pb.gz")

    core, ck_args = load_checkpoint_model(ckpt_path, use_ema=not args.use_model, device=args.device)
    n_params = sum(p.numel() for p in core.parameters())
    print(
        f"[export_lc0] loaded {ckpt_path} | arch={ck_args.get('arch')} | params={n_params / 1e6:.2f}M "
        f"| weights={'model' if args.use_model else 'ema'} | dtype={'fp16' if args.fp16 else 'fp32'} | vst={args.vst:.2f}"
    )

    onnx_bytes = export_model_to_lc0_pbgz(
        core, out_path, fp16=args.fp16, vst=args.vst, opset=args.opset, device=args.device
    )
    sz_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[export_lc0] wrote {out_path} ({sz_mb:.2f} MB)")

    if not args.no_verify:
        stats = verify_export(
            core,
            onnx_bytes,
            fp16=args.fp16,
            vst=args.vst,
            out_path=out_path,
            lc0_bin=args.lc0_bin,
            lc0_backend=args.lc0_backend,
            lc0_backend_opts=args.lc0_backend_opts,
        )
        print(f"[export_lc0] verify: {stats}")


if __name__ == "__main__":
    main()

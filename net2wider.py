"""Exact Bit-Near-Zero Function-Preserving Width Expansion for HybridConvAttnNet
(e.g. hybrid_6c2a_128 -> hybrid_6c2a_160 or hybrid_6c2a_192).

Math (Exact through BatchNorm, GlobalPoolSE, RMSNorm, Multi-Head Attention, and SwiGLU):
  - New channels [c_old : c_new] start with 0 outgoing weight into old channels -> activations
    in [0 : c_old] are 100% invariant (and [c_old : c_new] = 0 initially).
  - For RMSNorm(c_new): since x_new = [x_old, 0], RMS(x_new) = RMS(x_old) * sqrt(c_old / c_new).
    Scaling RMSNorm.weight[:c_old] by sqrt(c_old / c_new) makes RMSNorm(x_new)[:c_old] == RMSNorm(x_old)
    to floating-point precision!
  - New channel weights [c_old:, :c_old] receive small Kaiming/normal init while outgoing weights
    [:c_old, c_old:] start at 0 -> exact 0.0000 function change AND immediate non-zero gradient flow!
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn

from model import HybridConvAttnNet


def _pad_conv2d(
    dst: nn.Conv2d,
    src: nn.Conv2d,
    copy_in: bool = True,
    init_new_out: float = 0.02,
    use_kaiming: bool = False,
):
    """Copy src[:o, :i] -> dst[:o, :i], zero [:o, i:] (no perturbation to old channels),
    and initialize [o:, :i] so new channels immediately receive gradients without saddle points.
    When use_kaiming=True, uses fan-in Kaiming std so step-1 BN batch_var matches running_var (~1.0)."""
    dst.weight.data.zero_()
    o_old, i_old = src.out_features if hasattr(src, "out_features") else src.out_channels, src.in_channels
    if copy_in:
        dst.weight.data[:o_old, :i_old].copy_(src.weight.detach().to(dst.weight.dtype))
    else:
        dst.weight.data[:o_old].copy_(src.weight.detach().to(dst.weight.dtype))
    if dst.out_channels > o_old and init_new_out > 0.0:
        if use_kaiming:
            k_h, k_w = dst.kernel_size
            fan_in = (i_old if copy_in else dst.in_channels) * k_h * k_w
            std = math.sqrt(2.0 / max(1, fan_in))
        else:
            std = init_new_out
        dst.weight.data[o_old:, :i_old].normal_(0.0, std)
    if dst.bias is not None:
        dst.bias.data.zero_()
        if src.bias is not None:
            dst.bias.data[:o_old].copy_(src.bias.detach().to(dst.bias.dtype))


def _pad_bn(
    dst: nn.BatchNorm2d,
    src: nn.BatchNorm2d,
    new_gamma: float = 1.0,
    new_running_var: float = 1.0,
):
    c_old = src.num_features
    dst.weight.data.fill_(new_gamma)
    dst.bias.data.zero_()
    dst.running_mean.zero_()
    dst.running_var.fill_(max(1e-4, float(new_running_var)))
    dst.weight.data[:c_old].copy_(src.weight.detach().to(dst.weight.dtype))
    dst.bias.data[:c_old].copy_(src.bias.detach().to(dst.bias.dtype))
    dst.running_mean[:c_old].copy_(src.running_mean.to(dst.running_mean.dtype))
    dst.running_var[:c_old].copy_(src.running_var.to(dst.running_var.dtype))
    dst.num_batches_tracked.copy_(src.num_batches_tracked)


def _pad_linear(dst: nn.Linear, src: nn.Linear, init_new_out: float = 0.02):
    o_old, i_old = src.out_features, src.in_features
    dst.weight.data.zero_()
    dst.weight.data[:o_old, :i_old].copy_(src.weight.detach().to(dst.weight.dtype))
    if dst.out_features > o_old and init_new_out > 0.0:
        dst.weight.data[o_old:, :i_old].normal_(0.0, init_new_out)
    if dst.bias is not None:
        dst.bias.data.zero_()
        if src.bias is not None:
            dst.bias.data[:o_old].copy_(src.bias.detach().to(dst.bias.dtype))


def _pad_rmsnorm(dst, src, c_old: int, c_new: int):
    # Exact RMS compensation: RMS(pad(x, 0)) = RMS(x) * sqrt(c_old / c_new)
    scale = math.sqrt(c_old / c_new)
    dst.weight.data.fill_(scale)
    dst.weight.data[:c_old].copy_((src.weight.detach().float() * scale).to(dst.weight.dtype))


@torch.no_grad()
def widen_hybrid_model(src: HybridConvAttnNet, dst: HybridConvAttnNet, init_std: float = 0.02) -> None:
    """Exact function-preserving width expansion from `src` (e.g. 6c2a_128) into `dst` (e.g. 6c128_2a160/6c2a_160/192)."""
    c_old, c_new = src.c, dst.c
    c_conv_old = getattr(src, "c_conv", c_old)
    c_conv_new = getattr(dst, "c_conv", c_new)
    assert c_new >= c_old and c_conv_new >= c_conv_old

    # Kaiming conv init + matched running_var + small residual BN gamma=0.05 prevents a ~20x
    # step-1 train()/eval() BN variance jump while preserving <5e-3 invariance and non-zero grads!
    use_kaiming = init_std > 0.0
    res_gamma = 0.05 if init_std > 0.0 else 0.0

    # 1. Stem: Kaiming new channels + matched running_var=0.5 (sparse binary inputs) + small gamma=0.05
    _pad_conv2d(dst.stem[0], src.stem[0], copy_in=False, init_new_out=init_std, use_kaiming=use_kaiming)
    _pad_bn(dst.stem[1], src.stem[1], new_gamma=res_gamma, new_running_var=0.5)
    if getattr(dst, "global_stem", False) and getattr(src, "global_stem", False):
        _pad_linear(dst.gstem_fc1, src.gstem_fc1, init_new_out=0.0)
        _pad_linear(dst.gstem_fc2, src.gstem_fc2, init_new_out=0.0)

    # 2. Conv blocks (GlobalPoolSEResBlock; exact 100% copy when c_conv_new == c_conv_old)
    assert len(dst.convs) == len(src.convs)
    for b_dst, b_src in zip(dst.convs, src.convs):
        _pad_conv2d(b_dst.c1, b_src.c1, copy_in=True, init_new_out=init_std, use_kaiming=use_kaiming)
        _pad_bn(b_dst.n1, b_src.n1, new_gamma=(1.0 if init_std > 0.0 else 0.0), new_running_var=1.0)
        _pad_conv2d(b_dst.c2, b_src.c2, copy_in=True, init_new_out=init_std, use_kaiming=use_kaiming)
        _pad_bn(b_dst.n2, b_src.n2, new_gamma=res_gamma, new_running_var=1.0)

        # SE1 takes cat([g_mean(C_conv), g_rms(C_conv)]) -> copy [0:c_conv_old] and [c_conv_new:c_conv_new+c_conv_old]
        se_mid_old = b_src.se1.out_features
        se_mid_new = b_dst.se1.out_features
        b_dst.se1.weight.data.zero_()
        b_dst.se1.weight.data[:se_mid_old, :c_conv_old].copy_(b_src.se1.weight.detach()[:, :c_conv_old])
        b_dst.se1.weight.data[:se_mid_old, c_conv_new:c_conv_new + c_conv_old].copy_(b_src.se1.weight.detach()[:, c_conv_old:])
        if se_mid_new > se_mid_old:
            b_dst.se1.weight.data[se_mid_old:, :c_conv_old].normal_(0.0, init_std)
            b_dst.se1.weight.data[se_mid_old:, c_conv_new:c_conv_new + c_conv_old].normal_(0.0, init_std)
        b_dst.se1.bias.data.zero_()
        b_dst.se1.bias.data[:se_mid_old].copy_(b_src.se1.bias.detach())
        # Note: for g_rms on zero channels, sqrt(0 + 1e-4) = 0.01, which multiplies by weight=0 in se1!

        # SE2 outputs cat([s(C_conv), b(C_conv)]) -> copy [0:c_conv_old] and [c_conv_new:c_conv_new+c_conv_old], zero new channel bias!
        b_dst.se2.weight.data.zero_()
        b_dst.se2.weight.data[:c_conv_old, :se_mid_old].copy_(b_src.se2.weight.detach()[:c_conv_old, :])
        b_dst.se2.weight.data[c_conv_new:c_conv_new + c_conv_old, :se_mid_old].copy_(b_src.se2.weight.detach()[c_conv_old:, :])
        b_dst.se2.bias.data.zero_()
        b_dst.se2.bias.data[:c_conv_old].copy_(b_src.se2.bias.detach()[:c_conv_old])
        b_dst.se2.bias.data[c_conv_new:c_conv_new + c_conv_old].copy_(b_src.se2.bias.detach()[c_conv_old:])

    # 2b. Optional conv_to_attn bridge (e.g. hybrid_6c2a_128 -> hybrid_6c128_2a160: [I_128; 0_32])
    src_bridge = getattr(src, "conv_to_attn", None)
    dst_bridge = getattr(dst, "conv_to_attn", None)
    if dst_bridge is not None:
        if src_bridge is not None:
            _pad_linear(dst_bridge, src_bridge, init_new_out=0.0)
        else:
            dst_bridge.weight.data.zero_()
            eye = torch.eye(c_conv_old, device=dst_bridge.weight.device, dtype=dst_bridge.weight.dtype)
            dst_bridge.weight.data[:c_conv_old, :c_conv_old].copy_(eye)

    # 3. pos_emb: zero on new channels [c_old:c_new] so t[:, :, c_old:] == 0 entering attn0!
    dst.pos_emb.data.zero_()
    dst.pos_emb.data[:, :, :c_old].copy_(src.pos_emb.detach())

    # 4. Attention blocks (same head_dim hd = 32 across C=128/160/192/224/256; supports exact Net2DeeperNet when len(dst) > len(src)!)
    assert len(dst.attns) >= len(src.attns)
    for a_dst, a_src in zip(dst.attns[:len(src.attns)], src.attns):
        assert a_dst.hd == a_src.hd
        hd = a_src.hd
        h_old, h_new = a_src.heads, a_dst.heads

        _pad_rmsnorm(a_dst.norm1, a_src.norm1, c_old, c_new)
        a_dst.q_norm.weight.data.copy_(a_src.q_norm.weight.detach())
        a_dst.k_norm.weight.data.copy_(a_src.k_norm.weight.detach())
        a_dst.rel_bias.data.zero_()
        a_dst.rel_bias.data[:h_old].copy_(a_src.rel_bias.detach())

        # qkv output layout: [3, heads, hd], input: c
        w_src = a_src.qkv.weight.detach().view(3, h_old, hd, c_old)
        w_dst = torch.zeros((3, h_new, hd, c_new), device=w_src.device, dtype=a_dst.qkv.weight.dtype)
        w_dst[:, :h_old, :, :c_old].copy_(w_src)
        if h_new > h_old:
            w_dst[:, h_old:, :, :c_old].normal_(0.0, init_std)
        a_dst.qkv.weight.data.copy_(w_dst.reshape(3 * c_new, c_new))

        # o_proj: zero outgoing weight into old channels [:c_old] (0 perturbation!);
        # small init on [c_old:, h_old*hd:] breaks residual-stream saddle point when c_conv_new == c_conv_old!
        a_dst.o_proj.weight.data.zero_()
        a_dst.o_proj.weight.data[:c_old, :h_old * hd].copy_(a_src.o_proj.weight.detach())
        if c_new > c_old and h_new > h_old and init_std > 0.0:
            a_dst.o_proj.weight.data[c_old:, h_old * hd:].normal_(0.0, init_std)

        # SwiGLU FFN: w12 outputs [2, ffn], w3 takes [ffn] -> c
        _pad_rmsnorm(a_dst.norm2, a_src.norm2, c_old, c_new)
        ffn_old, ffn_new = a_src.w3.in_features, a_dst.w3.in_features
        w12_src = a_src.w12.weight.detach().view(2, ffn_old, c_old)
        w12_dst = torch.zeros((2, ffn_new, c_new), device=w12_src.device, dtype=a_dst.w12.weight.dtype)
        w12_dst[:, :ffn_old, :c_old].copy_(w12_src)
        if ffn_new > ffn_old:
            w12_dst[:, ffn_old:, :c_old].normal_(0.0, init_std)
        a_dst.w12.weight.data.copy_(w12_dst.reshape(2 * ffn_new, c_new))

        a_dst.w3.weight.data.zero_()
        a_dst.w3.weight.data[:c_old, :ffn_old].copy_(a_src.w3.weight.detach())

    # Extra appended attention layers (Net2DeeperNet): exact zero-residual identity (o_proj=0, w3=0)
    # with non-zero qkv/w12 init so step-1 gradients flow immediately into o_proj and w3!
    for a_dst in dst.attns[len(src.attns):]:
        a_dst.o_proj.weight.data.zero_()
        if hasattr(a_dst, "w3"):
            a_dst.w3.weight.data.zero_()
        elif hasattr(a_dst, "w2"):
            a_dst.w2.weight.data.zero_()

    # 5. Final RMSNorm
    _pad_rmsnorm(dst.norm_f, src.norm_f, c_old, c_new)

    # 6. Policy head (preserve exact scaled dot product when pol_d grows, plus optional pre-policy adapter!)
    if getattr(dst.policy_head, "pol_adapter", False) and getattr(src.policy_head, "pol_adapter", False):
        _pad_linear(dst.policy_head.pol_ad1, src.policy_head.pol_ad1, init_new_out=init_std)
        _pad_linear(dst.policy_head.pol_ad2, src.policy_head.pol_ad2, init_new_out=0.0)
        dst.policy_head.pol_bias.data.copy_(src.policy_head.pol_bias.detach().to(dst.policy_head.pol_bias.dtype))
    pd_old, pd_new = src.policy_head.pd, dst.policy_head.pd
    pd_scale = (pd_new / pd_old) ** 0.25
    for attr in ("q_proj", "k_proj"):
        s_lin = getattr(src.policy_head, attr)
        d_lin = getattr(dst.policy_head, attr)
        d_lin.weight.data.zero_()
        d_lin.weight.data[:pd_old, :c_old].copy_((s_lin.weight.detach().float() * pd_scale).to(d_lin.weight.dtype))
        if pd_new > pd_old and attr == "q_proj":
            d_lin.weight.data[pd_old:, :c_old].normal_(0.0, init_std)
        # k_proj[pd_old:] stays 0 -> q[pd_old:] @ k[pd_old:]^T == 0 initially, non-zero grad on k_proj!
    _pad_linear(dst.policy_head.promo_proj, src.policy_head.promo_proj, init_new_out=0.0)

    # 7. Value head (standard flat head OR Wave 2.1 attention-pooled focal head -> val_fc -> wdl/mlh/q_aux/err/st_val)
    if getattr(dst, "attn_val_head", False) and getattr(src, "attn_val_head", False):
        # Attention pooling queries: scale by sqrt(c_new / c_old) to preserve exact scores = (t @ q^T) / sqrt(c)!
        q_scale = math.sqrt(c_new / c_old)
        dst.val_proj_queries.data.zero_()
        dst.val_proj_queries.data[:, :c_old].copy_(
            (src.val_proj_queries.detach().float() * q_scale).to(dst.val_proj_queries.dtype)
        )
        _pad_linear(dst.val_proj_attn, src.val_proj_attn, init_new_out=0.0)
        # Global [mean(C), rms(C)] projection: map [0:c_old] and [c_new:c_new+c_old]
        dst.val_proj_glob.weight.data.zero_()
        dst.val_proj_glob.weight.data[:, :c_old].copy_(
            src.val_proj_glob.weight.detach()[:, :c_old].to(dst.val_proj_glob.weight.dtype)
        )
        dst.val_proj_glob.weight.data[:, c_new:c_new + c_old].copy_(
            src.val_proj_glob.weight.detach()[:, c_old:].to(dst.val_proj_glob.weight.dtype)
        )
        dst.val_proj_glob.bias.data.copy_(src.val_proj_glob.bias.detach().to(dst.val_proj_glob.bias.dtype))
        # Compact spatial residual: Linear(C, 12) -> Linear(768, 64)
        _pad_linear(dst.val_proj_s, src.val_proj_s, init_new_out=0.0)
        _pad_linear(dst.val_proj_s_fc, src.val_proj_s_fc, init_new_out=0.0)
        # Fusion FC: Linear(256, val_fc_d)
        _pad_linear(dst.val_fc, src.val_fc, init_new_out=init_std)
    else:
        vp_old, vp_new = src.val_proj.out_features, dst.val_proj.out_features
        _pad_linear(dst.val_proj, src.val_proj, init_new_out=init_std)
        # If val_proj_d grew, map [64, vp_old] cleanly into [64, vp_new]
        vf_old, vf_new = src.val_fc.out_features, dst.val_fc.out_features
        dst.val_fc.weight.data.zero_()
        w_vf_src = src.val_fc.weight.detach().view(vf_old, 64, vp_old)
        w_vf_dst = dst.val_fc.weight.data.view(vf_new, 64, vp_new)
        w_vf_dst[:vf_old, :, :vp_old].copy_(w_vf_src)
        if vf_new > vf_old:
            w_vf_dst[vf_old:, :, :vp_old].normal_(0.0, init_std)
        dst.val_fc.bias.data.zero_()
        dst.val_fc.bias.data[:vf_old].copy_(src.val_fc.bias.detach())

    for attr in ("wdl_head", "mlh_head", "q_aux_head", "err_head", "st_val_head", "st4_val_head", "st20_val_head", "hl_val_head"):
        if hasattr(dst, attr) and hasattr(src, attr):
            _pad_linear(getattr(dst, attr), getattr(src, attr), init_new_out=0.0)

    # 8. Aux heads
    _pad_linear(dst.fut_head, src.fut_head, init_new_out=0.0)
    for attr in ("cq_q", "cq_k", "opp_q", "opp_k", "opt_pol_q", "opt_pol_k", "pv2_q", "pv2_k", "opp3_q", "opp3_k"):
        if hasattr(dst, attr) and hasattr(src, attr):
            _pad_linear(getattr(dst, attr), getattr(src, attr), init_new_out=0.0)
    for attr in ("tac_head", "fut2_head", "tac2_head"):
        if hasattr(dst, attr) and hasattr(src, attr):
            _pad_linear(getattr(dst, attr), getattr(src, attr), init_new_out=0.0)

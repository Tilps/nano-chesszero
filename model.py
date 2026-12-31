"""Neural network architectures, fast GPU bitboard unpacker, and Lc0 ONNX exporter."""
from __future__ import annotations

import gzip
import io
import math
import struct
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from lc0_policy_table import LC0_FLAT_IDX, LC0_FROM, LC0_PROMO, LC0_TO


# ---- Fast GPU Bitboard Unpacker (PackedBoard [B, 336] uint8 -> [B, 34 or 53, 8, 8] bf16) ----
class BitboardUnpacker(nn.Module):
    """Unpacks 336-byte PackedBoard structs on GPU into 34 (Lc0-compatible) or 53 (rules-only tactical) planes:
      [0..11]  : current board pieces (ours P,N,B,R,Q,K, theirs P,N,B,R,Q,K)
      [12]     : rep0
      [13..24] : prev ply board pieces (in current STM perspective)
      [25]     : rep1
      [26..29] : castling (we000, we00, they000, they00)
      [30]     : we_are_black
      [31]     : rule50 / 100.0
      [32]     : zeros
      [33]     : all ones
      --- Extended rules-only planes (when in_c == 53) ---
      [34..39] : squares attacked by ours (P,N,B,R,Q,K)
      [40..45] : squares attacked by theirs (P,N,B,R,Q,K)
      [46]     : enemy checkers giving check to our king
      [47]     : our legally pinned pieces
      [48]     : their legally pinned pieces
      [49]     : legal en-passant target square
      [50]     : our attacker/defender piece-type count clamp(0..4)/4.0
      [51]     : their attacker/defender piece-type count clamp(0..4)/4.0
      [52]     : net square attack-count balance clamp(-3..3)/3.0
    """
    def __init__(self, in_c: int = 34):
        super().__init__()
        assert in_c in (34, 53)
        self.in_c = in_c
        lut = torch.zeros(256, 8, dtype=torch.bfloat16)
        for v in range(256):
            for bit in range(8):
                lut[v, bit] = float((v >> bit) & 1)
        self.register_buffer("bit_lut", lut, persistent=False)

    @torch.no_grad()
    def forward(self, raw_u8: torch.Tensor, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        # raw_u8: [B, 336] uint8 on CUDA (or [B, 208] for legacy 34-plane)
        B = raw_u8.shape[0]
        meta_off = 320 if raw_u8.shape[1] >= 336 else 192
        n_bb = 40 if self.in_c == 53 else 24
        bb_bytes = raw_u8[:, :n_bb * 8].to(torch.int64)
        bits = self.bit_lut[bb_bytes].view(B, n_bb, 8, 8)
        if bits.dtype != dtype:
            bits = bits.to(dtype)

        meta = raw_u8[:, meta_off:meta_off + 8].to(dtype)
        out = torch.empty((B, self.in_c, 8, 8), device=raw_u8.device, dtype=dtype)
        out[:, 0:12] = bits[:, 0:12]
        out[:, 12:13] = meta[:, 6:7].view(B, 1, 1, 1)
        out[:, 13:25] = bits[:, 12:24]
        out[:, 25:26] = meta[:, 7:8].view(B, 1, 1, 1)
        out[:, 26:31] = meta[:, 0:5].view(B, 5, 1, 1)
        out[:, 31:32] = (meta[:, 5:6] * 0.01).view(B, 1, 1, 1)
        out[:, 32:33].zero_()
        out[:, 33:34].fill_(1.0)
        if self.in_c == 53:
            out[:, 34:50] = bits[:, 24:40]
            our_cnt = bits[:, 24:30].sum(dim=1, keepdim=True)
            thr_cnt = bits[:, 30:36].sum(dim=1, keepdim=True)
            out[:, 50:51] = our_cnt.clamp(0.0, 4.0) * 0.25
            out[:, 51:52] = thr_cnt.clamp(0.0, 4.0) * 0.25
            out[:, 52:53] = (our_cnt - thr_cnt).clamp(-3.0, 3.0) * (1.0 / 3.0)
        return out

    @torch.no_grad()
    def extract_tactical_targets(self, raw_u8: torch.Tensor) -> torch.Tensor:
        """Extract the 16 pure rules-only attack/check/pin bitboards [B, 64, 16] float32 as aux targets."""
        B = raw_u8.shape[0]
        bb_bytes = raw_u8[:, 192:320].to(torch.int64)
        bits = self.bit_lut[bb_bytes].view(B, 16, 64).float()  # [B, 16, 64]
        return bits.transpose(1, 2).contiguous()                # [B, 64, 16]

    @torch.no_grad()
    def extract_tac2_targets(self, tac2_u8: torch.Tensor) -> torch.Tensor:
        """Unpack 6 pure-rules tactical bitboards [B, 48] uint8 -> [B, 64, 6] float32."""
        B = tac2_u8.shape[0]
        bits = self.bit_lut[tac2_u8.to(torch.int64)].view(B, 6, 64).float()  # [B, 6, 64]
        return bits.transpose(1, 2).contiguous()                              # [B, 64, 6]


# ---- Building Blocks ----
class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight if self.weight.dtype == x.dtype else self.weight.to(x.dtype)
        if torch.onnx.is_in_onnx_export():
            return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * w
        return F.rms_norm(x, (self.weight.shape[0],), w, self.eps)


class GlobalPoolSEResBlock(nn.Module):
    def __init__(self, c: int, se_r: int = 4, zero_init: bool = True, zero_se_bias: bool = False,
                 unrect: bool = False):
        super().__init__()
        self.unrect = unrect
        self.c1 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.n1 = nn.BatchNorm2d(c)
        self.c2 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.n2 = nn.BatchNorm2d(c)
        self.se1 = nn.Linear(c * 2, c // se_r)
        self.se2 = nn.Linear(c // se_r, c * 2)
        if zero_init:
            nn.init.zeros_(self.n2.weight)
            if zero_se_bias:
                nn.init.zeros_(self.se2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.n1(self.c1(x)))
        h = self.n2(self.c2(h))
        # Smooth mean + RMS global pooling (captures peaks without torch.compile amax BF16 bug)
        g_mean = h.mean(dim=(2, 3))
        g_rms = torch.sqrt(h.pow(2).mean(dim=(2, 3)) + 1e-4)
        g = torch.cat([g_mean, g_rms], dim=1)
        sb = self.se2(F.silu(self.se1(g))).unsqueeze(-1).unsqueeze(-1)
        s, b = sb.chunk(2, dim=1)
        h = h * torch.sigmoid(s) + b
        if self.unrect:
            return x + h
        return F.silu(x + h)


class BottleneckSEResBlock(nn.Module):
    """High-width Bottleneck SE Block: 1x1(c->mid) -> 3x3(mid->mid) -> 1x1(mid->c) + GlobalPoolSE."""
    def __init__(self, c: int, c_mid: int, se_r: int = 4, zero_init: bool = True):
        super().__init__()
        self.p1 = nn.Conv2d(c, c_mid, 1, bias=False)
        self.n1 = nn.BatchNorm2d(c_mid)
        self.c2 = nn.Conv2d(c_mid, c_mid, 3, padding=1, bias=False)
        self.n2 = nn.BatchNorm2d(c_mid)
        self.p3 = nn.Conv2d(c_mid, c, 1, bias=False)
        self.n3 = nn.BatchNorm2d(c)
        self.se1 = nn.Linear(c * 2, c // se_r)
        self.se2 = nn.Linear(c // se_r, c * 2)
        if zero_init:
            nn.init.zeros_(self.n3.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.n1(self.p1(x)))
        h = F.silu(self.n2(self.c2(h)))
        h = self.n3(self.p3(h))
        g_mean = h.mean(dim=(2, 3))
        g_rms = torch.sqrt(h.pow(2).mean(dim=(2, 3)) + 1e-4)
        sb = self.se2(F.silu(self.se1(torch.cat([g_mean, g_rms], dim=1)))).unsqueeze(-1).unsqueeze(-1)
        s, b = sb.chunk(2, dim=1)
        return F.silu(x + h * torch.sigmoid(s) + b)


class NestedBottleneckSEResBlock(nn.Module):
    """KataGo NBT Block: 1x1(c->mid) -> inner Res[3x3->3x3] -> 1x1(mid->c) + GlobalPoolSE."""
    def __init__(self, c: int, c_mid: int, se_r: int = 4, zero_init: bool = True):
        super().__init__()
        self.p1 = nn.Conv2d(c, c_mid, 1, bias=False)
        self.n1 = nn.BatchNorm2d(c_mid)
        self.c2 = nn.Conv2d(c_mid, c_mid, 3, padding=1, bias=False)
        self.n2 = nn.BatchNorm2d(c_mid)
        self.c3 = nn.Conv2d(c_mid, c_mid, 3, padding=1, bias=False)
        self.n3 = nn.BatchNorm2d(c_mid)
        self.p4 = nn.Conv2d(c_mid, c, 1, bias=False)
        self.n4 = nn.BatchNorm2d(c)
        self.se1 = nn.Linear(c * 2, c // se_r)
        self.se2 = nn.Linear(c // se_r, c * 2)
        if zero_init:
            nn.init.zeros_(self.n4.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        m = F.silu(self.n1(self.p1(x)))
        r = F.silu(self.n2(self.c2(m)))
        m = F.silu(m + self.n3(self.c3(r)))
        h = self.n4(self.p4(m))
        g_mean = h.mean(dim=(2, 3))
        g_rms = torch.sqrt(h.pow(2).mean(dim=(2, 3)) + 1e-4)
        sb = self.se2(F.silu(self.se1(torch.cat([g_mean, g_rms], dim=1)))).unsqueeze(-1).unsqueeze(-1)
        s, b = sb.chunk(2, dim=1)
        return F.silu(x + h * torch.sigmoid(s) + b)


class ConvNeXtSEResBlock(nn.Module):
    """5x5 Depthwise Knight-Vision ConvNeXt + GlobalPoolSE Block."""
    def __init__(self, c: int, expand: int = 2, se_r: int = 4, zero_init: bool = True):
        super().__init__()
        self.dw = nn.Conv2d(c, c, 5, padding=2, groups=c, bias=False)
        self.n1 = nn.BatchNorm2d(c)
        self.p1 = nn.Conv2d(c, c * expand, 1, bias=False)
        self.p2 = nn.Conv2d(c * expand, c, 1, bias=False)
        self.n2 = nn.BatchNorm2d(c)
        self.se1 = nn.Linear(c * 2, c // se_r)
        self.se2 = nn.Linear(c // se_r, c * 2)
        if zero_init:
            nn.init.zeros_(self.n2.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.n1(self.dw(x))
        h = self.n2(self.p2(F.silu(self.p1(h))))
        g_mean = h.mean(dim=(2, 3))
        g_rms = torch.sqrt(h.pow(2).mean(dim=(2, 3)) + 1e-4)
        sb = self.se2(F.silu(self.se1(torch.cat([g_mean, g_rms], dim=1)))).unsqueeze(-1).unsqueeze(-1)
        s, b = sb.chunk(2, dim=1)
        return x + h * torch.sigmoid(s) + b


class ChessAttnBlock(nn.Module):
    """Global 64-square attention with learned relative geometry bias, optional factored/shared Smolgen, QK-Norm, SwiGLU/ReLU²."""
    def __init__(self, d: int, heads: int, ffn: int, zero_init: bool = True, smol_r: int = 0,
                 relu2_ffn: bool = False, shared_smol_d: int = 0):
        super().__init__()
        self.heads = heads
        self.hd = d // heads
        self.smol_r = smol_r
        self.shared_smol_d = int(shared_smol_d)
        self.relu2_ffn = relu2_ffn
        self.norm1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.q_norm = RMSNorm(self.hd)
        self.k_norm = RMSNorm(self.hd)
        self.o_proj = nn.Linear(d, d, bias=False)
        # Full learned [heads, 64, 64] chess geometry bias (captures rays, knights, flanks)
        self.rel_bias = nn.Parameter(torch.zeros(heads, 64, 64))
        if smol_r > 0:
            self.smol_c = nn.Linear(d, 16, bias=False)
            self.smol_fc1 = nn.Linear(64 * 16, 128)
            # Separate u (normal init) and v (zero init) so u @ v^T starts at 0 WITHOUT a dead saddle point!
            self.smol_u = nn.Linear(128, heads * 64 * smol_r, bias=False)
            self.smol_v = nn.Linear(128, heads * 64 * smol_r, bias=False)
            nn.init.normal_(self.smol_u.weight, 0.0, 0.02)
            nn.init.zeros_(self.smol_v.weight)
        elif self.shared_smol_d > 0:
            # Lc0 BT4-style ultra-lean shared-weight-gen Smolgen: zero-init smol_p for exact function-preserving grafting!
            self.smol_c = nn.Linear(d, 8, bias=False)
            self.smol_fc1 = nn.Linear(64 * 8, 96)
            self.smol_norm = RMSNorm(96)
            self.smol_p = nn.Linear(96, heads * self.shared_smol_d, bias=False)
            nn.init.zeros_(self.smol_p.weight)

        self.norm2 = RMSNorm(d)
        if relu2_ffn:
            ffn_r2 = (3 * ffn) // 2
            self.w1 = nn.Linear(d, ffn_r2, bias=False)
            self.w2 = nn.Linear(ffn_r2, d, bias=False)
            if zero_init:
                nn.init.zeros_(self.o_proj.weight)
                nn.init.zeros_(self.w2.weight)
        else:
            self.w12 = nn.Linear(d, 2 * ffn, bias=False)
            self.w3 = nn.Linear(ffn, d, bias=False)
            if zero_init:
                nn.init.zeros_(self.o_proj.weight)
                nn.init.zeros_(self.w3.weight)

    def forward(
        self,
        x: torch.Tensor,
        v0: torch.Tensor | None = None,
        val_res_lambda: torch.Tensor | None = None,
        return_v: bool = False,
        shared_smol_w: nn.Linear | None = None,
    ):
        B = x.shape[0]
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, 64, 3, self.heads, self.hd)
        q, k, v = qkv.unbind(dim=2)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)
        v_raw = v
        if v0 is not None and val_res_lambda is not None:
            lam = val_res_lambda.to(v.dtype)
            v = (1.0 - lam) * v + lam * v0
        bias = self.rel_bias.unsqueeze(0)
        if self.smol_r > 0:
            s = F.silu(self.smol_fc1(self.smol_c(h).reshape(B, -1)))
            u_s = self.smol_u(s).view(B, self.heads, 64, self.smol_r)
            v_s = self.smol_v(s).view(B, self.heads, 64, self.smol_r)
            bias = bias + torch.matmul(u_s, v_s.transpose(-1, -2)) * (self.smol_r ** -0.5)
        elif self.shared_smol_d > 0 and shared_smol_w is not None:
            sg = F.silu(self.smol_norm(self.smol_fc1(self.smol_c(h).reshape(B, -1))))
            sw = self.smol_p(sg).view(B, self.heads, self.shared_smol_d)
            bias = bias + shared_smol_w(sw).view(B, self.heads, 64, 64)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        x = x + self.o_proj(out.transpose(1, 2).reshape(B, 64, -1))

        if self.relu2_ffn:
            x = x + self.w2(F.relu(self.w1(self.norm2(x))).square())
        else:
            u, g = self.w12(self.norm2(x)).chunk(2, dim=-1)
            x = x + self.w3(F.silu(g) * u)
        if return_v:
            return x, v_raw
        return x


class Lc0AttentionPolicyHead(nn.Module):
    """Exact Lc0 1858-move bilinear attention policy head with dedicated Q/R/B promo offsets."""
    def __init__(self, d: int, pd: int = 48, pol_adapter: bool = False, pol_softcap: float = 0.0):
        super().__init__()
        self.pd = pd
        self.pol_adapter = pol_adapter
        self.pol_softcap = float(pol_softcap)
        if pol_adapter:
            self.pol_ad1 = nn.Linear(d, d // 2)
            self.pol_ad2 = nn.Linear(d // 2, d)
            nn.init.zeros_(self.pol_ad2.weight)
            nn.init.zeros_(self.pol_ad2.bias)
            self.pol_bias = nn.Parameter(torch.zeros(1858))
        self.q_proj = nn.Linear(d, pd, bias=False)
        self.k_proj = nn.Linear(d, pd, bias=False)
        # Dedicated promotion deltas for Q(1), R(2), B(3) keyed off destination rank-8 square token
        self.promo_proj = nn.Linear(d, 3, bias=True)
        nn.init.zeros_(self.promo_proj.weight)
        nn.init.zeros_(self.promo_proj.bias)

        flat_idx = torch.tensor(LC0_FLAT_IDX, dtype=torch.long)
        self.register_buffer("flat_idx", flat_idx)

        # Indices of the 66 explicit promotion moves (1792..1857)
        promo_pos = [i for i, p in enumerate(LC0_PROMO) if p > 0]
        assert promo_pos == list(range(1792, 1858)), "Expected promo moves at 1792..1857"
        promo_to_sq = torch.tensor([LC0_TO[i] for i in promo_pos], dtype=torch.long)
        promo_cls = torch.tensor([LC0_PROMO[i] - 1 for i in promo_pos], dtype=torch.long)  # 0=Q,1=R,2=B
        self.register_buffer("promo_to_sq", promo_to_sq)
        self.register_buffer("promo_cls", promo_cls)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        # tokens: [B, 64, D]
        if self.pol_adapter:
            tokens = tokens + self.pol_ad2(F.silu(self.pol_ad1(tokens)))
        q = self.q_proj(tokens)
        k = self.k_proj(tokens)
        mat = torch.bmm(q, k.transpose(1, 2)) * (self.pd ** -0.5)  # [B, 64, 64]
        base = mat.reshape(tokens.shape[0], 4096).index_select(1, self.flat_idx)  # [B, 1858]

        # Add promotion offset for indices 1792..1857 (Q, R, B)
        p_off = self.promo_proj(tokens)  # [B, 64, 3]
        # Gather p_off[:, promo_to_sq, promo_cls] in an ONNX-friendly way:
        p_flat = p_off.reshape(tokens.shape[0], 64 * 3)
        p_gather_idx = self.promo_to_sq * 3 + self.promo_cls
        p_delta = p_flat.index_select(1, p_gather_idx)  # [B, 66]

        # Split + cat avoids in-place scatter issues in torch.compile & ONNX
        out = torch.cat([base[:, :1792], base[:, 1792:] + p_delta], dim=1)
        if self.pol_adapter:
            out = out + self.pol_bias
        if self.pol_softcap > 0.0:
            out = self.pol_softcap * torch.tanh(out / self.pol_softcap)
        return out


class HybridConvAttnNet(nn.Module):
    """High-speed Hybrid SE+GlobalPool ConvNet + Global Chess Attention Backbone.
    Main outputs (inference & Lc0 ONNX): policy [B,1858], wdl_logits [B,3], mlh [B,1]
    Aux outputs (training only, 0% eval cost): q_aux_logits [B,3], fut_board [B,64,13], child_q_mat [B,4096]
    """
    def __init__(
        self,
        in_c: int = 34,
        c: int = 128,
        c_conv: int = 0,
        n_conv: int = 6,
        n_attn: int = 2,
        heads: int = 4,
        ffn: int = 256,
        pol_d: int = 48,
        smol_r: int = 0,
        val_fc_d: int = 128,
        val_proj_d: int = 32,
        use_tac_aux: bool = False,
        use_opp_aux: bool = False,
        use_err_head: bool = False,
        use_st_val: bool = False,
        use_fut2_aux: bool = False,
        use_tac2_aux: bool = False,
        use_hl_gauss: bool = False,
        global_stem: bool = False,
        block_type: str = "std",
        c_mid: int = 0,
        attn_val_head: bool = False,
        pol_adapter: bool = False,
        zero_se_bias: bool = False,
        x0_skips: bool = False,
        val_res: bool = False,
        relu2_ffn: bool = False,
        pol_softcap: float = 0.0,
        unrect_conv: bool = False,
        use_opt_pol_aux: bool = False,
        use_pv2_aux: bool = False,
        use_opp3_aux: bool = False,
        use_st4_val: bool = False,
        use_st20_val: bool = False,
        val_dropout: float = 0.0,
        shared_smol_d: int = 0,
        val_glob: bool = False,
    ):
        super().__init__()
        self.in_c = in_c
        self.c = c
        self.c_conv = c_conv if c_conv > 0 else c
        self.val_dropout = float(val_dropout)
        self.shared_smol_d = int(shared_smol_d)
        self.val_glob = bool(val_glob)
        self.use_tac_aux = use_tac_aux
        self.use_opp_aux = use_opp_aux
        self.use_err_head = use_err_head
        self.use_st_val = use_st_val
        self.use_fut2_aux = use_fut2_aux
        self.use_tac2_aux = use_tac2_aux
        self.use_hl_gauss = use_hl_gauss
        self.global_stem = global_stem
        self.attn_val_head = attn_val_head
        self.pol_adapter = pol_adapter
        self.x0_skips = x0_skips
        self.val_res = bool(val_res or x0_skips)
        self.relu2_ffn = relu2_ffn
        self.pol_softcap = float(pol_softcap)
        self.unrect_conv = unrect_conv
        self.use_opt_pol_aux = use_opt_pol_aux
        self.use_pv2_aux = use_pv2_aux
        self.use_opp3_aux = use_opp3_aux
        self.use_st4_val = use_st4_val
        self.use_st20_val = use_st20_val
        self.stem = nn.Sequential(
            nn.Conv2d(in_c, self.c_conv, 3, padding=1, bias=False),
            nn.BatchNorm2d(self.c_conv),
            nn.SiLU(),
        )
        if global_stem:
            self.gstem_fc1 = nn.Linear(12 * 64, 128)
            self.gstem_fc2 = nn.Linear(128, self.c_conv)
            nn.init.zeros_(self.gstem_fc2.weight)
            nn.init.zeros_(self.gstem_fc2.bias)
        mid = c_mid if c_mid > 0 else (self.c_conv // 2)
        if block_type == "bn":
            self.convs = nn.ModuleList([BottleneckSEResBlock(self.c_conv, mid) for _ in range(n_conv)])
        elif block_type == "nbt":
            self.convs = nn.ModuleList([NestedBottleneckSEResBlock(self.c_conv, mid) for _ in range(n_conv)])
        elif block_type == "cnxt":
            self.convs = nn.ModuleList([ConvNeXtSEResBlock(self.c_conv) for _ in range(n_conv)])
        else:
            self.convs = nn.ModuleList([
                GlobalPoolSEResBlock(self.c_conv, zero_se_bias=zero_se_bias, unrect=unrect_conv)
                for _ in range(n_conv)
            ])
        self.conv_to_attn = nn.Linear(self.c_conv, self.c, bias=False) if self.c_conv != self.c else None
        self.pos_emb = nn.Parameter(torch.randn(1, 64, c) * 0.02)
        self.attns = nn.ModuleList([
            ChessAttnBlock(c, heads, ffn, smol_r=smol_r, relu2_ffn=relu2_ffn, shared_smol_d=self.shared_smol_d)
            for _ in range(n_attn)
        ])
        if self.shared_smol_d > 0:
            self.smol_w = nn.Linear(self.shared_smol_d, 64 * 64, bias=False)
            nn.init.normal_(self.smol_w.weight, 0.0, 0.02)
        else:
            self.smol_w = None
        if x0_skips:
            if n_conv > 0:
                self.conv_alpha = nn.Parameter(torch.ones(n_conv))
                self.conv_beta = nn.Parameter(torch.zeros(n_conv))
            if n_conv // 2 > 0:
                self.unet_gamma = nn.Parameter(torch.zeros(n_conv // 2))
        if self.val_res and n_attn >= 2:
            self.val_res_lambda = nn.Parameter(torch.zeros(n_attn - 1))
        self.norm_f = RMSNorm(c)

        # Main heads
        self.policy_head = Lc0AttentionPolicyHead(c, pol_d, pol_adapter=pol_adapter, pol_softcap=pol_softcap)
        if attn_val_head:
            # Compact Attention-Pooled Focal Value Head (~127k params @ C=160 vs 399k flat head)
            self.val_k = 4
            self.val_proj_queries = nn.Parameter(torch.randn(self.val_k, c) * 0.02)
            self.val_proj_attn = nn.Linear(c, 32)
            self.val_proj_glob = nn.Linear(2 * c, 64)
            self.val_proj_s = nn.Linear(c, 12)
            self.val_proj_s_fc = nn.Linear(64 * 12, 64)
            self.val_fc = nn.Linear(self.val_k * 32 + 64 + 64, val_fc_d)
        else:
            self.val_proj = nn.Linear(c, val_proj_d)
            self.val_fc = nn.Linear(64 * val_proj_d, val_fc_d)
            if self.val_glob:
                self.val_glob_fc = nn.Linear(2 * c, val_fc_d, bias=False)
                nn.init.zeros_(self.val_glob_fc.weight)
        self.wdl_head = nn.Linear(val_fc_d, 3)
        self.mlh_head = nn.Linear(val_fc_d, 1)
        if use_err_head:
            self.err_head = nn.Linear(val_fc_d, 1)  # predicts (Q_pred - Q_target)^2 for PR #2412 + F4b!
            nn.init.zeros_(self.err_head.weight)
            nn.init.constant_(self.err_head.bias, -1.0)

        # Train-only auxiliary heads (pure rules-of-chess targets, stripped at eval!)
        self.q_aux_head = nn.Linear(val_fc_d, 3)    # predicts post-hoc SoftTarget WDL
        if use_st_val:
            self.st_val_head = nn.Linear(val_fc_d, 3)  # KataGo +10-ply short-term tactical WDL (0ms eval!)
            nn.init.zeros_(self.st_val_head.weight)
            nn.init.zeros_(self.st_val_head.bias)
        if use_st4_val:
            self.st4_val_head = nn.Linear(val_fc_d, 3)  # +4-ply tactical WDL aux head (0ms eval!)
            nn.init.zeros_(self.st4_val_head.weight)
            nn.init.zeros_(self.st4_val_head.bias)
        if use_st20_val:
            self.st20_val_head = nn.Linear(val_fc_d, 3)  # +20-ply strategic WDL aux head (0ms eval!)
            nn.init.zeros_(self.st20_val_head.weight)
            nn.init.zeros_(self.st20_val_head.bias)
        if use_hl_gauss:
            self.hl_val_head = nn.Linear(val_fc_d, 31)  # 31-bin HL-Gauss categorical value aux head (0ms eval!)
            nn.init.zeros_(self.hl_val_head.weight)
            nn.init.zeros_(self.hl_val_head.bias)
        self.fut_head = nn.Linear(c, 13)            # predicts board occupancy +6 plies ahead
        self.cq_q = nn.Linear(c, 32, bias=False)    # predicts visited child Q(s, a) in [-1, 1]
        self.cq_k = nn.Linear(c, 32, bias=False)
        if use_tac_aux:
            self.tac_head = nn.Linear(c, 16)        # predicts 16 pure rules-only attack/check/pin planes!
        if use_opp_aux:
            self.opp_q = nn.Linear(c, 32, bias=False)  # predicts opponent's actual reply move on ply t+1!
            self.opp_k = nn.Linear(c, 32, bias=False)
        if use_fut2_aux:
            self.fut2_head = nn.Linear(c, 13)       # predicts board occupancy +2 plies ahead (0ms eval!)
        if use_tac2_aux:
            self.tac2_head = nn.Linear(c, 6)        # predicts 6 pure-rules multi-attack/hanging planes (0ms eval!)
        if use_opt_pol_aux:
            self.opt_pol_q = nn.Linear(c, 32, bias=False)  # KataGo/Lc0 optimistic policy aux head (0ms eval!)
            self.opt_pol_k = nn.Linear(c, 32, bias=False)
        if use_pv2_aux:
            self.pv2_q = nn.Linear(c, 32, bias=False)      # +2-ply own-continuation move aux head (0ms eval!)
            self.pv2_k = nn.Linear(c, 32, bias=False)
        if use_opp3_aux:
            self.opp3_q = nn.Linear(c, 32, bias=False)     # +3-ply opponent counter-reply move aux head (0ms eval!)
            self.opp3_k = nn.Linear(c, 32, bias=False)

        # Near-zero init on output heads for calm initial gradients
        for m in (self.wdl_head, self.mlh_head, self.q_aux_head):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def _trunk(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        if self.global_stem:
            g = self.gstem_fc2(F.silu(self.gstem_fc1(x[:, :12].flatten(1))))
            h = h + g.unsqueeze(-1).unsqueeze(-1)
        if self.x0_skips:
            h0 = h
            n_conv = len(self.convs)
            n_half = n_conv // 2
            dec_start = n_conv - n_half
            h_enc = []
            for i, blk in enumerate(self.convs):
                h = self.conv_alpha[i].to(h.dtype) * h + self.conv_beta[i].to(h.dtype) * h0
                if n_half > 0 and i >= dec_start:
                    k = i - dec_start
                    h = h + self.unet_gamma[k].to(h.dtype) * h_enc[n_half - 1 - k]
                h = blk(h)
                if i < n_half:
                    h_enc.append(h)
            t = h.flatten(2).transpose(1, 2)  # [B, 64, C_conv]
            if self.conv_to_attn is not None:
                t = self.conv_to_attn(t)      # [B, 64, C]
            t = t + self.pos_emb              # [B, 64, C]
            v0 = None
            n_attn = len(self.attns)
            for i, ab in enumerate(self.attns):
                if i == 0 and n_attn >= 2:
                    t, v0 = ab(t, return_v=True)
                elif i >= 1 and v0 is not None:
                    t = ab(t, v0=v0, val_res_lambda=self.val_res_lambda[i - 1])
                else:
                    t = ab(t)
            return self.norm_f(t)
        for blk in self.convs:
            h = blk(h)
        t = h.flatten(2).transpose(1, 2)  # [B, 64, C_conv]
        if self.conv_to_attn is not None:
            t = self.conv_to_attn(t)      # [B, 64, C]
        t = t + self.pos_emb              # [B, 64, C]
        if self.val_res and len(self.attns) >= 2:
            v0 = None
            for i, ab in enumerate(self.attns):
                if i == 0:
                    t, v0 = ab(t, return_v=True, shared_smol_w=self.smol_w)
                else:
                    t = ab(t, v0=v0, val_res_lambda=self.val_res_lambda[i - 1], shared_smol_w=self.smol_w)
        else:
            for ab in self.attns:
                t = ab(t, shared_smol_w=self.smol_w)
        return self.norm_f(t)

    def _value_trunk(self, t: torch.Tensor) -> torch.Tensor:
        if not self.attn_val_head:
            h_v = self.val_fc(F.silu(self.val_proj(t)).flatten(1))
            if self.val_glob:
                g_mean = t.mean(dim=1)
                g_rms = torch.sqrt(t.pow(2).mean(dim=1) + 1e-4)
                h_v = h_v + self.val_glob_fc(torch.cat([g_mean, g_rms], dim=1))
            return F.silu(h_v)
        # 1. K=4 learned-query dot-product attention pooling over the 64 normalized square tokens
        scores = F.linear(t, self.val_proj_queries) * (self.c ** -0.5)  # [B, 64, K]
        attn_w = F.softmax(scores, dim=1)                               # [B, 64, K]
        pooled = torch.bmm(attn_w.transpose(1, 2), t)                   # [B, K, C]
        v_attn = self.val_proj_attn(pooled).flatten(1)                  # [B, 128]
        # 2. Global [mean, rms] pooling over 64 squares
        g_mean = t.mean(dim=1)
        g_rms = torch.sqrt(t.pow(2).mean(dim=1) + 1e-4)
        v_glob = self.val_proj_glob(torch.cat([g_mean, g_rms], dim=1))  # [B, 64]
        # 3. Compact spatial residual: Linear(C, 12) directly on token tensor (zero permute!) -> Linear(768, 64)
        v_spat = self.val_proj_s_fc(F.silu(self.val_proj_s(t)).flatten(1))  # [B, 64]
        return F.silu(self.val_fc(F.silu(torch.cat([v_attn, v_glob, v_spat], dim=1))))

    def forward_infer(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fast inference forward (main heads only)."""
        t = self._trunk(x)
        pol = self.policy_head(t)
        v = self._value_trunk(t)
        wdl_logits = self.wdl_head(v)
        mlh = self.mlh_head(v)
        return pol, wdl_logits, mlh

    def forward_infer_full(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fast inference forward returning (pol, wdl_logits, mlh, err) for uncertainty-weighted DAG MCTS."""
        t = self._trunk(x)
        pol = self.policy_head(t)
        v = self._value_trunk(t)
        wdl_logits = self.wdl_head(v)
        mlh = self.mlh_head(v)
        err = F.softplus(self.err_head(v)) if self.use_err_head else torch.full_like(mlh, 0.25)
        return pol, wdl_logits, mlh, err

    def forward_infer_cq(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fast inference forward returning (pol, wdl_logits, mlh, cq_1858) for opt-in child_q prior."""
        t = self._trunk(x)
        pol = self.policy_head(t)
        v = self._value_trunk(t)
        wdl_logits = self.wdl_head(v)
        mlh = self.mlh_head(v)
        cq_mat = torch.bmm(self.cq_q(t), self.cq_k(t).transpose(1, 2)) * (32.0 ** -0.5)
        cq_1858 = torch.tanh(cq_mat.reshape(x.shape[0], 4096).index_select(1, self.policy_head.flat_idx))
        return pol, wdl_logits, mlh, cq_1858

    def forward_infer_full_cq(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fast inference forward returning (pol, wdl_logits, mlh, err, cq_1858)."""
        t = self._trunk(x)
        pol = self.policy_head(t)
        v = self._value_trunk(t)
        wdl_logits = self.wdl_head(v)
        mlh = self.mlh_head(v)
        err = F.softplus(self.err_head(v)) if self.use_err_head else torch.full_like(mlh, 0.25)
        cq_mat = torch.bmm(self.cq_q(t), self.cq_k(t).transpose(1, 2)) * (32.0 ** -0.5)
        cq_1858 = torch.tanh(cq_mat.reshape(x.shape[0], 4096).index_select(1, self.policy_head.flat_idx))
        return pol, wdl_logits, mlh, err, cq_1858

    def forward_train(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Full training forward including rules-only dense auxiliary heads."""
        t = self._trunk(x)
        pol = self.policy_head(t)
        v = self._value_trunk(t)
        if self.val_dropout > 0.0:
            v = F.dropout(v, p=self.val_dropout, training=self.training)
        wdl_logits = self.wdl_head(v)
        mlh = self.mlh_head(v).squeeze(-1)
        q_aux_logits = self.q_aux_head(v)
        fut_logits = self.fut_head(t)  # [B, 64, 13]
        cq_mat = torch.bmm(self.cq_q(t), self.cq_k(t).transpose(1, 2)) * (32.0 ** -0.5)
        cq_1858 = torch.tanh(cq_mat.reshape(x.shape[0], 4096).index_select(1, self.policy_head.flat_idx))
        out = {
            "pol": pol,
            "wdl": wdl_logits,
            "mlh": mlh,
            "q_aux": q_aux_logits,
            "fut": fut_logits,
            "child_q": cq_1858,
        }
        if self.use_tac_aux:
            out["tac"] = self.tac_head(t)  # [B, 64, 16]
        if self.use_opp_aux:
            out["opp_pol"] = torch.bmm(self.opp_q(t), self.opp_k(t).transpose(1, 2)).reshape(x.shape[0], 4096) * (32.0 ** -0.5)
        if self.use_err_head:
            out["err"] = F.softplus(self.err_head(v)).squeeze(-1)
        if self.use_st_val:
            out["st_val"] = self.st_val_head(v)
        if self.use_st4_val:
            out["st4_val"] = self.st4_val_head(v)
        if self.use_st20_val:
            out["st20_val"] = self.st20_val_head(v)
        if self.use_hl_gauss:
            out["hl_val"] = self.hl_val_head(v)
        if self.use_fut2_aux:
            out["fut2"] = self.fut2_head(t)  # [B, 64, 13]
        if self.use_tac2_aux:
            out["tac2"] = self.tac2_head(t)  # [B, 64, 6]
        if self.use_opt_pol_aux:
            opt_mat = torch.bmm(self.opt_pol_q(t), self.opt_pol_k(t).transpose(1, 2)) * (32.0 ** -0.5)
            out["opt_pol"] = opt_mat.reshape(x.shape[0], 4096).index_select(1, self.policy_head.flat_idx)
        if self.use_pv2_aux:
            out["pv2_pol"] = torch.bmm(self.pv2_q(t), self.pv2_k(t).transpose(1, 2)).reshape(x.shape[0], 4096) * (32.0 ** -0.5)
        if self.use_opp3_aux:
            out["opp3_pol"] = torch.bmm(self.opp3_q(t), self.opp3_k(t).transpose(1, 2)).reshape(x.shape[0], 4096) * (32.0 ** -0.5)
        return out

    def forward(self, x: torch.Tensor):
        return self.forward_infer(x)


class FastChessformerNet(nn.Module):
    """Pure Attention Chessformer (no Conv2d -> needs zero cuDNN in Lc0 ONNX!)."""
    def __init__(
        self,
        in_c: int = 34,
        d: int = 192,
        layers: int = 6,
        heads: int = 6,
        ffn: int = 256,
        pol_d: int = 48,
    ):
        super().__init__()
        self.in_c = in_c
        self.c = d
        self.embed = nn.Linear(in_c, d)
        self.pos_emb = nn.Parameter(torch.randn(1, 64, d) * 0.02)
        self.blocks = nn.ModuleList([ChessAttnBlock(d, heads, ffn) for _ in range(layers)])
        self.norm_f = RMSNorm(d)

        self.policy_head = Lc0AttentionPolicyHead(d, pol_d)
        self.val_proj = nn.Linear(d, 32)
        self.val_fc = nn.Linear(64 * 32, 128)
        self.wdl_head = nn.Linear(128, 3)
        self.mlh_head = nn.Linear(128, 1)

        self.q_aux_head = nn.Linear(128, 3)
        self.fut_head = nn.Linear(d, 13)
        self.cq_q = nn.Linear(d, 32, bias=False)
        self.cq_k = nn.Linear(d, 32, bias=False)

        for m in (self.wdl_head, self.mlh_head, self.q_aux_head):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def _trunk(self, x: torch.Tensor) -> torch.Tensor:
        t = self.embed(x.flatten(2).transpose(1, 2)) + self.pos_emb
        for blk in self.blocks:
            t = blk(t)
        return self.norm_f(t)

    def forward_infer(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        t = self._trunk(x)
        pol = self.policy_head(t)
        v = F.silu(self.val_fc(F.silu(self.val_proj(t)).flatten(1)))
        return pol, self.wdl_head(v), self.mlh_head(v)

    def forward_infer_cq(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        t = self._trunk(x)
        pol = self.policy_head(t)
        v = F.silu(self.val_fc(F.silu(self.val_proj(t)).flatten(1)))
        cq_mat = torch.bmm(self.cq_q(t), self.cq_k(t).transpose(1, 2)) * (32.0 ** -0.5)
        cq_1858 = torch.tanh(cq_mat.reshape(x.shape[0], 4096).index_select(1, self.policy_head.flat_idx))
        return pol, self.wdl_head(v), self.mlh_head(v), cq_1858

    def forward_train(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        t = self._trunk(x)
        pol = self.policy_head(t)
        v = F.silu(self.val_fc(F.silu(self.val_proj(t)).flatten(1)))
        cq_mat = torch.bmm(self.cq_q(t), self.cq_k(t).transpose(1, 2)) * (32.0 ** -0.5)
        cq_1858 = torch.tanh(cq_mat.reshape(x.shape[0], 4096).index_select(1, self.policy_head.flat_idx))
        return {
            "pol": pol,
            "wdl": self.wdl_head(v),
            "mlh": self.mlh_head(v).squeeze(-1),
            "q_aux": self.q_aux_head(v),
            "fut": self.fut_head(t),
            "child_q": cq_1858,
        }

    def forward(self, x: torch.Tensor):
        return self.forward_infer(x)


def build_model(arch: str = "hybrid_6c2a_128", in_c: int = 34, use_tac_aux: bool = False,
                use_opp_aux: bool = False, use_err_head: bool = False, use_st_val: bool = False,
                use_fut2_aux: bool = False, use_tac2_aux: bool = False,
                use_hl_gauss: bool = False, global_stem: bool = False,
                attn_val_head: bool = False, pol_adapter: bool = False,
                x0_skips: bool = False, val_res: bool = False, relu2_ffn: bool = False, pol_softcap: float = 0.0,
                unrect_conv: bool = False, use_opt_pol_aux: bool = False,
                use_pv2_aux: bool = False, use_opp3_aux: bool = False,
                use_st4_val: bool = False, use_st20_val: bool = False,
                val_dropout: float = 0.0, shared_smol_d: int = 0, val_glob: bool = False) -> nn.Module:
    kw = dict(in_c=in_c, use_tac_aux=use_tac_aux, use_opp_aux=use_opp_aux,
              use_err_head=use_err_head, use_st_val=use_st_val,
              use_fut2_aux=use_fut2_aux, use_tac2_aux=use_tac2_aux,
              use_hl_gauss=use_hl_gauss, global_stem=global_stem,
              attn_val_head=attn_val_head, pol_adapter=pol_adapter,
              x0_skips=x0_skips, val_res=val_res, relu2_ffn=relu2_ffn, pol_softcap=pol_softcap,
              unrect_conv=unrect_conv, use_opt_pol_aux=use_opt_pol_aux,
              use_pv2_aux=use_pv2_aux, use_opp3_aux=use_opp3_aux,
              use_st4_val=use_st4_val, use_st20_val=use_st20_val,
              val_dropout=val_dropout, shared_smol_d=shared_smol_d, val_glob=val_glob)
    kw_v2 = dict(in_c=in_c, use_tac_aux=use_tac_aux, use_opp_aux=use_opp_aux,
                 use_err_head=use_err_head, use_st_val=use_st_val,
                 use_fut2_aux=use_fut2_aux, use_tac2_aux=use_tac2_aux,
                 use_hl_gauss=use_hl_gauss, global_stem=global_stem,
                 attn_val_head=True, pol_adapter=True, zero_se_bias=True,
                 x0_skips=x0_skips, val_res=val_res, relu2_ffn=relu2_ffn, pol_softcap=pol_softcap,
                 unrect_conv=unrect_conv, use_opt_pol_aux=use_opt_pol_aux,
                 use_pv2_aux=use_pv2_aux, use_opp3_aux=use_opp3_aux,
                 use_st4_val=use_st4_val, use_st20_val=use_st20_val)
    kw_val = dict(in_c=in_c, use_tac_aux=use_tac_aux, use_opp_aux=use_opp_aux,
                  use_err_head=use_err_head, use_st_val=use_st_val,
                  use_fut2_aux=use_fut2_aux, use_tac2_aux=use_tac2_aux,
                  use_hl_gauss=use_hl_gauss, global_stem=global_stem,
                  attn_val_head=True, pol_adapter=False, zero_se_bias=True,
                  x0_skips=x0_skips, val_res=val_res, relu2_ffn=relu2_ffn, pol_softcap=pol_softcap,
                  unrect_conv=unrect_conv, use_opt_pol_aux=use_opt_pol_aux,
                  use_pv2_aux=use_pv2_aux, use_opp3_aux=use_opp3_aux,
                  use_st4_val=use_st4_val, use_st20_val=use_st20_val)
    if arch == "hybrid_6c2a_128":
        return HybridConvAttnNet(c=128, n_conv=6, n_attn=2, heads=4, ffn=256, pol_d=48, **kw)
    if arch == "hybrid_6c128_2a160":
        return HybridConvAttnNet(c=160, c_conv=128, n_conv=6, n_attn=2, heads=5, ffn=320, pol_d=64, val_fc_d=192, **kw)
    if arch == "hybrid_6c128_2a160_sv":
        return HybridConvAttnNet(c=160, c_conv=128, n_conv=6, n_attn=2, heads=5, ffn=320, pol_d=64, val_proj_d=16, val_fc_d=128, **kw)
    if arch == "hybrid_5c128_2a160":
        return HybridConvAttnNet(c=160, c_conv=128, n_conv=5, n_attn=2, heads=5, ffn=320, pol_d=64, val_fc_d=192, **kw)
    if arch == "hybrid_4c128_2a160":
        return HybridConvAttnNet(c=160, c_conv=128, n_conv=4, n_attn=2, heads=5, ffn=320, pol_d=64, val_fc_d=192, **kw)
    if arch == "hybrid_4c128_3a160":
        return HybridConvAttnNet(c=160, c_conv=128, n_conv=4, n_attn=3, heads=5, ffn=320, pol_d=64, val_fc_d=192, **kw)
    if arch == "hybrid_3c128_3a160":
        return HybridConvAttnNet(c=160, c_conv=128, n_conv=3, n_attn=3, heads=5, ffn=320, pol_d=64, val_fc_d=192, **kw)
    if arch == "hybrid_3c128_2a160":
        return HybridConvAttnNet(c=160, c_conv=128, n_conv=3, n_attn=2, heads=5, ffn=320, pol_d=64, val_fc_d=192, **kw)
    if arch == "hybrid_3c128_4a160":
        return HybridConvAttnNet(c=160, c_conv=128, n_conv=3, n_attn=4, heads=5, ffn=320, pol_d=64, val_fc_d=192, **kw)
    if arch == "hybrid_2c128_4a160":
        return HybridConvAttnNet(c=160, c_conv=128, n_conv=2, n_attn=4, heads=5, ffn=320, pol_d=64, val_fc_d=192, **kw)
    if arch == "hybrid_2c128_3a160":
        return HybridConvAttnNet(c=160, c_conv=128, n_conv=2, n_attn=3, heads=5, ffn=320, pol_d=64, val_fc_d=192, **kw)
    if arch == "hybrid_1c128_4a160":
        return HybridConvAttnNet(c=160, c_conv=128, n_conv=1, n_attn=4, heads=5, ffn=320, pol_d=64, val_fc_d=192, **kw)
    if arch == "hybrid_1c128_4a160_v256":
        return HybridConvAttnNet(c=160, c_conv=128, n_conv=1, n_attn=4, heads=5, ffn=320, pol_d=64, val_fc_d=256, **kw)
    if arch == "hybrid_1c128_3a160_v256":
        return HybridConvAttnNet(c=160, c_conv=128, n_conv=1, n_attn=3, heads=5, ffn=320, pol_d=64, val_fc_d=256, **kw)
    if arch == "hybrid_1c128_2a160_v256":
        return HybridConvAttnNet(c=160, c_conv=128, n_conv=1, n_attn=2, heads=5, ffn=320, pol_d=64, val_fc_d=256, **kw)
    if arch == "hybrid_1c128_4a128_v256":
        return HybridConvAttnNet(c=128, c_conv=128, n_conv=1, n_attn=4, heads=4, ffn=256, pol_d=48, val_fc_d=256, **kw)
    if arch == "hybrid_1c128_3a128_v192":
        return HybridConvAttnNet(c=128, c_conv=128, n_conv=1, n_attn=3, heads=4, ffn=256, pol_d=48, val_fc_d=192, **kw)
    if arch == "hybrid_1c128_4a160_v320_p80":
        return HybridConvAttnNet(c=160, c_conv=128, n_conv=1, n_attn=4, heads=5, ffn=320, pol_d=80, val_fc_d=320, **kw)
    if arch == "hybrid_1c128_5a160_v256":
        return HybridConvAttnNet(c=160, c_conv=128, n_conv=1, n_attn=5, heads=5, ffn=320, pol_d=64, val_fc_d=256, **kw)
    if arch == "hybrid_1c128_4a192_v256":
        return HybridConvAttnNet(c=192, c_conv=128, n_conv=1, n_attn=4, heads=6, ffn=384, pol_d=64, val_fc_d=256, **kw)
    if arch == "hybrid_1c128_5a192_v256":
        return HybridConvAttnNet(c=192, c_conv=128, n_conv=1, n_attn=5, heads=6, ffn=384, pol_d=64, val_fc_d=256, **kw)
    if arch == "hybrid_1c128_4a224_v256":
        return HybridConvAttnNet(c=224, c_conv=128, n_conv=1, n_attn=4, heads=7, ffn=448, pol_d=64, val_fc_d=256, **kw)
    if arch == "hybrid_1c128_4a256_v256":
        return HybridConvAttnNet(c=256, c_conv=128, n_conv=1, n_attn=4, heads=8, ffn=512, pol_d=64, val_fc_d=256, **kw)
    if arch == "hybrid_1cnxt128_4a160":
        return HybridConvAttnNet(c=160, c_conv=128, n_conv=1, n_attn=4, heads=5, ffn=320, pol_d=64, val_fc_d=192, block_type="cnxt", **kw)
    if arch == "hybrid_1c128_4a160_smol8":
        return HybridConvAttnNet(c=160, c_conv=128, n_conv=1, n_attn=4, heads=5, ffn=320, pol_d=64, val_fc_d=192, smol_r=8, **kw)
    if arch == "hybrid_1c128_4a160_val":
        return HybridConvAttnNet(c=160, c_conv=128, n_conv=1, n_attn=4, heads=5, ffn=320, pol_d=64, val_fc_d=192, **kw_val)
    if arch == "hybrid_1c128_5a160":
        return HybridConvAttnNet(c=160, c_conv=128, n_conv=1, n_attn=5, heads=5, ffn=320, pol_d=64, val_fc_d=192, **kw)
    if arch == "hybrid_1c128_4a160_ffn416":
        return HybridConvAttnNet(c=160, c_conv=128, n_conv=1, n_attn=4, heads=5, ffn=416, pol_d=64, val_fc_d=192, **kw)
    if arch == "hybrid_0c128_5a160":
        return HybridConvAttnNet(c=160, c_conv=128, n_conv=0, n_attn=5, heads=5, ffn=320, pol_d=64, val_fc_d=192, **kw)
    if arch == "hybrid_0c160_6a160":
        return HybridConvAttnNet(c=160, c_conv=160, n_conv=0, n_attn=6, heads=5, ffn=320, pol_d=64, val_fc_d=192, **kw)
    if arch == "hybrid_0c192_4a192":
        return HybridConvAttnNet(c=192, c_conv=192, n_conv=0, n_attn=4, heads=6, ffn=384, pol_d=64, val_fc_d=192, **kw)
    if arch == "hybrid_0c192_5a192":
        return HybridConvAttnNet(c=192, c_conv=192, n_conv=0, n_attn=5, heads=6, ffn=384, pol_d=64, val_fc_d=192, **kw)
    if arch == "hybrid_0c192_6a192":
        return HybridConvAttnNet(c=192, c_conv=192, n_conv=0, n_attn=6, heads=6, ffn=384, pol_d=64, val_fc_d=192, **kw)
    if arch == "hybrid_1c128_4a192":
        return HybridConvAttnNet(c=192, c_conv=128, n_conv=1, n_attn=4, heads=6, ffn=384, pol_d=64, val_fc_d=192, **kw)
    if arch == "hybrid_2c128_3a192":
        return HybridConvAttnNet(c=192, c_conv=128, n_conv=2, n_attn=3, heads=6, ffn=384, pol_d=64, val_fc_d=192, **kw)
    if arch == "hybrid_2c128_4a192":
        return HybridConvAttnNet(c=192, c_conv=128, n_conv=2, n_attn=4, heads=6, ffn=384, pol_d=64, val_fc_d=192, **kw)
    if arch == "hybrid_4c128_2a192":
        return HybridConvAttnNet(c=192, c_conv=128, n_conv=4, n_attn=2, heads=6, ffn=384, pol_d=64, val_fc_d=192, **kw)
    if arch == "hybrid_6c112_2a160":
        return HybridConvAttnNet(c=160, c_conv=112, n_conv=6, n_attn=2, heads=5, ffn=320, pol_d=64, val_fc_d=192, **kw)
    if arch == "hybrid_6c128_3a160":
        return HybridConvAttnNet(c=160, c_conv=128, n_conv=6, n_attn=3, heads=5, ffn=320, pol_d=64, val_fc_d=192, **kw)
    if arch == "hybrid_6c128_2a192":
        return HybridConvAttnNet(c=192, c_conv=128, n_conv=6, n_attn=2, heads=6, ffn=384, pol_d=64, val_fc_d=192, **kw)
    if arch == "hybrid_5c128_2a192":
        return HybridConvAttnNet(c=192, c_conv=128, n_conv=5, n_attn=2, heads=6, ffn=384, pol_d=64, val_fc_d=192, **kw)
    if arch == "hybrid_6c2a_128_v2":
        return HybridConvAttnNet(c=128, n_conv=6, n_attn=2, heads=4, ffn=256, pol_d=48, **kw_v2)
    if arch == "hybrid_6c2a_160_v2":
        return HybridConvAttnNet(c=160, n_conv=6, n_attn=2, heads=5, ffn=320, pol_d=64, val_fc_d=192, **kw_v2)
    if arch == "hybrid_6c2a_192_v2":
        return HybridConvAttnNet(c=192, n_conv=6, n_attn=2, heads=6, ffn=384, pol_d=64, val_fc_d=192, **kw_v2)
    if arch == "hybrid_6c2a_128_val":
        return HybridConvAttnNet(c=128, n_conv=6, n_attn=2, heads=4, ffn=256, pol_d=48, **kw_val)
    if arch == "hybrid_6c2a_160_val":
        return HybridConvAttnNet(c=160, n_conv=6, n_attn=2, heads=5, ffn=320, pol_d=64, val_fc_d=192, **kw_val)
    if arch == "hybrid_6c2a_192_val":
        return HybridConvAttnNet(c=192, n_conv=6, n_attn=2, heads=6, ffn=384, pol_d=64, val_fc_d=192, **kw_val)
    if arch == "hybrid_6c2a_128_bh":
        return HybridConvAttnNet(c=128, n_conv=6, n_attn=2, heads=4, ffn=256, pol_d=64, val_proj_d=48, val_fc_d=256, **kw)
    if arch == "hybrid_6c2a_144":
        return HybridConvAttnNet(c=144, n_conv=6, n_attn=2, heads=4, ffn=288, pol_d=64, val_proj_d=40, val_fc_d=256, **kw)
    if arch == "hybrid_6c3a_128":
        return HybridConvAttnNet(c=128, n_conv=6, n_attn=3, heads=4, ffn=256, pol_d=64, val_fc_d=192, **kw)
    if arch == "hybrid_6c4a_128":
        return HybridConvAttnNet(c=128, n_conv=6, n_attn=4, heads=4, ffn=256, pol_d=64, val_fc_d=192, **kw)
    if arch == "hybrid_2c4a_128":
        return HybridConvAttnNet(c=128, n_conv=2, n_attn=4, heads=4, ffn=256, pol_d=64, val_fc_d=192, **kw)
    if arch == "hybrid_2c6a_128":
        return HybridConvAttnNet(c=128, n_conv=2, n_attn=6, heads=4, ffn=256, pol_d=64, val_fc_d=192, **kw)
    if arch == "hybrid_2c8a_128":
        return HybridConvAttnNet(c=128, n_conv=2, n_attn=8, heads=4, ffn=256, pol_d=64, val_fc_d=192, **kw)
    if arch == "hybrid_2c6a_128_smol":
        return HybridConvAttnNet(c=128, n_conv=2, n_attn=6, heads=4, ffn=256, pol_d=64, smol_r=8, val_fc_d=192, **kw)
    if arch == "hybrid_2c4a_160":
        return HybridConvAttnNet(c=160, n_conv=2, n_attn=4, heads=5, ffn=320, pol_d=64, val_fc_d=192, **kw)
    if arch == "hybrid_1c6a_160":
        return HybridConvAttnNet(c=160, n_conv=1, n_attn=6, heads=5, ffn=320, pol_d=64, val_fc_d=192, **kw)
    if arch == "hybrid_1c8a_160":
        return HybridConvAttnNet(c=160, n_conv=1, n_attn=8, heads=5, ffn=320, pol_d=64, val_fc_d=192, **kw)
    if arch == "hybrid_1c6a_160_smol":
        return HybridConvAttnNet(c=160, n_conv=1, n_attn=6, heads=5, ffn=320, pol_d=64, smol_r=8, val_fc_d=192, **kw)
    if arch == "hybrid_0c8a_160":
        return HybridConvAttnNet(c=160, n_conv=0, n_attn=8, heads=5, ffn=320, pol_d=64, val_fc_d=192, **kw)
    if arch == "hybrid_0c10a_160":
        return HybridConvAttnNet(c=160, n_conv=0, n_attn=10, heads=5, ffn=320, pol_d=64, val_fc_d=192, **kw)
    if arch == "hybrid_1c6a_192":
        return HybridConvAttnNet(c=192, n_conv=1, n_attn=6, heads=6, ffn=384, pol_d=64, val_fc_d=256, **kw)
    if arch == "hybrid_0c8a_192":
        return HybridConvAttnNet(c=192, n_conv=0, n_attn=8, heads=6, ffn=384, pol_d=64, val_fc_d=256, **kw)
    if arch == "hybrid_8c3a_128":
        return HybridConvAttnNet(c=128, n_conv=8, n_attn=3, heads=4, ffn=256, pol_d=64, val_fc_d=192, **kw)
    if arch == "hybrid_6c3a_160":
        return HybridConvAttnNet(c=160, n_conv=6, n_attn=3, heads=5, ffn=320, pol_d=64, val_fc_d=192, **kw)
    if arch == "hybrid_6c2a_192":
        return HybridConvAttnNet(c=192, n_conv=6, n_attn=2, heads=6, ffn=384, pol_d=64, val_fc_d=192, **kw)
    if arch == "hybrid_6c3a_192":
        return HybridConvAttnNet(c=192, n_conv=6, n_attn=3, heads=6, ffn=384, pol_d=64, val_fc_d=192, **kw)
    if arch == "hybrid_6c4a_192":
        return HybridConvAttnNet(c=192, n_conv=6, n_attn=4, heads=6, ffn=384, pol_d=64, val_fc_d=256, **kw)
    if arch == "hybrid_8c2a_160":
        return HybridConvAttnNet(c=160, n_conv=8, n_attn=2, heads=5, ffn=320, pol_d=64, val_fc_d=192, **kw)
    if arch == "hybrid_8c2a_192":
        return HybridConvAttnNet(c=192, n_conv=8, n_attn=2, heads=6, ffn=384, pol_d=64, val_fc_d=192, **kw)
    if arch == "hybrid_6c2a_224":
        return HybridConvAttnNet(c=224, n_conv=6, n_attn=2, heads=7, ffn=448, pol_d=64, val_fc_d=224, **kw)
    if arch == "hybrid_6c3a_224":
        return HybridConvAttnNet(c=224, n_conv=6, n_attn=3, heads=7, ffn=448, pol_d=64, val_fc_d=224, **kw)
    if arch == "hybrid_6c2a_256":
        return HybridConvAttnNet(c=256, n_conv=6, n_attn=2, heads=8, ffn=512, pol_d=64, val_fc_d=256, **kw)
    if arch == "hybrid_6c2a_128_smol":
        return HybridConvAttnNet(c=128, n_conv=6, n_attn=2, heads=4, ffn=256, pol_d=48, smol_r=4, **kw)
    if arch == "hybrid_8c2a_128":
        return HybridConvAttnNet(c=128, n_conv=8, n_attn=2, heads=4, ffn=256, pol_d=48, **kw)
    if arch == "hybrid_8c2a_144":
        return HybridConvAttnNet(in_c=in_c, c=144, n_conv=8, n_attn=2, heads=4, ffn=288, pol_d=48, val_fc_d=160)
    if arch == "hybrid_6c3a_128_smol":
        return HybridConvAttnNet(in_c=in_c, c=128, n_conv=6, n_attn=3, heads=4, ffn=256, pol_d=64, smol_r=8, val_fc_d=192)
    if arch == "hybrid_8c3a_128_smol":
        return HybridConvAttnNet(in_c=in_c, c=128, n_conv=8, n_attn=3, heads=4, ffn=256, pol_d=64, smol_r=8, val_fc_d=192)
    if arch == "hybrid_6c3a_160_smol":
        return HybridConvAttnNet(in_c=in_c, c=160, n_conv=6, n_attn=3, heads=5, ffn=320, pol_d=64, smol_r=8, val_fc_d=192)
    if arch == "hybrid_8c3a_160_smol":
        return HybridConvAttnNet(in_c=in_c, c=160, n_conv=8, n_attn=3, heads=5, ffn=320, pol_d=64, smol_r=8, val_fc_d=192)
    if arch == "hybrid_6c2a_160":
        return HybridConvAttnNet(c=160, n_conv=6, n_attn=2, heads=5, ffn=320, pol_d=64, val_fc_d=192, **kw)
    if arch == "hybrid_6c2a_160_bh":
        return HybridConvAttnNet(c=160, n_conv=6, n_attn=2, heads=5, ffn=320, pol_d=64, val_proj_d=48, val_fc_d=256, **kw)
    if arch == "hybrid_bn_8b2a_256":
        return HybridConvAttnNet(c=256, n_conv=8, n_attn=2, heads=8, ffn=512, pol_d=64, val_fc_d=256, block_type="bn", c_mid=128, **kw)
    if arch == "hybrid_bn_6b2a_224":
        return HybridConvAttnNet(c=224, n_conv=6, n_attn=2, heads=7, ffn=448, pol_d=64, val_fc_d=224, block_type="bn", c_mid=112, **kw)
    if arch == "hybrid_nbt_6b2a_224":
        return HybridConvAttnNet(c=224, n_conv=6, n_attn=2, heads=7, ffn=448, pol_d=64, val_fc_d=224, block_type="nbt", c_mid=112, **kw)
    if arch == "hybrid_nbt_6b2a_256":
        return HybridConvAttnNet(c=256, n_conv=6, n_attn=2, heads=8, ffn=512, pol_d=64, val_fc_d=256, block_type="nbt", c_mid=128, **kw)
    if arch == "hybrid_cnxt_8b2a_224":
        return HybridConvAttnNet(c=224, n_conv=8, n_attn=2, heads=7, ffn=448, pol_d=64, val_fc_d=224, block_type="cnxt", **kw)
    if arch == "hybrid_cnxt_6b2a_256":
        return HybridConvAttnNet(c=256, n_conv=6, n_attn=2, heads=8, ffn=512, pol_d=64, val_fc_d=256, block_type="cnxt", **kw)
    if arch == "cf_6l_192":
        return FastChessformerNet(in_c=in_c, d=192, layers=6, heads=6, ffn=256, pol_d=48)
    if arch == "cf_8l_192":
        return FastChessformerNet(in_c=in_c, d=192, layers=8, heads=6, ffn=256, pol_d=48)
    if arch == "cf_6l_256":
        return FastChessformerNet(in_c=in_c, d=256, layers=6, heads=8, ffn=384, pol_d=64)
    raise ValueError(f"Unknown arch: {arch}")


# ---- Lc0 Format-7 ONNX Exporter (exact 112-plane -> 34-plane slice + WDL softmax + MLH*100) ----
class Lc0ExportWrapper(nn.Module):
    def __init__(self, core: nn.Module):
        super().__init__()
        self.core = core

    def forward(self, planes_112: torch.Tensor):
        # Extract exact Lc0 planes 0..25 (T=0, T=1) and 104..111 (aux)
        # Scale plane 109 (rule50 in [0..99]) by 0.01 to match training unpacker!
        p_hist = planes_112[:, :26]
        p_cast = planes_112[:, 104:109]
        p_r50  = planes_112[:, 109:110] * 0.01
        p_tail = planes_112[:, 110:112]
        x34 = torch.cat([p_hist, p_cast, p_r50, p_tail], dim=1)
        pol, wdl_logits, mlh = self.core.forward_infer(x34)
        wdl_probs = F.softmax(wdl_logits.float(), dim=-1).to(pol.dtype)
        mlh_plies = F.relu(mlh) * 100.0
        return pol, wdl_probs, mlh_plies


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


def export_to_lc0_pbgz(core_model: nn.Module, out_path: str | Path, fp16: bool = True) -> None:
    """Export trained model (stripping aux heads) to a valid Lc0 Format-7 ONNX .pb.gz file."""
    import copy
    # Deepcopy on CPU/GPU cleanly to avoid mutating live training model
    m_copy = copy.deepcopy(core_model).eval()
    dtype = torch.float16 if fp16 else torch.float32
    wrapper = Lc0ExportWrapper(m_copy).cuda().to(dtype=dtype).eval()
    dummy = torch.zeros((2, 112, 8, 8), dtype=dtype, device="cuda")

    buf = io.BytesIO()
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (dummy,),
            buf,
            opset_version=18,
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
        _fbytes(1, buf.getvalue())
        + _fvar(2, 10 if fp16 else 1)
        + _fbytes(3, b"/input/planes")
        + _fbytes(5, b"/output/wdl")
        + _fbytes(6, b"/output/policy")
        + _fbytes(7, b"/output/mlh")
    )
    net = _ffix32(1, 0x1C0) + _fbytes(3, min_ver) + _fbytes(4, fmt) + _fbytes(11, onnx_m)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_path, "wb", compresslevel=1) as f:
        f.write(net)

"""Blackwell/Ampere/Ada W8A8 INT8 encoder inference using fused Triton INT8->BF16 GEMM.

Replaces attention-block `nn.Linear` projections (`qkv`, `o_proj`, `w12`, and optionally `w3`)
with per-token dynamic INT8 activations x per-channel static INT8 weights (INT32 TensorCore
accumulation -> BF16 output, zero INT32 VRAM traffic).

Designed for `torch.compile(..., mode="default")` + CUDA Graphs:
  - PyTorch Inductor automatically fuses RMSNorm->INT8, SwiGLU->INT8, transpose->INT8,
    residual adds, conv stem, SE-ResBlock, QK-Norm, and policy/value heads around the
    Triton W8A8 GEMM kernel.
  - All INT8 weight and scale buffers are updated in-place via `sync_weights_int8`, so
    captured self-play and UCI CUDA Graphs never recompile or recapture.
  - Conv stem, SE-ResBlocks, QK-Norm, SDPA, and all output heads stay in BF16/FP32.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _w8a8_gemm_bf16_kernel(
    A_ptr, B_ptr, C_ptr, SA_ptr, SB_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = A_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = B_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    acc = tl.zeros((BM, BN), dtype=tl.int32)
    for k in range(0, K, BK):
        k_rem = K - k
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < k_rem), other=0)
        b = tl.load(b_ptrs, mask=(offs_k[:, None] < k_rem) & (offs_n[None, :] < N), other=0)
        acc += tl.dot(a, b, out_dtype=tl.int32)
        a_ptrs += BK * stride_ak
        b_ptrs += BK * stride_bk

    sa = tl.load(SA_ptr + offs_m, mask=offs_m < M, other=1.0)[:, None]
    sb = tl.load(SB_ptr + offs_n, mask=offs_n < N, other=1.0)[None, :]
    out = (acc.to(tl.float32) * (sa * sb)).to(tl.bfloat16)
    tl.store(
        C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn,
        out,
        mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
    )


def triton_w8a8_mm(a_i8: torch.Tensor, b_i8: torch.Tensor, sa: torch.Tensor, sb: torch.Tensor) -> torch.Tensor:
    M, K = a_i8.shape
    _, N = b_i8.shape
    c = torch.empty((M, N), device=a_i8.device, dtype=torch.bfloat16)
    BM = 128
    BK = 64
    if (M >= 16384 or K >= 384) and (N % 128 == 0):
        BN = 128
        num_stages = 4
    else:
        BN = 64
        num_stages = 3
    grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
    _w8a8_gemm_bf16_kernel[grid](
        a_i8, b_i8, c, sa, sb,
        M, N, K,
        a_i8.stride(0), a_i8.stride(1),
        b_i8.stride(0), b_i8.stride(1),
        c.stride(0), c.stride(1),
        BM=BM, BN=BN, BK=BK, GROUP_M=8,
        num_warps=4, num_stages=num_stages,
    )
    return c


class W8A8Int8Linear(nn.Module):
    """CUDA-Graph-safe per-token dynamic INT8 x per-channel static INT8 Linear -> BF16."""

    def __init__(self, lin: nn.Linear):
        super().__init__()
        self.in_features = lin.in_features
        self.out_features = lin.out_features
        dev = lin.weight.device
        self.register_buffer("w_q", torch.empty((lin.in_features, lin.out_features), dtype=torch.int8, device=dev))
        self.register_buffer("w_s", torch.empty((lin.out_features,), dtype=torch.float32, device=dev))
        if lin.bias is not None:
            self.register_buffer("bias_buf", torch.empty((lin.out_features,), dtype=torch.bfloat16, device=dev))
        else:
            self.bias_buf = None
        self.update_from(lin)

    @torch.no_grad()
    def update_from(self, lin: nn.Linear) -> None:
        w = lin.weight.detach().float()
        ws = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-6) * (1.0 / 127.0)
        q = (w / ws).round().clamp(-127.0, 127.0).to(torch.int8).t().contiguous()
        self.w_q.copy_(q)
        self.w_s.copy_(ws.squeeze(1))
        if self.bias_buf is not None and lin.bias is not None:
            self.bias_buf.copy_(lin.bias.detach().to(torch.bfloat16))

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        orig_sh = inp.shape
        x2 = inp.reshape(-1, orig_sh[-1])
        xs = (x2.abs().amax(dim=1).float().clamp_min(1e-6) * (1.0 / 127.0)).contiguous()
        x_q = (x2.float() / xs[:, None]).round().clamp(-127.0, 127.0).to(torch.int8).contiguous()
        y = triton_w8a8_mm(x_q, self.w_q, xs, self.w_s)
        if self.bias_buf is not None:
            y = y + self.bias_buf
        return y.reshape(*orig_sh[:-1], self.out_features)


def convert_to_int8_infer(mod: nn.Module, quantize_w3: bool = True) -> int:
    """In-place replace eligible attention-block nn.Linear layers with W8A8Int8Linear. Returns count."""
    if not hasattr(mod, "attns"):
        return 0
    attrs = ("qkv", "o_proj", "w12", "w3") if quantize_w3 else ("qkv", "o_proj", "w12")
    count = 0
    for ab in mod.attns:
        for attr in attrs:
            lin = getattr(ab, attr, None)
            if (
                isinstance(lin, nn.Linear)
                and lin.in_features >= 128
                and lin.out_features >= 128
                and lin.in_features % 16 == 0
                and lin.out_features % 16 == 0
            ):
                setattr(ab, attr, W8A8Int8Linear(lin))
                count += 1
    return count


@torch.no_grad()
def sync_weights_int8(dst: nn.Module, src: nn.Module) -> None:
    """In-place sync weights from BF16/FP32 training model into an INT8-converted infer model (CUDA-Graph safe)."""
    if isinstance(dst, W8A8Int8Linear) and isinstance(src, nn.Linear):
        dst.update_from(src)
        return
    for (_, pd), (_, ps) in zip(dst.named_parameters(recurse=False), src.named_parameters(recurse=False)):
        pd.data.copy_(ps.data)
    for (_, bd), (_, bs) in zip(dst.named_buffers(recurse=False), src.named_buffers(recurse=False)):
        bd.data.copy_(bs.data)
    dst_children = dict(dst.named_children())
    src_children = dict(src.named_children())
    for k, m_dst in dst_children.items():
        if k in src_children:
            sync_weights_int8(m_dst, src_children[k])

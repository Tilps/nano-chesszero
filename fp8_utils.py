"""Blackwell (sm_120) FP8 inference utilities using torch._scaled_mm.
Designed to be 100% CUDA-Graph safe: all weight/scale buffers are updated in-place
during sync_weights so captured torch.compile(mode='reduce-overhead') graphs never recompile.
Output heads (policy, wdl, mlh, err) stay in BF16/FP32 for near-zero quantization loss.
"""
from __future__ import annotations

import torch
import torch.nn as nn


SKIP_FP8_NAMES = ("wdl_head", "mlh_head", "err_head", "q_aux_head", "policy_head", "val_proj", "val_fc", "se1", "se2")


class FP8Linear(nn.Module):
    def __init__(self, lin: nn.Linear, out_dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.in_features = lin.in_features
        self.out_features = lin.out_features
        self.out_dtype = out_dtype
        dev = lin.weight.device
        self.register_buffer("w_fp8", torch.empty((lin.out_features, lin.in_features), dtype=torch.float8_e4m3fn, device=dev))
        self.register_buffer("w_scale", torch.ones((1,), dtype=torch.float32, device=dev))
        if lin.bias is not None:
            self.register_buffer("bias_buf", torch.empty((lin.out_features,), dtype=out_dtype, device=dev))
        else:
            self.bias_buf = None
        self.update_from(lin)

    @torch.no_grad()
    def update_from(self, lin: nn.Linear) -> None:
        w = lin.weight.detach().float()
        s = (w.abs().amax().clamp_min(1e-6) / 448.0).view(1)
        self.w_scale.copy_(s)
        self.w_fp8.copy_((w / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn))
        if self.bias_buf is not None and lin.bias is not None:
            self.bias_buf.copy_(lin.bias.detach().to(self.out_dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x2 = x.reshape(-1, self.in_features)
        x_scale = (x2.abs().amax().float().clamp_min(1e-6) / 448.0).view(1)
        x_fp8 = (x2 / x_scale.to(x2.dtype)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        y = torch._scaled_mm(x_fp8, self.w_fp8.t(), scale_a=x_scale, scale_b=self.w_scale, out_dtype=self.out_dtype)
        if self.bias_buf is not None:
            y = y + self.bias_buf
        return y.reshape(*orig_shape, self.out_features)


def convert_to_fp8_infer(mod: nn.Module, prefix: str = "", out_dtype: torch.dtype = torch.bfloat16) -> int:
    """In-place replace eligible trunk nn.Linear layers with CUDA-Graph-safe FP8Linear. Returns count."""
    count = 0
    for name, ch in list(mod.named_children()):
        full = f"{prefix}.{name}" if prefix else name
        if any(sk in full for sk in SKIP_FP8_NAMES):
            continue
        if (
            isinstance(ch, nn.Linear)
            and ch.in_features % 16 == 0
            and ch.out_features % 16 == 0
            and ch.in_features >= 128
            and ch.out_features >= 128
        ):
            setattr(mod, name, FP8Linear(ch, out_dtype=out_dtype))
            count += 1
        else:
            count += convert_to_fp8_infer(ch, full, out_dtype=out_dtype)
    return count


@torch.no_grad()
def sync_weights_fp8(dst: nn.Module, src: nn.Module) -> None:
    """Sync weights from full-precision/BF16 training model into an FP8-converted infer_model in-place."""
    if isinstance(dst, FP8Linear) and isinstance(src, nn.Linear):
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
            sync_weights_fp8(m_dst, src_children[k])

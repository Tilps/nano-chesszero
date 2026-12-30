"""Ultra-fast Shape-Grouped Batched Muon + Fused AdamW hybrid optimizer.
Groups identical-shape 2D/4D trunk weight matrices into batched [K, M, N] bmm Newton-Schulz
with ZERO CPU-GPU synchronizations (~15x faster than per-parameter serial Muon!).
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, List, Tuple
import torch


_PE5_RAW = (
    (8.287212, -23.595887, 17.300387),
    (4.107059, -2.947850, 0.544843),
    (3.948691, -2.908902, 0.551819),
    (3.318420, -2.488488, 0.510049),
    (2.300652, -1.668904, 0.418807),
)
_PE5_SAFETY = 1.01
_POLAR_EXPRESS5_COEFFS = tuple(
    (a / _PE5_SAFETY, b / (_PE5_SAFETY ** 3), c / (_PE5_SAFETY ** 5))
    for a, b, c in _PE5_RAW
)


@torch.compile
def _ns5_batched(X: torch.Tensor) -> torch.Tensor:
    """Batched 5-step quintic Newton-Schulz on [K, M, N] (M <= N) in BF16."""
    a, b, c = (3.4445, -4.7750, 2.0315)
    for _ in range(5):
        A = torch.bmm(X, X.transpose(1, 2))
        B = b * A + c * torch.bmm(A, A)
        X = a * X + torch.bmm(B, X)
    return X


@torch.compile
def _polar_express5_batched(X: torch.Tensor) -> torch.Tensor:
    """Batched 5-step Polar Express (arXiv:2505.16932) safety-scaled BF16 minimax orthogonalization."""
    for a, b, c in _POLAR_EXPRESS5_COEFFS:
        A = torch.bmm(X, X.transpose(1, 2))
        B = b * A + c * torch.bmm(A, A)
        X = a * X + torch.bmm(B, X)
    return X


class MuonAdamW:
    """Applies shape-grouped batched Muon to 2D/4D hidden trunk matrices and fused AdamW to everything else."""
    def __init__(
        self,
        model: torch.nn.Module,
        lr_muon: float = 0.015,
        lr_adam: float = 1.5e-3,
        lr_val: float = 0.0,
        momentum: float = 0.95,
        weight_decay: float = 1e-4,
        weight_decay_muon: float | None = None,
        weight_decay_val: float = 0.0,
        weight_decay_rel_bias: float = 0.0,
        ns_steps: int = 5,
        cautious_wd: bool = False,
        val_fc_muon: bool = False,
        polar_express: bool = False,
        normuon: bool = False,
        normuon_beta2: float = 0.95,
        moonlight_scale: bool = False,
    ):
        muon_params: List[torch.nn.Parameter] = []
        adam_decay: List[torch.nn.Parameter] = []
        adam_val_decay: List[torch.nn.Parameter] = []
        adam_val_nodecay: List[torch.nn.Parameter] = []
        adam_rel_bias_decay: List[torch.nn.Parameter] = []
        adam_nodecay: List[torch.nn.Parameter] = []

        head_keys = ("stem", "embed", "pos_emb", "rel_bias", "smol_", "se1", "se2", "head", "wdl", "mlh", "fut", "cq_", "opp_", "opt_pol_", "pv2_", "opp3_", "val_proj", "val_glob", "policy_head", "tac_head")
        if not val_fc_muon:
            head_keys = head_keys + ("val_fc",)

        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            is_head_or_embed = any(k in name for k in head_keys)
            is_val_mod = ("val_proj" in name or "val_fc" in name or "val_glob" in name or "wdl_head" in name)
            if (p.ndim == 2 or p.ndim == 4) and not is_head_or_embed and min(p.shape[0], p.numel() // p.shape[0]) >= 16:
                muon_params.append(p)
            elif weight_decay_rel_bias > 0.0 and "rel_bias" in name:
                adam_rel_bias_decay.append(p)
            elif p.ndim >= 2 and "norm" not in name and "bias" not in name:
                if (weight_decay_val > 0.0 or lr_val > 0.0) and is_val_mod:
                    adam_val_decay.append(p)
                else:
                    adam_decay.append(p)
            else:
                if lr_val > 0.0 and is_val_mod:
                    adam_val_nodecay.append(p)
                else:
                    adam_nodecay.append(p)

        self.muon_params = muon_params
        self.lr_muon_base = lr_muon
        self.lr_adam_base = lr_adam
        self.lr_val_base = lr_val if lr_val > 0.0 else lr_adam
        self.lr_scale = 1.0
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.weight_decay_muon = weight_decay if weight_decay_muon is None else weight_decay_muon
        self.weight_decay_val = weight_decay_val
        self.weight_decay_rel_bias = weight_decay_rel_bias
        self.ns_steps = ns_steps
        self.cautious_wd = cautious_wd
        self.polar_express = polar_express
        self.normuon = normuon
        self.normuon_beta2 = float(normuon_beta2)
        self.bufs = [torch.zeros_like(p) for p in muon_params]

        # Group Muon parameters by their flattened 2D shape (rows, cols) for single-launch batched bmm!
        groups: Dict[Tuple[int, int], List[int]] = defaultdict(list)
        for idx, p in enumerate(muon_params):
            r = p.shape[0]
            c = p.numel() // r
            groups[(r, c)].append(idx)

        self.shape_groups = []
        for (r, c), idxs in groups.items():
            if moonlight_scale:
                aspect = math.sqrt(max(r, c) / 160.0)
            else:
                aspect = math.sqrt(max(1.0, r / c))
            self.shape_groups.append((r, c, r > c, aspect, idxs))

        self.normuon_v_rows = (
            [
                torch.ones((len(idxs), r, 1), dtype=torch.float32, device=muon_params[idxs[0]].device)
                for r, c, _, _, idxs in self.shape_groups
            ]
            if normuon
            else None
        )

        adam_groups = [
            {"params": adam_decay, "weight_decay": weight_decay, "lr": lr_adam, "base_lr": lr_adam},
            {"params": adam_nodecay, "weight_decay": 0.0, "lr": lr_adam, "base_lr": lr_adam},
        ]
        if adam_val_decay:
            v_wd = weight_decay_val if weight_decay_val > 0.0 else weight_decay
            adam_groups.append({"params": adam_val_decay, "weight_decay": v_wd, "lr": self.lr_val_base, "base_lr": self.lr_val_base})
        if adam_val_nodecay:
            adam_groups.append({"params": adam_val_nodecay, "weight_decay": 0.0, "lr": self.lr_val_base, "base_lr": self.lr_val_base})
        if adam_rel_bias_decay:
            adam_groups.append({"params": adam_rel_bias_decay, "weight_decay": weight_decay_rel_bias, "lr": lr_adam, "base_lr": lr_adam})

        self.adam = torch.optim.AdamW(
            adam_groups,
            lr=lr_adam,
            betas=(0.9, 0.98),
            eps=1e-8,
            fused=True,
        )

    def set_lr_scale(self, scale: float) -> None:
        self.lr_scale = scale
        for pg in self.adam.param_groups:
            pg["lr"] = pg.get("base_lr", self.lr_adam_base) * scale

    def set_momentum(self, mom: float) -> None:
        self.momentum = float(mom)

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.adam.zero_grad(set_to_none=set_to_none)
        for p in self.muon_params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    @torch.no_grad()
    def step(self) -> None:
        self.adam.step()
        lr = self.lr_muon_base * self.lr_scale
        wd = self.weight_decay_muon
        mom = self.momentum

        for g_idx, (r, c, transposed, aspect, idxs) in enumerate(self.shape_groups):
            ps = [self.muon_params[i] for i in idxs]
            gs = [p.grad for p in ps]
            if gs[0] is None:
                continue
            bs = [self.bufs[i] for i in idxs]

            # Fused Nesterov momentum update on group
            torch._foreach_mul_(bs, mom)
            torch._foreach_add_(bs, gs)
            us = torch._foreach_add(gs, bs, alpha=mom)

            # Stack to [K, r, c], normalize per-matrix (ZERO CPU sync!), run batched NS5 or Polar Express
            U = torch.stack([u.reshape(r, c) for u in us], dim=0).float()
            norms = U.flatten(1).norm(dim=1).view(-1, 1, 1)
            if self.polar_express:
                X = (U / (norms * _PE5_SAFETY + 1e-7)).bfloat16()
            else:
                X = (U / (norms + 1e-7)).bfloat16()
            if transposed:
                X = X.transpose(1, 2).contiguous()
            X = _polar_express5_batched(X) if self.polar_express else _ns5_batched(X)
            if transposed:
                X = X.transpose(1, 2)
            if self.normuon:
                v_row = self.normuon_v_rows[g_idx]
                o_f = X.float()
                orig_norm = o_f.flatten(1).norm(dim=1, keepdim=True).unsqueeze(-1).clamp_min(1e-8)
                v_row.mul_(self.normuon_beta2).add_(
                    o_f.pow(2).mean(dim=-1, keepdim=True), alpha=1.0 - self.normuon_beta2
                )
                o_norm = o_f * torch.rsqrt(v_row + 1e-10)
                new_norm = o_norm.flatten(1).norm(dim=1, keepdim=True).unsqueeze(-1).clamp_min(1e-8)
                X = (o_norm * (orig_norm / new_norm)).to(ps[0].dtype)
            else:
                X = X.to(ps[0].dtype)

            # Apply decoupled weight decay (or Cautious WD where update & WD agree) + orthogonalized update
            updates = [X[k].reshape_as(ps[k]) for k in range(len(ps))]
            if wd > 0.0:
                if self.cautious_wd:
                    # step_lr = -lr*aspect, so X is subtracted; (upd * p) >= 0 means update & WD both shrink p toward 0
                    for p, upd in zip(ps, updates):
                        p.addcmul_(p, ((upd * p) >= 0).to(p.dtype), value=-lr * wd)
                else:
                    torch._foreach_mul_(ps, 1.0 - lr * wd)
            step_lr = -lr * aspect
            torch._foreach_add_(ps, updates, alpha=step_lr)

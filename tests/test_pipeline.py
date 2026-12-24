"""Self-contained unit tests for nano-chesszero (C++ ABI, model, Conv-BN fusion, Net2WiderNet)."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from model import BitboardUnpacker, build_model
from muon import MuonAdamW
from net2wider import widen_hybrid_model
from train import FusedInferSyncer, MAX_LEGAL, PACKED_BYTES, compute_loss, compute_st_val_weight, load_lib
from uci_engine import fuse_conv_bn_inplace, load_uci_lib


def test_cpp_libraries():
    sp = load_lib()
    assert sp.sp_sizeof_packed_board() == PACKED_BYTES
    assert sp.sp_max_legal() == MAX_LEGAL
    uci = load_uci_lib()
    assert hasattr(uci, "uci_create") and hasattr(uci, "uci_gather_batch")
    print("[PASS] C++ libselfplay.so and libucimcts.so ABI verified.")


def test_model_and_fused_syncer():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)
    m = build_model("hybrid_6c2a_128", in_c=34, use_tac_aux=True, use_opp_aux=True).to(device)
    if device == "cuda":
        m = m.to(memory_format=torch.channels_last)
    m.eval()

    # Initialize non-trivial BN stats & head weights
    for mod in m.modules():
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.running_mean.normal_(0.0, 0.2)
            mod.running_var.uniform_(0.5, 2.0)
            mod.weight.data.uniform_(0.5, 1.5)
            mod.bias.data.normal_(0.0, 0.2)

    infer = copy.deepcopy(m).eval()
    syncer = FusedInferSyncer(infer, m, is_nhwc=(device == "cuda"))
    assert len(syncer.fused_pairs) == 13

    x = torch.randn(4, 34, 8, 8, device=device)
    if device == "cuda":
        x = x.to(memory_format=torch.channels_last)
    with torch.no_grad():
        p1, w1, mlh1 = m.forward_infer(x)
        p2, w2, mlh2 = infer.forward_infer(x)
    dp = (p1 - p2).abs().max().item()
    dw = (w1 - w2).abs().max().item()
    dm = (mlh1 - mlh2).abs().max().item()
    assert dp < 2e-3, f"Fused pol diff too large: {dp}"
    assert dw < 2e-3, f"Fused wdl diff too large: {dw}"
    assert dm < 2e-3, f"Fused mlh diff too large: {dm}"
    print(f"[PASS] FusedInferSyncer Conv+BN fusion verified on {device} (dp={dp:.2e}, dw={dw:.2e}, dm={dm:.2e}).")


def test_net2wider_exactness_and_grads():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(7)
    src = build_model("hybrid_6c2a_128", in_c=34, use_tac_aux=True, use_opp_aux=True).to(device).eval()
    dst = build_model("hybrid_6c2a_160", in_c=34, use_tac_aux=True, use_opp_aux=True).to(device).eval()
    for p in src.parameters():
        if p.ndim >= 2:
            torch.nn.init.normal_(p, 0.0, 0.05)

    widen_hybrid_model(src, dst, init_std=0.02)
    x = torch.randn(4, 34, 8, 8, device=device)
    with torch.no_grad():
        p1, w1, _ = src.forward_infer(x)
        p2, w2, _ = dst.forward_infer(x)
    pol_diff = (p1 - p2).abs().max().item()
    wdl_diff = (w1 - w2).abs().max().item()
    assert pol_diff < 5e-3, f"Net2WiderNet pol_diff too large: {pol_diff}"
    assert wdl_diff < 5e-3, f"Net2WiderNet wdl_diff too large: {wdl_diff}"

    # Verify non-zero step-1 gradients on newly added channels
    dst.train()
    out = dst.forward_train(x)
    loss = out["pol"].pow(2).mean() + out["wdl"].pow(2).mean()
    loss.backward()
    assert dst.stem[0].weight.grad[128:].abs().sum().item() > 0.0
    assert dst.attns[0].qkv.weight.grad.abs().sum().item() > 0.0
    print(f"[PASS] Net2WiderNet (128->160) verified: pol_diff={pol_diff:.2e}, wdl_diff={wdl_diff:.2e}, non-zero new-channel grads.")


def test_phase_i0b_features():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # 1. st_val cooldown schedule
    assert compute_st_val_weight(0.50, 0.78, 0.50, -1.0) == 0.50
    assert compute_st_val_weight(0.95, 0.78, 0.50, -1.0) == 0.50
    assert abs(compute_st_val_weight(0.89, 0.78, 0.50, 0.0) - 0.25) < 1e-6
    assert abs(compute_st_val_weight(1.00, 0.78, 0.50, 0.0) - 0.00) < 1e-6

    # 2. pv2-aux + new micro-arches (Conv-BN fusion + AdamW routing + finite grads)
    for arch in ("hybrid_1c128_4a160_v256", "hybrid_1cnxt128_4a160"):
        torch.manual_seed(17)
        m = build_model(arch, in_c=34, use_st_val=True, use_pv2_aux=True).to(device)
        if device == "cuda":
            m = m.to(memory_format=torch.channels_last)
        for mod in m.modules():
            if isinstance(mod, torch.nn.BatchNorm2d):
                mod.running_mean.normal_(0.0, 0.2)
                mod.running_var.uniform_(0.5, 2.0)
                mod.weight.data.uniform_(0.5, 1.5)
                mod.bias.data.normal_(0.0, 0.2)
        m.eval()
        inf1 = copy.deepcopy(m).eval()
        syncer = FusedInferSyncer(inf1, m, is_nhwc=(device == "cuda"))
        assert len(syncer.fused_pairs) == 3, f"{arch}: expected 3 fused Conv+BN pairs"
        inf2 = copy.deepcopy(m).eval()
        fuse_conv_bn_inplace(inf2)

        x = torch.randn(4, 34, 8, 8, device=device)
        if device == "cuda":
            x = x.to(memory_format=torch.channels_last)
        with torch.no_grad():
            p0, w0, _ = m.forward_infer(x)
            p1, w1, _ = inf1.forward_infer(x)
            p2, w2, _ = inf2.forward_infer(x)
        assert (p0 - p1).abs().max().item() < 2e-3 and (w0 - w1).abs().max().item() < 2e-3
        assert (p0 - p2).abs().max().item() < 2e-3 and (w0 - w2).abs().max().item() < 2e-3

        m.train()
        opt = MuonAdamW(m, lr_muon=0.02, lr_adam=2e-3)
        muon_ids = {id(p) for p in opt.muon_params}
        assert id(m.pv2_q.weight) not in muon_ids and id(m.pv2_k.weight) not in muon_ids
        out = m.forward_train(x)
        assert "pv2_pol" in out and out["pv2_pol"].shape == (4, 4096)
        loss, _ = compute_loss(
            out,
            pol_idx=torch.zeros((4, 64), dtype=torch.int64, device=device),
            pol_prob=torch.full((4, 64), 1.0 / 64.0, device=device),
            has_policy=torch.ones(4, device=device),
            wdl_target=torch.full((4, 3), 1.0 / 3.0, device=device),
            soft_wdl=torch.full((4, 3), 1.0 / 3.0, device=device),
            st_wdl=torch.full((4, 3), 1.0 / 3.0, device=device),
            mlh_target=torch.full((4,), 0.5, device=device),
            fut_target=torch.zeros((4, 64), dtype=torch.int64, device=device),
            cq_idx=torch.zeros((4, 16), dtype=torch.int64, device=device),
            cq_val=torch.zeros((4, 16), device=device),
            cq_wt=torch.ones((4, 16), device=device),
            has_pv2=torch.ones(4, device=device),
            pv2_target=torch.randint(0, 4096, (4,), device=device),
        )
        loss.backward()
        assert torch.isfinite(m.pv2_q.weight.grad).all() and m.pv2_q.weight.grad.abs().sum().item() > 0
        assert torch.isfinite(m.pv2_k.weight.grad).all() and m.pv2_k.weight.grad.abs().sum().item() > 0
    print("[PASS] Phase I0b features (st_val_cd_min, pv2-aux, v256, 1cnxt128_4a160) verified.")


if __name__ == "__main__":
    test_cpp_libraries()
    test_model_and_fused_syncer()
    test_net2wider_exactness_and_grads()
    test_phase_i0b_features()
    print("\nALL NANO-CHESSZERO TESTS PASSED!")

"""Self-contained unit tests for nano-chesszero (C++ ABI, model, Conv-BN fusion, Net2WiderNet)."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from model import BitboardUnpacker, build_model
from net2wider import widen_hybrid_model
from train import FusedInferSyncer, MAX_LEGAL, PACKED_BYTES, load_lib
from uci_engine import load_uci_lib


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


if __name__ == "__main__":
    test_cpp_libraries()
    test_model_and_fused_syncer()
    test_net2wider_exactness_and_grads()
    print("\nALL NANO-CHESSZERO TESTS PASSED!")

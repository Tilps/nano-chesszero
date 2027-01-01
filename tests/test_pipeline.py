"""Self-contained unit tests for nano-chesszero (C++ ABI, model, Conv-BN fusion, Net2WiderNet)."""
from __future__ import annotations

import copy
import sys
import tempfile
from types import SimpleNamespace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from model import BitboardUnpacker, build_model, export_to_lc0_pbgz
from muon import MuonAdamW
from net2wider import widen_hybrid_model
from train import (
    FusedInferSyncer,
    GpuReplayBuffer,
    MAX_LEGAL,
    PACKED_BYTES,
    SAMPLE_BYTES,
    SAMPLE_DTYPE,
    compute_loss,
    compute_st_val_weight,
    get_curriculum_stage,
    load_lib,
)
from uci_engine import fuse_conv_bn_inplace, load_uci_lib


def test_cpp_libraries():
    sp = load_lib()
    assert sp.sp_sizeof_packed_board() == PACKED_BYTES
    assert sp.sp_max_legal() == MAX_LEGAL
    assert sp.sp_sizeof_train_sample() == 1120 == SAMPLE_BYTES == SAMPLE_DTYPE.itemsize
    uci = load_uci_lib()
    assert hasattr(uci, "uci_create") and hasattr(uci, "uci_gather_batch")
    print(f"[PASS] C++ libselfplay.so (TrainSample={SAMPLE_BYTES}B) and libucimcts.so ABI verified.")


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


def test_phase_j0_features():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. Verify add_pinned() is bit-exact with add() across all TrainSample fields (incl. opp3, st4, st20)
    if device == "cuda":
        rng = np.random.default_rng(123)
        n = 64
        arr = np.zeros(n, dtype=SAMPLE_DTYPE)
        arr["board"] = rng.integers(0, 256, size=(n, PACKED_BYTES), dtype=np.uint8)
        arr["pol_idx"] = rng.integers(0, 1858, size=(n, 64), dtype=np.uint16)
        arr["pol_prob"] = rng.random((n, 64), dtype=np.float32)
        arr["has_policy"] = rng.integers(0, 2, size=n, dtype=np.uint8)
        arr["wdl_target"] = rng.random((n, 3), dtype=np.float32)
        arr["soft_wdl"] = rng.random((n, 3), dtype=np.float32)
        arr["z_wdl"] = rng.random((n, 3), dtype=np.float32)
        arr["mlh"] = rng.random(n, dtype=np.float32)
        arr["future_board"] = rng.integers(0, 13, size=(n, 64), dtype=np.uint8)
        arr["child_q_idx"] = rng.integers(0, 1858, size=(n, 16), dtype=np.uint16)
        arr["child_q_val"] = rng.uniform(-1.0, 1.0, size=(n, 16)).astype(np.float32)
        arr["child_q_wt"] = rng.uniform(0.0, 5.0, size=(n, 16)).astype(np.float32)
        arr["has_opp_move"] = rng.integers(0, 2, size=n, dtype=np.uint8)
        arr["opp_move_flat"] = rng.integers(0, 4096, size=n, dtype=np.uint16)
        arr["tac2"] = rng.integers(0, 2**63, size=(n, 6), dtype=np.uint64)
        arr["future_board_2"] = rng.integers(0, 13, size=(n, 64), dtype=np.uint8)
        arr["has_fut2"] = rng.integers(0, 2, size=n, dtype=np.uint8)
        arr["has_pv2_move"] = rng.integers(0, 2, size=n, dtype=np.uint8)
        arr["pv2_move_flat"] = rng.integers(0, 4096, size=n, dtype=np.uint16)
        arr["has_opp3_move"] = rng.integers(0, 2, size=n, dtype=np.uint8)
        arr["opp3_move_flat"] = rng.integers(0, 4096, size=n, dtype=np.uint16)
        arr["st4_wdl_q"] = rng.integers(0, 256, size=(n, 3), dtype=np.uint8)
        arr["st20_wdl_q"] = rng.integers(0, 256, size=(n, 3), dtype=np.uint8)

        rb_a = GpuReplayBuffer(
            capacity=128, min_window=64,
            use_st_val=True, use_fut2_aux=True, use_tac2_aux=True,
            use_pv2_aux=True, use_opp3_aux=True, use_st4_val=True, use_st20_val=True,
        )
        rb_b = GpuReplayBuffer(
            capacity=128, min_window=64,
            use_st_val=True, use_fut2_aux=True, use_tac2_aux=True,
            use_pv2_aux=True, use_opp3_aux=True, use_st4_val=True, use_st20_val=True,
        )
        rb_a.add(arr)
        raw_pinned = torch.from_numpy(arr.view(np.uint8).reshape(n, SAMPLE_BYTES).copy()).pin_memory()
        rb_b.add_pinned(raw_pinned, n)
        rb_b.wait_stage()
        torch.cuda.synchronize()
        for field in (
            "board", "pol_idx", "pol_prob", "has_policy", "wdl_target", "soft_wdl", "st_wdl",
            "mlh", "future_board", "future_board_2", "has_fut2", "tac2",
            "child_q_idx", "child_q_val", "child_q_wt", "has_opp_move", "opp_move_flat",
            "has_pv2_move", "pv2_move_flat", "has_opp3_move", "opp3_move_flat",
            "st4_wdl_q", "st20_wdl_q",
        ):
            ta = getattr(rb_a, field)[:n]
            tb = getattr(rb_b, field)[:n]
            assert torch.equal(ta, tb), f"add_pinned mismatch on field {field}"

        # Verify default-OFF allocates 0 tensors for opt-in fields
        rb_off = GpuReplayBuffer(capacity=128, min_window=64)
        assert rb_off.has_opp3_move is None and rb_off.opp3_move_flat is None
        assert rb_off.st4_wdl_q is None and rb_off.st20_wdl_q is None

    # 2. Verify all 3 new capacity arches + opp3/st4/st20 aux heads + AdamW routing + Conv-BN fusion + torch.compile(compute_loss)
    new_arches = (
        "hybrid_1c128_4a160_v320_p80",
        "hybrid_1c128_4a192_v256",
        "hybrid_1c128_5a160_v256",
    )
    loss_fn = torch.compile(compute_loss) if device == "cuda" else compute_loss
    for arch in new_arches:
        torch.manual_seed(23)
        m = build_model(
            arch, in_c=34,
            use_opp_aux=True, use_st_val=True, use_pv2_aux=True,
            use_opp3_aux=True, use_st4_val=True, use_st20_val=True,
        ).to(device)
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
        for p in (
            m.opp3_q.weight, m.opp3_k.weight,
            m.st4_val_head.weight, m.st20_val_head.weight,
        ):
            assert id(p) not in muon_ids, f"Aux head param leaked into Muon in {arch}"

        out = m.forward_train(x)
        assert "opp3_pol" in out and out["opp3_pol"].shape == (4, 4096)
        assert "st4_val" in out and out["st4_val"].shape == (4, 3)
        assert "st20_val" in out and out["st20_val"].shape == (4, 3)
        loss, _ = loss_fn(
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
            has_opp=torch.ones(4, device=device),
            opp_target=torch.randint(0, 4096, (4,), device=device),
            has_pv2=torch.ones(4, device=device),
            pv2_target=torch.randint(0, 4096, (4,), device=device),
            has_opp3=torch.ones(4, device=device),
            opp3_target=torch.randint(0, 4096, (4,), device=device),
            st4_wdl_q=torch.tensor([[200, 40, 15], [10, 200, 45], [5, 50, 200], [85, 85, 85]], dtype=torch.uint8, device=device),
            st20_wdl_q=torch.tensor([[150, 80, 25], [30, 180, 45], [20, 60, 175], [90, 80, 85]], dtype=torch.uint8, device=device),
        )
        loss.backward()
        for p in (
            m.opp3_q.weight, m.opp3_k.weight,
            m.st4_val_head.weight, m.st4_val_head.bias,
            m.st20_val_head.weight, m.st20_val_head.bias,
        ):
            assert torch.isfinite(p.grad).all() and p.grad.abs().sum().item() > 0

    # 3. Verify v16_1h schedule transitions
    dummy_args = SimpleNamespace(
        no_curriculum=False, schedule="v16_1h", sp_resign_thresh=0.95,
        sp_resign_frac=0.15, p_full=1.0, td_lambda=0.90,
        dynamic_sims=False, n_fast=24, n_full=24,
    )
    assert get_curriculum_stage(0.02, dummy_args) == (0.45, 0.25, 0.15, 0.15, 120, 2.0, 0.45, 16, 16, 1.0, 12, 1.0)
    assert get_curriculum_stage(0.10, dummy_args) == (0.15, 0.18, 0.42, 0.25, 180, 2.0, 0.42, 24, 24, 1.0, 10, 1.0)
    assert get_curriculum_stage(0.25, dummy_args) == (0.05, 0.00, 0.70, 0.25, 230, 0.95, 0.38, 32, 32, 1.0, 8, 0.90)
    assert get_curriculum_stage(0.55, dummy_args) == (0.04, 0.00, 0.74, 0.22, 260, 0.95, 0.36, 48, 48, 1.0, 6, 0.90)
    assert get_curriculum_stage(0.75, dummy_args) == (0.04, 0.00, 0.74, 0.22, 260, 0.95, 0.35, 64, 64, 1.0, 6, 0.90)
    assert get_curriculum_stage(0.95, dummy_args) == (0.04, 0.00, 0.74, 0.22, 260, 0.95, 0.35, 80, 80, 1.0, 5, 0.90)

    print("[PASS] Phase J0 features (add_pinned ABI, opp3/st4/st20 aux, 3 new arches, v16_1h) verified.")


def test_4h_rung_features():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for arch in ("hybrid_1c128_5a192_v256", "hybrid_1c128_4a224_v256", "hybrid_1c128_4a256_v256"):
        m = build_model(arch, in_c=34, use_tac_aux=True, use_opp_aux=True, use_st_val=True,
                        use_fut2_aux=True, use_tac2_aux=True, use_pv2_aux=True).to(device).eval()
        inf = copy.deepcopy(m).eval()
        syncer = FusedInferSyncer(inf, m, is_nhwc=(device == "cuda"))
        assert len(syncer.fused_pairs) == 3
        x = torch.randn(2, 34, 8, 8, device=device)
        if device == "cuda":
            m = m.to(memory_format=torch.channels_last)
            inf = inf.to(memory_format=torch.channels_last)
            x = x.to(memory_format=torch.channels_last)
        with torch.no_grad():
            p0, w0, _ = m.forward_infer(x)
            p1, w1, _ = inf.forward_infer(x)
        assert (p0 - p1).abs().max().item() < 2e-3 and (w0 - w1).abs().max().item() < 2e-3

    dummy_4h = SimpleNamespace(
        no_curriculum=False, schedule="v18_4h", sp_resign_thresh=0.90,
        sp_resign_frac=0.06, p_full=1.0, td_lambda=0.97,
        dynamic_sims=False, n_fast=24, n_full=24,
    )
    assert get_curriculum_stage(0.01, dummy_4h) == (0.45, 0.25, 0.15, 0.15, 120, 2.0, 0.45, 16, 16, 1.0, 12, 1.0)
    assert get_curriculum_stage(0.04, dummy_4h) == (0.15, 0.18, 0.42, 0.25, 180, 2.0, 0.42, 24, 24, 1.0, 10, 1.0)
    assert get_curriculum_stage(0.10, dummy_4h) == (0.04, 0.00, 0.74, 0.22, 230, 0.90, 0.38, 32, 32, 1.0, 8, 0.97)
    assert get_curriculum_stage(0.30, dummy_4h) == (0.04, 0.00, 0.74, 0.22, 260, 0.90, 0.36, 48, 48, 1.0, 6, 0.97)
    assert get_curriculum_stage(0.50, dummy_4h) == (0.03, 0.00, 0.75, 0.22, 260, 0.90, 0.35, 64, 64, 1.0, 6, 0.97)
    assert get_curriculum_stage(0.65, dummy_4h) == (0.03, 0.00, 0.75, 0.22, 260, 0.90, 0.35, 96, 96, 1.0, 5, 0.97)
    assert get_curriculum_stage(0.80, dummy_4h) == (0.03, 0.00, 0.75, 0.22, 260, 0.90, 0.34, 128, 128, 1.0, 5, 0.97)
    assert get_curriculum_stage(0.95, dummy_4h) == (0.03, 0.00, 0.75, 0.22, 260, 0.90, 0.34, 160, 160, 1.0, 4, 0.97)

    # Verify Net2DeeperNet (4a192 -> 5a192) exact 0.0 function preservation + step-1 new-layer grads
    src_4 = build_model("hybrid_1c128_4a192_v256", in_c=34, use_st_val=True, use_pv2_aux=True).to(device).eval()
    dst_5 = build_model("hybrid_1c128_5a192_v256", in_c=34, use_st_val=True, use_pv2_aux=True).to(device).eval()
    for p in src_4.parameters():
        if p.ndim >= 2:
            torch.nn.init.normal_(p, 0.0, 0.04)
    widen_hybrid_model(src_4, dst_5, init_std=0.02)
    x = torch.randn(2, 34, 8, 8, device=device)
    with torch.no_grad():
        p0, w0, _ = src_4.forward_infer(x)
        p1, w1, _ = dst_5.forward_infer(x)
    assert (p0 - p1).abs().max().item() < 1e-4 and (w0 - w1).abs().max().item() < 1e-4
    dst_5.train()
    o5 = dst_5.forward_train(x)
    (o5["pol"].pow(2).mean() + o5["wdl"].pow(2).mean()).backward()
    assert dst_5.attns[4].o_proj.weight.grad.abs().sum().item() > 0.0
    assert dst_5.attns[4].w3.weight.grad.abs().sum().item() > 0.0

    # Verify MuonAdamW weight_decay_rel_bias routing
    opt_rb = MuonAdamW(src_4, lr_muon=0.025, lr_adam=0.004, weight_decay_rel_bias=0.01)
    rb_groups = [pg for pg in opt_rb.adam.param_groups if abs(pg["weight_decay"] - 0.01) < 1e-9]
    assert len(rb_groups) == 1 and len(rb_groups[0]["params"]) == 4

    # Verify v19_4h & v19_4h_n192 schedule transitions
    dummy_19 = SimpleNamespace(
        no_curriculum=False, schedule="v19_4h_n192", sp_resign_thresh=0.90,
        sp_resign_frac=0.05, p_full=1.0, td_lambda=0.97,
        dynamic_sims=False, n_fast=24, n_full=24,
    )
    assert get_curriculum_stage(0.15, dummy_19)[7] == 48
    assert get_curriculum_stage(0.65, dummy_19)[7] == 128
    assert get_curriculum_stage(0.80, dummy_19)[7] == 160
    assert get_curriculum_stage(0.95, dummy_19)[7] == 192
    dummy_18n = SimpleNamespace(
        no_curriculum=False, schedule="v18_4h_n192", sp_resign_thresh=0.90,
        sp_resign_frac=0.06, p_full=1.0, td_lambda=0.97,
        dynamic_sims=False, n_fast=24, n_full=24,
    )
    assert get_curriculum_stage(0.30, dummy_18n)[7] == 48
    assert get_curriculum_stage(0.65, dummy_18n)[7] == 96
    assert get_curriculum_stage(0.80, dummy_18n)[7] == 160
    assert get_curriculum_stage(0.95, dummy_18n)[7] == 192
    for sched, expected in (("v18_1h", (64, 96, 128)), ("v18_2h", (64, 128, 160))):
        d_s = SimpleNamespace(
            no_curriculum=False, schedule=sched, sp_resign_thresh=0.90,
            sp_resign_frac=0.10, p_full=1.0, td_lambda=0.97,
            dynamic_sims=False, n_fast=24, n_full=24,
        )
        assert (
            get_curriculum_stage(0.68, d_s)[7],
            get_curriculum_stage(0.80, d_s)[7],
            get_curriculum_stage(0.95, d_s)[7],
        ) == expected

    # Verify Q-decorrelation hooks (lr_val routing, val_dropout infer-free, compute_loss val_weight masking)
    m_vd = build_model("hybrid_1c128_4a192_v256", in_c=34, val_dropout=0.20).to(device)
    opt_lv = MuonAdamW(m_vd, lr_muon=0.025, lr_adam=0.004, lr_val=0.0012, weight_decay_val=0.01)
    val_pgs = [pg for pg in opt_lv.adam.param_groups if abs(pg["lr"] - 0.0012) < 1e-9]
    assert len(val_pgs) == 2  # val decay + val nodecay
    opt_lv.set_lr_scale(0.5)
    assert all(abs(pg["lr"] - 0.0006) < 1e-9 for pg in val_pgs)
    m_vd.eval()
    x_v = torch.randn(4, 34, 8, 8, device=device)
    with torch.no_grad():
        p_a, w_a, _ = m_vd.forward_infer(x_v)
        p_b, w_b, _ = m_vd.forward_infer(x_v)
    assert torch.equal(p_a, p_b) and torch.equal(w_a, w_b)
    m_vd.train()
    ov = m_vd.forward_train(x_v)
    vw = torch.tensor([1.0, 0.0, 0.25, 0.0], device=device)
    loss_w, lv_w = compute_loss(
        ov,
        pol_idx=torch.zeros((4, 64), dtype=torch.int64, device=device),
        pol_prob=torch.full((4, 64), 1.0 / 64.0, device=device),
        has_policy=torch.ones(4, device=device),
        wdl_target=torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]], device=device),
        soft_wdl=torch.full((4, 3), 1.0 / 3.0, device=device),
        st_wdl=None,
        mlh_target=torch.full((4,), 0.5, device=device),
        fut_target=torch.zeros((4, 64), dtype=torch.int64, device=device),
        cq_idx=torch.zeros((4, 16), dtype=torch.int64, device=device),
        cq_val=torch.zeros((4, 16), device=device),
        cq_wt=torch.ones((4, 16), device=device),
        val_weight=vw,
    )
    assert torch.isfinite(loss_w) and torch.isfinite(lv_w[2])
    print("[PASS] 4h rung & Q-decorrelation features (val_weight_q, lr_val, val_dropout, draw_adj, v18/v19_4h) verified.")


def test_lc0_export_adapter():
    import tempfile
    from export_lc0 import _ExportRMSNorm, export_model_to_lc0_pbgz, verify_export
    from model import RMSNorm

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # 1. Verify _ExportRMSNorm is overflow-proof up to FP16 max (|x|=30,000) & NaN-free on all-zero rows
    rn = RMSNorm(160).to(device)
    ern = _ExportRMSNorm(rn, fp16_safe=True).to(device=device, dtype=torch.float16)
    x_ext = torch.zeros((2, 64, 160), device=device, dtype=torch.float16)
    x_ext[0] = torch.randn((64, 160), device=device, dtype=torch.float16) * 3000.0
    x_ext[0, 0, 0] = 30000.0
    y_ext = ern(x_ext)
    assert torch.isfinite(y_ext).all() and (y_ext[1] == 0).all()

    # 2. Verify FP16 & FP32 Lc0 Format-7 ONNX export + parity (vst=0.70) without mutating core model
    m = build_model("hybrid_1c128_4a160_v256", in_c=34, use_tac_aux=True, use_opp_aux=True,
                    use_st_val=True, use_pv2_aux=True).to(device).eval()
    for p in m.parameters():
        if p.ndim >= 2:
            torch.nn.init.normal_(p, 0.0, 0.04)
    n_rn_before = sum(1 for mod in m.modules() if isinstance(mod, RMSNorm))
    with tempfile.TemporaryDirectory() as td:
        for fp16 in (True, False):
            out_p = Path(td) / f"test_{'fp16' if fp16 else 'fp32'}.pb.gz"
            ob = export_model_to_lc0_pbgz(m, out_p, fp16=fp16, vst=0.70, device=device)
            assert out_p.exists() and out_p.stat().st_size > 100_000
            st = verify_export(m, ob, fp16=fp16, vst=0.70, out_path=out_p)
            assert st["onnx_check"] == "PASS"
    n_rn_after = sum(1 for mod in m.modules() if isinstance(mod, RMSNorm))
    assert n_rn_before == n_rn_after
    print("[PASS] Lc0 ONNX export adapter (FP16/FP32, vst=0.70, amax-RMSNorm overflow-proof, zero core mutation) verified.")


def test_short_rung_features():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for arch in ("hybrid_1c128_2a160_v256", "hybrid_1c128_3a160_v256", "hybrid_1c128_4a128_v256", "hybrid_1c128_3a128_v192"):
        m = build_model(
            arch, in_c=34, use_tac_aux=True, use_opp_aux=True, use_st_val=True,
            use_fut2_aux=True, use_tac2_aux=True, use_pv2_aux=True,
            use_st4_val=True, use_opp3_aux=True,
        ).to(device).eval()
        inf = copy.deepcopy(m).eval()
        syncer = FusedInferSyncer(inf, m, is_nhwc=(device == "cuda"))
        assert len(syncer.fused_pairs) == 3, f"{arch}: expected 3 fused Conv+BN pairs"
        x = torch.randn(2, 34, 8, 8, device=device)
        if device == "cuda":
            m = m.to(memory_format=torch.channels_last)
            inf = inf.to(memory_format=torch.channels_last)
            x = x.to(memory_format=torch.channels_last)
        with torch.no_grad():
            p0, w0, _ = m.forward_infer(x)
            p1, w1, _ = inf.forward_infer(x)
        assert (p0 - p1).abs().max().item() < 2e-3 and (w0 - w1).abs().max().item() < 2e-3

    # Verify Net2DeeperNet 2a160_v256 -> 3a160_v256 exact function preservation
    src2 = build_model("hybrid_1c128_2a160_v256", in_c=34, use_st_val=True, use_pv2_aux=True, use_st4_val=True, use_opp3_aux=True).to(device).eval()
    dst3 = build_model("hybrid_1c128_3a160_v256", in_c=34, use_st_val=True, use_pv2_aux=True, use_st4_val=True, use_opp3_aux=True).to(device).eval()
    for p in src2.parameters():
        if p.ndim >= 2:
            torch.nn.init.normal_(p, 0.0, 0.04)
    widen_hybrid_model(src2, dst3, init_std=0.02)
    x2 = torch.randn(2, 34, 8, 8, device=device)
    with torch.no_grad():
        pa, wa, _ = src2.forward_infer(x2)
        pb, wb, _ = dst3.forward_infer(x2)
    assert (pa - pb).abs().max().item() < 1e-4 and (wa - wb).abs().max().item() < 1e-4

    d15 = SimpleNamespace(
        no_curriculum=False, schedule="v17_15m", sp_resign_thresh=0.90,
        sp_resign_frac=0.10, p_full=1.0, td_lambda=0.97,
        dynamic_sims=False, n_fast=24, n_full=24,
    )
    assert [get_curriculum_stage(f, d15)[7] for f in (0.04, 0.15, 0.35, 0.65, 0.90)] == [16, 24, 32, 48, 64]
    d18_15 = SimpleNamespace(**{**d15.__dict__, "schedule": "v18_15m", "sp_resign_frac": 0.06})
    assert [get_curriculum_stage(f, d18_15)[7] for f in (0.02, 0.08, 0.30, 0.60, 0.90)] == [16, 24, 32, 48, 64]
    d30 = SimpleNamespace(
        no_curriculum=False, schedule="v17_30m", sp_resign_thresh=0.90,
        sp_resign_frac=0.12, p_full=1.0, td_lambda=0.97,
        dynamic_sims=False, n_fast=24, n_full=24,
    )
    assert [get_curriculum_stage(f, d30)[7] for f in (0.03, 0.12, 0.30, 0.60, 0.80, 0.95)] == [16, 24, 32, 48, 64, 80]
    d1h_fb = SimpleNamespace(**{**d15.__dict__, "schedule": "v17_1h_fb", "sp_resign_frac": 0.05})
    assert [get_curriculum_stage(f, d1h_fb)[7] for f in (0.01, 0.03, 0.20, 0.50, 0.75, 0.90)] == [16, 24, 32, 48, 64, 96]
    d4h_fb = SimpleNamespace(**{**d15.__dict__, "schedule": "v18_4h_n256_fb", "sp_resign_frac": 0.015})
    assert [get_curriculum_stage(f, d4h_fb)[7] for f in (0.002, 0.01, 0.08, 0.25, 0.45, 0.65, 0.80, 0.95)] == [16, 24, 32, 48, 64, 96, 192, 256]
    print("[PASS] 15m/30m/fast-boot architectures (2a160->3a160 Net2Deeper, 4a128, 3a128) & schedules (v17/v18_15m, v17_30m, v17_1h_fb, v18_4h_n256_fb) verified.")


def test_int8_infer():
    if not torch.cuda.is_available():
        return
    from int8_utils import convert_to_int8_infer
    torch.manual_seed(31)
    src = build_model("hybrid_1c128_4a256_v256", in_c=34, use_st_val=True, use_pv2_aux=True).cuda().to(memory_format=torch.channels_last).eval()
    for p in src.parameters():
        if p.ndim >= 2:
            torch.nn.init.normal_(p, 0.0, 0.03)
    dst = copy.deepcopy(src).to(torch.bfloat16).to(memory_format=torch.channels_last).eval()
    n_i8 = convert_to_int8_infer(dst, quantize_w3=True)
    assert n_i8 == 16
    syncer = FusedInferSyncer(dst, src, is_nhwc=True)
    assert len(syncer.fused_pairs) == 3 and len(syncer.int8_pairs) == 16

    x = torch.randn(4, 34, 8, 8, device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    with torch.no_grad():
        p_ref, w_ref, _ = src.to(torch.bfloat16).forward_infer(x)
        p_q, w_q, _ = dst.forward_infer(x)
    assert torch.isfinite(p_q).all() and torch.isfinite(w_q).all()
    q_ref = torch.softmax(w_ref.float(), -1)[:, 0] - torch.softmax(w_ref.float(), -1)[:, 2]
    q_q = torch.softmax(w_q.float(), -1)[:, 0] - torch.softmax(w_q.float(), -1)[:, 2]
    dq = (q_ref - q_q).abs().mean().item()
    assert dq < 0.05, f"W8A8 INT8 dQ too large: {dq}"
    # Verify CUDA-Graph safe in-place weight sync updates outputs
    with torch.no_grad():
        src.attns[0].qkv.weight.mul_(1.2)
    syncer.sync()
    with torch.no_grad():
        p_q2, _, _ = dst.forward_infer(x)
    assert (p_q2 - p_q).abs().max().item() > 1e-3
    print(f"[PASS] Triton W8A8 INT8 inference & FusedInferSyncer CUDA-Graph sync verified (n_i8={n_i8}, mean|dQ|={dq:.4f}).")


if __name__ == "__main__":
    test_cpp_libraries()
    test_model_and_fused_syncer()
    test_net2wider_exactness_and_grads()
    test_phase_i0b_features()
    test_phase_j0_features()
    test_4h_rung_features()
    test_short_rung_features()
    test_int8_infer()
    test_lc0_export_adapter()
    print("\nALL NANO-CHESSZERO TESTS PASSED!")

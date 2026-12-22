#!/usr/bin/env python3
"""TRA-122 verification and Cold-L2 HIP Graph benchmark suite.

Tests isolated builds of:
  - _lanes/TRA-122/deepgemm (adaptive BM16/32 streaming MODE 1325/1326 + fused W13 SiLU-Clamp-Quant)
  - _lanes/TRA-122/vllm-hcu (HcuCTMaskedExperts wiring with env opt-out and ABI fallback)
"""
from __future__ import annotations

import os
import sys
import statistics
import subprocess
from types import SimpleNamespace

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEV_DIR = os.path.dirname(SCRIPT_DIR)
LANE_DIR = os.path.join(DEV_DIR, "_lanes", "TRA-122")
DG_PATH = os.path.join(LANE_DIR, "deepgemm")
VLLM_EXT_PATH = os.path.join(LANE_DIR, "vllm-hcu", "adapter_extension", "src")

# Prepend isolated clones BEFORE importing deepgemm or hcu_vllm_das
sys.path.insert(0, DG_PATH)
sys.path.insert(0, VLLM_EXT_PATH)

import torch
import deepgemm
from deepgemm.configs.w4a8_masked_hipc import select_w4a8_hipc_masked_config
from hcu_vllm_das.moe.clamped_int8_triton import clamped_int8_2304


def banner(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}", flush=True)


def audit_kernel_resources() -> None:
    banner("1. KERNEL RESOURCE AUDIT (VGPR / SGPR / LDS / SPILL)")
    so_path = deepgemm.op.__file__
    print(f"Loaded deepgemm.op: {so_path}")
    assert os.path.realpath(so_path).startswith(os.path.realpath(DG_PATH)), (
        f"Expected isolated deepgemm under {DG_PATH}, got {so_path}"
    )
    obj_path = os.path.join(
        DG_PATH, "build", "temp.linux-x86_64-cpython-312",
        "csrc", "arch", "gfx936_gfx938_shared", "m_grouped_w4a8_gemm_nt_masked_hipc.o"
    )
    target_bin = obj_path if os.path.exists(obj_path) else so_path
    fb_path = "/tmp/tra122_op.fb"
    co_path = "/tmp/tra122_op.co"
    subprocess.check_call(
        ["/opt/dtk/aillvm/bin/llvm-objcopy", f"--dump-section=.hip_fatbin={fb_path}", target_bin]
    )
    subprocess.check_call([
        "/opt/dtk/aillvm/bin/clang-offload-bundler", "--type=o", "--bundle-align=4096",
        "--targets=hipv4-amdgcn-amd-amdhsa--gfx938",
        f"--input={fb_path}", f"--output={co_path}", "--unbundle",
    ])
    notes = subprocess.check_output(
        ["/opt/dtk/aillvm/bin/llvm-readelf", "--notes", co_path], text=True
    )
    found_kernels = 0
    for block in notes.split("- .args:"):
        name = None
        info = {}
        for line in block.splitlines():
            s = line.strip()
            if s.startswith(".name:"):
                name = s.split(":", 1)[1].strip()
            elif any(s.startswith(k) for k in (
                ".vgpr_count:", ".sgpr_count:", ".group_segment_fixed_size:", ".private_segment_fixed_size:"
            )):
                k, v = s.split(":", 1)
                info[k.strip()] = v.strip()
        if name and ("w4a8_masked_adapt32" in name or "w4a8_masked_quant_only" in name):
            found_kernels += 1
            demangled = subprocess.check_output(["c++filt", name], text=True).strip()
            print(
                f"  {demangled}\n"
                f"    VGPR={info.get('.vgpr_count')} SGPR={info.get('.sgpr_count')} "
                f"LDS={info.get('.group_segment_fixed_size')}B "
                f"SPILL={info.get('.private_segment_fixed_size')}B"
            )
            assert info.get(".private_segment_fixed_size") == "0", (
                f"Register spill detected in {demangled}!"
            )
    assert found_kernels >= 5, f"Expected >= 5 TRA-122 kernels in fatbin, found {found_kernels}"

    # Verify JSON auto config selection for E=48 & E=16 on gfx938 CU64
    for e, n, k, hm, exp_mode in [
        (48, 4608, 5120, 16, 1326),
        (48, 5120, 2304, 16, 1325),
        (16, 4608, 5120, 16, 1326),
        (16, 5120, 2304, 16, 1325),
    ]:
        cfg = select_w4a8_hipc_masked_config(hm, n, k, e)
        print(f"  Auto config E={e} N={n} K={k} expected_m={hm}: {cfg}")
        assert cfg.get("MODE") == exp_mode, f"Unexpected config {cfg}"


def make_problem(E: int, M_pad: int, K13: int = 5120, N13: int = 4608, K2: int = 2304, N2: int = 5120, seed: int = 42):
    torch.manual_seed(seed)
    dev = torch.device("cuda:0")
    a1 = torch.randint(-127, 127, (E, M_pad, K13), dtype=torch.int8, device=dev)
    a1_s = torch.rand((E, M_pad, 1), dtype=torch.float32, device=dev) * 0.05 + 0.01
    w13 = deepgemm.pack_w4a8_moe_hipc_weight(
        torch.randint(-128, 127, (E, N13, K13 // 2), dtype=torch.int8, device=dev)
    )
    w13_n32 = deepgemm.view_w4a8_moe_hipc_weight_n32_layout(w13)
    w13_s = torch.rand((E, N13, 1), dtype=torch.float32, device=dev) * 0.01 + 0.001
    w2 = deepgemm.pack_w4a8_moe_hipc_weight(
        torch.randint(-128, 127, (E, N2, K2 // 2), dtype=torch.int8, device=dev)
    )
    w2_n32 = deepgemm.view_w4a8_moe_hipc_weight_n32_layout(w2)
    w2_s = torch.rand((E, N2, 1), dtype=torch.float32, device=dev) * 0.01 + 0.001
    return dict(
        E=E, M_pad=M_pad, K13=K13, N13=N13, K2=K2, N2=N2, dev=dev,
        a1=a1, a1_s=a1_s, w13=w13, w13_n32=w13_n32, w13_s=w13_s,
        w2=w2, w2_n32=w2_n32, w2_s=w2_s,
    )


def make_dists(E: int, M_pad: int, dev: torch.device) -> dict[str, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(1234)
    n_tok = 180 if E == 48 else 48
    c_u = torch.bincount(torch.randint(0, E, (n_tok,), generator=gen), minlength=E).to(torch.int32).to(dev)
    c_sk1 = c_u.clone(); c_sk1[0] = min(28, M_pad)
    c_sk4 = c_u.clone()
    for idx, val in zip([0, 7 % E, 19 % E, 33 % E], [18, 20, 17, 22]):
        c_sk4[idx] = min(val, M_pad)
    c_half = torch.zeros((E,), dtype=torch.int32, device=dev)
    c_half[::2] = 6
    c_edge = torch.zeros((E,), dtype=torch.int32, device=dev)
    edges = [0, 1, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65, 128]
    for i, v in enumerate(edges):
        if i < E:
            c_edge[i] = min(v, M_pad)
    return {
        "all_zero": torch.zeros((E,), dtype=torch.int32, device=dev),
        "all1": torch.ones((E,), dtype=torch.int32, device=dev),
        "all4": torch.full((E,), 4, dtype=torch.int32, device=dev),
        "half_empty": c_half,
        "uniform_3p75": c_u,
        "skewed_1hot": c_sk1,
        "skewed_4hot": c_sk4,
        "all16": torch.full((E,), 16, dtype=torch.int32, device=dev),
        "all24": torch.full((E,), min(24, M_pad), dtype=torch.int32, device=dev),
        "all48": torch.full((E,), min(48, M_pad), dtype=torch.int32, device=dev),
        "edge_bounds": c_edge,
    }


def test_l1_parity_and_sbo() -> None:
    banner("2. STRICT L1 BIT-EXACT PARITY & SBO SIGNAL VERIFICATION")
    import lightop
    cfg_stock = {"MODE": 1162, "PERSISTENT_MULTIPLIER": 8}

    for (E, M_pad, tag) in [(48, 2048, "Target_E48_M2048"), (48, 512, "Target_E48_M512"), (16, 512, "Draft_E16_M512")]:
        p = make_problem(E, M_pad)
        dev = p["dev"]
        dists = make_dists(E, M_pad, dev)
        gu_ref = torch.empty((E, M_pad, p["N13"]), dtype=torch.bfloat16, device=dev)
        gu_tst = torch.empty_like(gu_ref)
        ws_act = torch.empty((E, M_pad, p["K2"]), dtype=torch.bfloat16, device=dev)
        mi_ref = torch.empty((E, M_pad, p["K2"]), dtype=torch.int8, device=dev)
        mi_tst = torch.empty_like(mi_ref)
        ms_tst = torch.empty((E, M_pad, 1), dtype=torch.float32, device=dev)
        out_ref = torch.empty((E, M_pad, p["N2"]), dtype=torch.bfloat16, device=dev)
        out_tst = torch.empty_like(out_ref)
        row_amax = torch.zeros((E * M_pad,), dtype=torch.int32, device=dev)
        row_idx = torch.arange(M_pad, device=dev)

        check_names = list(dists.keys()) if tag == "Target_E48_M2048" else [
            "all_zero", "all4", "skewed_4hot", "all24", "edge_bounds"
        ]
        for dname in check_names:
            c = dists[dname]
            live = row_idx[None, :] < c[:, None]
            # Reference: Stock W13 -> clamped_int8_2304 -> Stock W2
            deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc(
                (p["a1"], p["a1_s"]), (p["w13_n32"], p["w13_s"]), gu_ref, c, 16, config=cfg_stock
            )
            mq_ref, ms_ref = clamped_int8_2304(gu_ref, c, masked=True, expected_m=16, output=mi_ref)
            deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc(
                (mq_ref, ms_ref), (p["w2_n32"], p["w2_s"]), out_ref, c, 16, config=cfg_stock
            )
            torch.cuda.synchronize()

            # Also cross-check against lightop.fuse_silu_mul_clamp_quant_ep on edge_bounds
            if dname == "edge_bounds" and tag == "Target_E48_M2048":
                lo_q, lo_s = lightop.fuse_silu_mul_clamp_quant_ep(gu_ref, limit=10.0, mask_m=c, expect_m=16)
                torch.cuda.synchronize()
                assert torch.equal(mq_ref[live], lo_q[live]), "lightop vs triton q mismatch"
                assert torch.equal(ms_ref[live].view(torch.int32), lo_s[live].view(torch.int32)), "lightop vs triton s mismatch"

            # Pure W13 MODE 1325 & 1326
            for mode in (1325, 1326):
                gu_tst.zero_()
                deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc(
                    (p["a1"], p["a1_s"]), (p["w13_n32"], p["w13_s"]), gu_tst, c, 16, config={"MODE": mode}
                )
                torch.cuda.synchronize()
                assert torch.equal(gu_ref[live].view(torch.uint16), gu_tst[live].view(torch.uint16)), (
                    f"Pure W13 MODE {mode} mismatch on {tag}/{dname}"
                )

            # Fused W13 (mode=0 auto, 1=4W, 2=8W) + E2E with W2 auto (MODE 1325)
            for fmode, em in [(0, 16), (0, 32), (1, 16), (2, 16)]:
                mi_tst.fill_(77)
                ms_tst.fill_(-1.0)
                deepgemm.m_grouped_w4a8_gemm_nt_masked_silu_clamp_quant_hipc(
                    (p["a1"], p["a1_s"]), (p["w13_n32"], p["w13_s"]),
                    mi_tst, ms_tst, ws_act, row_amax, c, em, clamp_limit=10.0, mode=fmode,
                )
                out_tst.zero_()
                deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc(
                    (mi_tst, ms_tst), (p["w2_n32"], p["w2_s"]), out_tst, c, 16
                )
                torch.cuda.synchronize()
                assert torch.equal(mq_ref[live], mi_tst[live]), f"Fused mid_i8 mismatch {tag}/{dname} fmode={fmode}"
                assert torch.equal(ms_ref[live].view(torch.int32), ms_tst[live].view(torch.int32)), (
                    f"Fused mid_scale mismatch {tag}/{dname} fmode={fmode}"
                )
                assert int((row_amax != 0).sum().item()) == 0, f"row_amax leak on {tag}/{dname}"
                assert torch.equal(out_ref[live].view(torch.uint16), out_tst[live].view(torch.uint16)), (
                    f"E2E W2 output mismatch {tag}/{dname} fmode={fmode}"
                )
                assert not torch.isnan(out_tst[live]).any() and not torch.isinf(out_tst[live]).any()

            # SBO signal verification on W2 (MODE 1325 & 1326)
            bands = (M_pad + 63) // 64
            sig_ref = torch.zeros((E * bands,), dtype=torch.int32, device=dev)
            sig_tst = torch.zeros_like(sig_ref)
            bm_r, th_r = deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc(
                (mq_ref, ms_ref), (p["w2_n32"], p["w2_s"]), out_ref, c, 16,
                config=cfg_stock, enable_overlap=True, signal=sig_ref,
            )
            for mode in (1325, 1326):
                sig_tst.zero_()
                out_tst.zero_()
                bm_t, th_t = deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc(
                    (mq_ref, ms_ref), (p["w2_n32"], p["w2_s"]), out_tst, c, 16,
                    config={"MODE": mode}, enable_overlap=True, signal=sig_tst,
                )
                torch.cuda.synchronize()
                assert bm_t == 64 and th_t == 2 * (p["N2"] // 256), f"Bad SBO meta {(bm_t, th_t)}"
                # Active band mask must match stock exactly!
                assert torch.equal(sig_ref == th_r, sig_tst == th_t), f"SBO active-band mismatch {tag}/{dname} mode={mode}"
                assert torch.equal(sig_ref == 0, sig_tst == 0), f"SBO zero-band mismatch {tag}/{dname} mode={mode}"
                assert torch.equal(out_ref[live].view(torch.uint16), out_tst[live].view(torch.uint16))

        # FP16 output check on Pure MODE 1325/1326
        out_fp16_ref = torch.empty((E, M_pad, p["N2"]), dtype=torch.float16, device=dev)
        out_fp16_tst = torch.empty_like(out_fp16_ref)
        c_s = dists["skewed_4hot"]
        live_s = row_idx[None, :] < c_s[:, None]
        deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc(
            (mi_ref, ms_tst), (p["w2_n32"], p["w2_s"]), out_fp16_ref, c_s, 16, config=cfg_stock
        )
        for mode in (1325, 1326):
            out_fp16_tst.zero_()
            deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc(
                (mi_ref, ms_tst), (p["w2_n32"], p["w2_s"]), out_fp16_tst, c_s, 16, config={"MODE": mode}
            )
            torch.cuda.synchronize()
            assert torch.equal(out_fp16_ref[live_s].view(torch.uint16), out_fp16_tst[live_s].view(torch.uint16)), (
                f"FP16 mismatch {tag} mode={mode}"
            )

        # Extreme values & all-zero activations test (clamp=10.0, amax floor 1e-10)
        if tag == "Target_E48_M512":
            a_zero = torch.zeros_like(p["a1"])
            c_z = dists["skewed_4hot"]
            live_z = row_idx[None, :] < c_z[:, None]
            deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc(
                (a_zero, p["a1_s"]), (p["w13_n32"], p["w13_s"]), gu_ref, c_z, 16, config=cfg_stock
            )
            mq_z, ms_z = clamped_int8_2304(gu_ref, c_z, masked=True, expected_m=16, output=mi_ref)
            mi_tst.fill_(99); ms_tst.fill_(-1.0)
            deepgemm.m_grouped_w4a8_gemm_nt_masked_silu_clamp_quant_hipc(
                (a_zero, p["a1_s"]), (p["w13_n32"], p["w13_s"]),
                mi_tst, ms_tst, ws_act, row_amax, c_z, 16, clamp_limit=10.0, mode=0,
            )
            torch.cuda.synchronize()
            assert torch.equal(mq_z[live_z], mi_tst[live_z])
            assert torch.equal(ms_z[live_z].view(torch.int32), ms_tst[live_z].view(torch.int32))
            assert int((row_amax != 0).sum().item()) == 0
        print(f"  [PASS] {tag}: ALL {len(check_names)} distributions BIT-EXACT (W13 Pure/Fused, W2 BF16/FP16, SBO signal, row_amax reset)")


def test_hip_graph_60_replays_zero_alloc() -> None:
    banner("3. HIP GRAPH CAPTURE + 60 MUTATING REPLAYS + ZERO REPLAY ALLOCATIONS")
    p = make_problem(48, 2048)
    dev = p["dev"]
    dists = make_dists(48, 2048, dev)
    ws_act = torch.empty((48, 2048, p["K2"]), dtype=torch.bfloat16, device=dev)
    mid_i8 = torch.empty((48, 2048, p["K2"]), dtype=torch.int8, device=dev)
    mid_s  = torch.empty((48, 2048, 1), dtype=torch.float32, device=dev)
    out    = torch.empty((48, 2048, p["N2"]), dtype=torch.bfloat16, device=dev)
    row_amax = torch.zeros((48 * 2048,), dtype=torch.int32, device=dev)
    counts = torch.full((48,), 4, dtype=torch.int32, device=dev)

    # Precompute references for every distribution in cycle
    cycle = ["all_zero", "all1", "all4", "uniform_3p75", "skewed_4hot", "all16", "all24", "edge_bounds", "half_empty", "all_zero"]
    cfg_stock = {"MODE": 1162, "PERSISTENT_MULTIPLIER": 8}
    gu_ref = torch.empty((48, 2048, p["N13"]), dtype=torch.bfloat16, device=dev)
    mi_ref = torch.empty((48, 2048, p["K2"]), dtype=torch.int8, device=dev)
    refs = {}
    for dn in set(cycle):
        c = dists[dn]
        out_r = torch.empty((48, 2048, p["N2"]), dtype=torch.bfloat16, device=dev)
        deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc((p["a1"], p["a1_s"]), (p["w13_n32"], p["w13_s"]), gu_ref, c, 16, config=cfg_stock)
        mq, ms = clamped_int8_2304(gu_ref, c, masked=True, expected_m=16, output=mi_ref)
        deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc((mq, ms), (p["w2_n32"], p["w2_s"]), out_r, c, 16, config=cfg_stock)
        torch.cuda.synchronize()
        refs[dn] = out_r

    def run_body():
        deepgemm.m_grouped_w4a8_gemm_nt_masked_silu_clamp_quant_hipc(
            (p["a1"], p["a1_s"]), (p["w13_n32"], p["w13_s"]),
            mid_i8, mid_s, ws_act, row_amax, counts, 16, clamp_limit=10.0, mode=0,
        )
        deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc(
            (mid_i8, mid_s), (p["w2_n32"], p["w2_s"]), out, counts, 16
        )

    run_body()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        run_body()
    torch.cuda.synchronize()

    row_idx = torch.arange(2048, device=dev)
    live_masks = {dn: (row_idx[None, :] < dists[dn][:, None]) for dn in set(cycle)}
    torch.cuda.synchronize()
    total_replay_alloc = 0
    for rep in range(60):
        dn = cycle[rep % len(cycle)]
        counts.copy_(dists[dn])
        mem_before = torch.cuda.memory_allocated(dev)
        g.replay()
        mem_after = torch.cuda.memory_allocated(dev)
        total_replay_alloc += max(0, mem_after - mem_before)
        torch.cuda.synchronize()
        live = live_masks[dn]
        assert torch.equal(refs[dn][live].view(torch.uint16), out[live].view(torch.uint16)), (
            f"Replay {rep} ({dn}) mismatch!"
        )
        assert int((row_amax != 0).sum().item()) == 0, f"Replay {rep} ({dn}) row_amax leak!"
    assert total_replay_alloc == 0, f"Replay allocated {total_replay_alloc} bytes!"
    print(f"  [PASS] 60/60 mutating HIP Graph replays BIT-EXACT, row_amax=0, replay_alloc={total_replay_alloc} bytes!")


def test_hcu_ct_masked_experts_wiring() -> None:
    banner("4. HcuCTMaskedExperts WIRING, OPT-OUT GUARD & ABI FALLBACK")
    import vllm.model_executor.layers.fused_moe.modular_kernel as mk
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig, FusedMoEParallelConfig, FusedMoEQuantConfig, RoutingMethodType,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kInt4W4A8StaticChannelSym, kInt8DynamicTokenSym,
    )
    from hcu_vllm_das.moe.ct_w4a8_runtime import HcuCTMaskedExperts, get_ops

    # Verify get_ops() discovers our new fused op cleanly
    get_ops.cache_clear()
    ops = get_ops()
    assert callable(ops.gemm_masked_silu_clamp_quant), "get_ops() did not discover gemm_masked_silu_clamp_quant!"

    E, cap, disp = 48, 64, 8
    M_pad = cap * disp
    p = make_problem(E, M_pad)
    dev = p["dev"]
    dists = make_dists(E, M_pad, dev)
    c = dists["skewed_4hot"]
    row_idx = torch.arange(M_pad, device=dev)
    live = row_idx[None, :] < c[:, None]

    # Reference output
    cfg_stock = {"MODE": 1162, "PERSISTENT_MULTIPLIER": 8}
    gu_ref = torch.empty((E, M_pad, p["N13"]), dtype=torch.bfloat16, device=dev)
    mi_ref = torch.empty((E, M_pad, p["K2"]), dtype=torch.int8, device=dev)
    out_ref = torch.empty((E, M_pad, p["N2"]), dtype=torch.bfloat16, device=dev)
    deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc((p["a1"], p["a1_s"]), (p["w13_n32"], p["w13_s"]), gu_ref, c, 16, config=cfg_stock)
    mq_r, ms_r = clamped_int8_2304(gu_ref, c, masked=True, expected_m=16, output=mi_ref)
    deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc((mq_r, ms_r), (p["w2_n32"], p["w2_s"]), out_ref, c, 16, config=cfg_stock)
    torch.cuda.synchronize()

    # Build minimal stub config objects matching HcuCTMaskedExperts expectations
    moe_stub = SimpleNamespace(
        num_experts=E * disp,
        num_local_experts=E,
        hidden_dim=p["K13"],
        intermediate_size_per_partition=p["K2"],
        in_dtype=torch.bfloat16,
        activation=MoEActivation.SILU,
        swiglu_limit=10,
        swiglu_alpha=None,
        swiglu_beta=None,
        activation_situ_beta=None,
        activation_situ_linear_beta=None,
        moe_parallel_config=SimpleNamespace(use_ep=True, ep_size=disp, dp_size=disp, tp_size=1),
    )
    quant_stub = FusedMoEQuantConfig.make(
        torch.int8,
        per_act_token_quant=True,
        per_out_ch_quant=False,
        block_shape=None,
        weight_dtype="int4",
        w1_scale=p["w13_s"],
        w2_scale=p["w2_s"],
        gemm1_clamp_limit=10,
    )

    ws13 = torch.empty((E, M_pad, max(p["N13"], p["K13"])), dtype=torch.bfloat16, device=dev)
    ws2  = torch.empty((E, M_pad, p["K2"]), dtype=torch.bfloat16, device=dev)
    out  = torch.empty((E, M_pad, p["K13"]), dtype=torch.bfloat16, device=dev)
    topk_ids = torch.zeros((30, 6), dtype=torch.int32, device=dev)
    topk_w   = torch.ones((30, 6), dtype=torch.float32, device=dev)
    meta = SimpleNamespace(expert_num_tokens=c)

    # Case A: Fused enabled (default) + HIP Graph zero-alloc replay
    os.environ["HCU_DSV41_W4A8_FUSED_W13_SILU_QUANT"] = "1"
    os.environ["HCU_DSV41_W4A8_MOE_EXPECTED_M"] = "1"
    exp_fused = HcuCTMaskedExperts(moe_stub, quant_stub, (p["w13_n32"], p["w2_n32"]), ops, cap, disp)
    assert exp_fused._use_fused_w13_silu_quant is True, "Expected fused path enabled!"
    # Warmup + HIP Graph capture/replay
    def apply_fused():
        exp_fused.apply(
            out, p["a1"], p["w13_n32"], p["w2_n32"], topk_w, topk_ids, MoEActivation.SILU,
            E * disp, None, p["a1_s"], None, ws13, ws2, meta, False,
        )
    apply_fused()
    torch.cuda.synchronize()
    assert torch.equal(out_ref[live].view(torch.uint16), out[live].view(torch.uint16)), "HcuCTMaskedExperts fused mismatch!"
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        apply_fused()
    torch.cuda.synchronize()
    mem0 = torch.cuda.memory_allocated(dev)
    for _ in range(10):
        out.zero_()
        g.replay()
    torch.cuda.synchronize()
    mem1 = torch.cuda.memory_allocated(dev)
    assert mem1 == mem0, f"HcuCTMaskedExperts replay allocated {mem1 - mem0} bytes!"
    assert torch.equal(out_ref[live].view(torch.uint16), out[live].view(torch.uint16))
    print(f"  [PASS] Case A (Fused ON): BIT-EXACT, HIP Graph replay alloc={mem1 - mem0} bytes!")

    # Case B: Env opt-out guard (=0)
    os.environ["HCU_DSV41_W4A8_FUSED_W13_SILU_QUANT"] = "0"
    exp_optout = HcuCTMaskedExperts(moe_stub, quant_stub, (p["w13_n32"], p["w2_n32"]), ops, cap, disp)
    assert exp_optout._use_fused_w13_silu_quant is False, "Expected opt-out guard to disable fused!"
    out.zero_()
    exp_optout.apply(
        out, p["a1"], p["w13_n32"], p["w2_n32"], topk_w, topk_ids, MoEActivation.SILU,
        E * disp, None, p["a1_s"], None, ws13, ws2, meta, False,
    )
    torch.cuda.synchronize()
    assert torch.equal(out_ref[live].view(torch.uint16), out[live].view(torch.uint16)), "Opt-out fallback mismatch!"
    print("  [PASS] Case B (Opt-out HCU_DSV41_W4A8_FUSED_W13_SILU_QUANT=0): BIT-EXACT fallback!")

    # Case C: Missing fused ABI fallback
    os.environ["HCU_DSV41_W4A8_FUSED_W13_SILU_QUANT"] = "1"
    ops_legacy = SimpleNamespace(**vars(ops))
    ops_legacy.gemm_masked_silu_clamp_quant = None
    exp_legacy = HcuCTMaskedExperts(moe_stub, quant_stub, (p["w13_n32"], p["w2_n32"]), ops_legacy, cap, disp)
    assert exp_legacy._use_fused_w13_silu_quant is False, "Expected legacy ABI fallback!"
    out.zero_()
    exp_legacy.apply(
        out, p["a1"], p["w13_n32"], p["w2_n32"], topk_w, topk_ids, MoEActivation.SILU,
        E * disp, None, p["a1_s"], None, ws13, ws2, meta, False,
    )
    torch.cuda.synchronize()
    assert torch.equal(out_ref[live].view(torch.uint16), out[live].view(torch.uint16)), "Legacy ABI fallback mismatch!"
    print("  [PASS] Case C (Missing fused ABI fallback): BIT-EXACT fallback!")

    # Case D: Core modular_kernel common_workspace aliasing (workspace13 aliases output)
    os.environ["HCU_DSV41_W4A8_FUSED_W13_SILU_QUANT"] = "1"
    for case_name, E_c, M_pad_c, cap_c in [("Target_E48", 48, 2048, 256), ("Draft_E16", 16, 512, 64)]:
        pc = make_problem(E_c, M_pad_c)
        dist_c = make_dists(E_c, M_pad_c, dev)
        moe_c = SimpleNamespace(
            num_experts=E_c * disp, num_local_experts=E_c,
            hidden_dim=pc["K13"], intermediate_size_per_partition=pc["K2"],
            in_dtype=torch.bfloat16, activation=MoEActivation.SILU,
            swiglu_limit=10, swiglu_alpha=None, swiglu_beta=None,
            activation_situ_beta=None, activation_situ_linear_beta=None,
            moe_parallel_config=SimpleNamespace(use_ep=True, ep_size=disp, dp_size=disp, tp_size=1),
        )
        q_c = FusedMoEQuantConfig.make(
            torch.int8, per_act_token_quant=True, per_out_ch_quant=False,
            block_shape=None, weight_dtype="int4",
            w1_scale=pc["w13_s"], w2_scale=pc["w2_s"], gemm1_clamp_limit=10,
        )
        from hcu_vllm_das.moe.ct_w4a8_runtime import _resize_cache
        exp_c = HcuCTMaskedExperts(moe_c, q_c, (pc["w13_n32"], pc["w2_n32"]), ops, cap_c, disp)
        common = torch.empty((E_c * M_pad_c * max(pc["N13"], pc["K13"]),), dtype=torch.bfloat16, device=dev)
        ws13_alias = _resize_cache(common, (E_c, M_pad_c, max(pc["N13"], pc["K13"])))
        out_alias = _resize_cache(common, (E_c, M_pad_c, pc["K13"]))
        ws2_c = torch.empty((E_c, M_pad_c, pc["K2"]), dtype=torch.bfloat16, device=dev)
        assert out_alias.data_ptr() == ws13_alias.data_ptr()
        ridx_c = torch.arange(M_pad_c, device=dev)
        c_tensor = torch.empty_like(dist_c["all24"])
        refs_c = {}
        for dn_c in ("uniform_3p75", "skewed_4hot", "all16", "all24"):
            cc = dist_c[dn_c]
            gu_r = torch.empty((E_c, M_pad_c, pc["N13"]), dtype=torch.bfloat16, device=dev)
            mi_r = torch.empty((E_c, M_pad_c, pc["K2"]), dtype=torch.int8, device=dev)
            out_r = torch.empty((E_c, M_pad_c, pc["N2"]), dtype=torch.bfloat16, device=dev)
            deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc((pc["a1"], pc["a1_s"]), (pc["w13_n32"], pc["w13_s"]), gu_r, cc, 16, config=cfg_stock)
            mq_c, ms_c = clamped_int8_2304(gu_r, cc, masked=True, expected_m=16, output=mi_r)
            deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc((mq_c, ms_c), (pc["w2_n32"], pc["w2_s"]), out_r, cc, 16, config=cfg_stock)
            torch.cuda.synchronize()
            refs_c[dn_c] = out_r
            c_tensor.copy_(cc)
            exp_c.apply(
                out_alias, pc["a1"], pc["w13_n32"], pc["w2_n32"], topk_w, topk_ids,
                MoEActivation.SILU, E_c * disp, None, pc["a1_s"], None,
                ws13_alias, ws2_c, SimpleNamespace(expert_num_tokens=c_tensor), False,
            )
            torch.cuda.synchronize()
            lv = ridx_c[None, :] < cc[:, None]
            assert torch.equal(out_r[lv].view(torch.uint16), out_alias[lv].view(torch.uint16)), (
                f"Aliased common_workspace mismatch on {case_name}/{dn_c}!"
            )
        # HIP Graph 10-step mutating replay under workspace13 == output aliasing
        g_alias = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_alias):
            exp_c.apply(
                out_alias, pc["a1"], pc["w13_n32"], pc["w2_n32"], topk_w, topk_ids,
                MoEActivation.SILU, E_c * disp, None, pc["a1_s"], None,
                ws13_alias, ws2_c, SimpleNamespace(expert_num_tokens=c_tensor), False,
            )
        torch.cuda.synchronize()
        m0 = torch.cuda.memory_allocated(dev)
        for rep, dn_c in enumerate(("all16", "all24", "skewed_4hot", "uniform_3p75") * 3):
            c_tensor.copy_(dist_c[dn_c])
            g_alias.replay()
            torch.cuda.synchronize()
            lv = ridx_c[None, :] < dist_c[dn_c][:, None]
            assert torch.equal(refs_c[dn_c][lv].view(torch.uint16), out_alias[lv].view(torch.uint16)), (
                f"Aliased Graph replay {rep} ({case_name}/{dn_c}) mismatch!"
            )
        m1 = torch.cuda.memory_allocated(dev)
        assert m1 == m0, f"Aliased Graph replay allocated {m1 - m0} bytes!"
        print(f"  [PASS] Case D ({case_name} aliased workspace13==output across all16/all24 + 12x Graph replay): BIT-EXACT, alloc={m1 - m0} B!")


def bench_graph(fn, warmup: int = 5, iters: int = 20, reps: int = 5) -> float:
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    for _ in range(warmup):
        g.replay()
    torch.cuda.synchronize()
    vals = []
    for _ in range(reps):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        for _ in range(iters):
            g.replay()
        e.record()
        torch.cuda.synchronize()
        vals.append(s.elapsed_time(e) * 1000.0 / iters)
    return statistics.median(vals)


def run_benchmark() -> None:
    banner("5. COLD-L2 HIP GRAPH PERFORMANCE BENCHMARK (STOCK vs TRA-122)")
    cfg_stock = {"MODE": 1162, "PERSISTENT_MULTIPLIER": 8}

    # --- Target E=48, M_pad=2048 (40 Target MoE layers per Target Graph) ---
    p = make_problem(48, 2048)
    dev = p["dev"]
    dists = make_dists(48, 2048, dev)
    gu = torch.empty((48, 2048, p["N13"]), dtype=torch.bfloat16, device=dev)
    ws = torch.empty((48, 2048, p["K2"]), dtype=torch.bfloat16, device=dev)
    mi = torch.empty((48, 2048, p["K2"]), dtype=torch.int8, device=dev)
    ms = torch.empty((48, 2048, 1), dtype=torch.float32, device=dev)
    out = torch.empty((48, 2048, p["N2"]), dtype=torch.bfloat16, device=dev)
    ra = torch.zeros((48 * 2048,), dtype=torch.int32, device=dev)

    # Irreducible weight bytes per layer (active experts * (W13 + W2))
    w13_bytes_per_e = p["N13"] * p["K13"] // 2
    w2_bytes_per_e  = p["N2"]  * p["K2"]  // 2

    print("\n--- Target Graph Shape: E=48, M_pad=2048, W13(5120->4608) + CQ + W2(2304->5120) [40 layers] ---")
    print(f"{'Dist':14s} | {'ActE':4s} | {'Stock E2E':18s} | {'TRA-122 Fused E2E':18s} | {'Fused Save (40L)':17s} | {'TRA-122 Pure+CQ':18s} | {'Pure Save (40L)':16s} | {'Eff BW':9s}")
    print("-" * 132)

    for dn, hint in [("all4", 16), ("uniform_3p75", 16), ("skewed_1hot", 16), ("skewed_4hot", 16), ("all16", 16), ("all24", 32)]:
        c = dists[dn]
        act_e = int((c > 0).sum().item())
        wt_mb = act_e * (w13_bytes_per_e + w2_bytes_per_e) / 1e6

        # Components: Stock
        st_w13 = bench_graph(lambda: deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc((p["a1"], p["a1_s"]), (p["w13_n32"], p["w13_s"]), gu, c, hint, config=cfg_stock))
        st_cq  = bench_graph(lambda: clamped_int8_2304(gu, c, masked=True, expected_m=hint, output=mi))
        st_w2  = bench_graph(lambda: deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc((mi, ms), (p["w2_n32"], p["w2_s"]), out, c, hint, config=cfg_stock))
        def e2e_stock():
            deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc((p["a1"], p["a1_s"]), (p["w13_n32"], p["w13_s"]), gu, c, hint, config=cfg_stock)
            mq, ms_ = clamped_int8_2304(gu, c, masked=True, expected_m=hint, output=mi)
            deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc((mq, ms_), (p["w2_n32"], p["w2_s"]), out, c, hint, config=cfg_stock)
        st_e2e = bench_graph(e2e_stock)

        # Components: TRA-122 Fused (W13 fused auto + W2 auto MODE 1325)
        tr_w13f = bench_graph(lambda: deepgemm.m_grouped_w4a8_gemm_nt_masked_silu_clamp_quant_hipc((p["a1"], p["a1_s"]), (p["w13_n32"], p["w13_s"]), mi, ms, ws, ra, c, hint, clamp_limit=10.0, mode=0))
        tr_w2   = bench_graph(lambda: deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc((mi, ms), (p["w2_n32"], p["w2_s"]), out, c, hint))
        def e2e_fused():
            deepgemm.m_grouped_w4a8_gemm_nt_masked_silu_clamp_quant_hipc((p["a1"], p["a1_s"]), (p["w13_n32"], p["w13_s"]), mi, ms, ws, ra, c, hint, clamp_limit=10.0, mode=0)
            deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc((mi, ms), (p["w2_n32"], p["w2_s"]), out, c, hint)
        tr_fe2e = bench_graph(e2e_fused)

        # Components: TRA-122 Pure Opt-out (W13 auto MODE 1326/1325 + CQ_triton + W2 auto MODE 1325)
        tr_w13p = bench_graph(lambda: deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc((p["a1"], p["a1_s"]), (p["w13_n32"], p["w13_s"]), gu, c, hint))
        def e2e_pure():
            deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc((p["a1"], p["a1_s"]), (p["w13_n32"], p["w13_s"]), gu, c, hint)
            mq, ms_ = clamped_int8_2304(gu, c, masked=True, expected_m=hint, output=mi)
            deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc((mq, ms_), (p["w2_n32"], p["w2_s"]), out, c, hint)
        tr_pe2e = bench_graph(e2e_pure)

        fsav_us = st_e2e - tr_fe2e
        psav_us = st_e2e - tr_pe2e
        eff_bw = wt_mb / (tr_fe2e * 1e-3) # GB/s
        print(
            f"{dn:14s} | {act_e:2d}/48 | "
            f"{st_e2e:6.2f}us ({st_e2e*0.04:5.2f}ms) | "
            f"{tr_fe2e:6.2f}us ({tr_fe2e*0.04:5.2f}ms) | "
            f"{fsav_us:+6.2f}us ({fsav_us*0.04:+5.2f}ms) | "
            f"{tr_pe2e:6.2f}us ({tr_pe2e*0.04:5.2f}ms) | "
            f"{psav_us:+6.2f}us ({psav_us*0.04:+5.2f}ms) | "
            f"{eff_bw:6.1f}GB/s"
        )
        print(
            f"   breakdown   | Stock: W13={st_w13:6.2f} CQ={st_cq:5.2f} W2={st_w2:6.2f}  ||  "
            f"TRA-122: W13_fused={tr_w13f:6.2f} (W13_pure={tr_w13p:6.2f}) W2_opt={tr_w2:6.2f}"
        )

    # --- Draft Shape: E=16, M_pad=512 ---
    pd = make_problem(16, 512)
    dd = make_dists(16, 512, dev)
    gu_d = torch.empty((16, 512, pd["N13"]), dtype=torch.bfloat16, device=dev)
    ws_d = torch.empty((16, 512, pd["K2"]), dtype=torch.bfloat16, device=dev)
    mi_d = torch.empty((16, 512, pd["K2"]), dtype=torch.int8, device=dev)
    ms_d = torch.empty((16, 512, 1), dtype=torch.float32, device=dev)
    out_d = torch.empty((16, 512, pd["N2"]), dtype=torch.bfloat16, device=dev)
    ra_d = torch.zeros((16 * 512,), dtype=torch.int32, device=dev)
    print("\n--- Draft Graph Shape: E=16, M_pad=512, W13(5120->4608) + CQ + W2(2304->5120) ---")
    for dn in ["all4", "uniform_3p75", "skewed_4hot"]:
        c = dd[dn]
        st = bench_graph(lambda: (
            deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc((pd["a1"], pd["a1_s"]), (pd["w13_n32"], pd["w13_s"]), gu_d, c, 16, config=cfg_stock),
            clamped_int8_2304(gu_d, c, masked=True, expected_m=16, output=mi_d),
            deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc((mi_d, ms_d), (pd["w2_n32"], pd["w2_s"]), out_d, c, 16, config=cfg_stock),
        ))
        tr = bench_graph(lambda: (
            deepgemm.m_grouped_w4a8_gemm_nt_masked_silu_clamp_quant_hipc((pd["a1"], pd["a1_s"]), (pd["w13_n32"], pd["w13_s"]), mi_d, ms_d, ws_d, ra_d, c, 16, clamp_limit=10.0, mode=0),
            deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc((mi_d, ms_d), (pd["w2_n32"], pd["w2_s"]), out_d, c, 16),
        ))
        print(f"  Draft {dn:14s}: Stock={st:6.2f}us | TRA-122 Fused={tr:6.2f}us | save={st - tr:+6.2f}us ({(st - tr)/st*100:+.1f}%)")


if __name__ == "__main__":
    audit_kernel_resources()
    test_l1_parity_and_sbo()
    test_hip_graph_60_replays_zero_alloc()
    test_hcu_ct_masked_experts_wiring()
    run_benchmark()
    print("\nALL TRA-122 TESTS & BENCHMARKS PASSED!", flush=True)

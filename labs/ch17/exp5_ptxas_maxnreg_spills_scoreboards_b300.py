#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Chapter 17 · Experiment 5: `ptxas` Register-Pressure Sweep (`.maxnreg` vs `-maxrregcount`),
`.local` Spilling Cliff, `LDTM.x128` Contiguous-GPR Floor, and 128-Bit SM103 SASS Scoreboard Decoding.

Covers:
  1. Compare the CLI register limit with and without --override-directive-values.
  2. Verify that the assembler rejects an impossible cap on the original x128 PTX.
     Compare with Triton recompilation, which can split the load before assembly.
  3. Full `.maxnreg` sweep `{255, 128, 80, 64, 48, 32, 24}` (`20` warmups, `100` reps x `5` trials) on:
     - Workload A1: `_fused_add_rmsnorm_kernel` at `(M, D) = (4096, 4096)` BF16 (`128.02 MiB`, `.reqntid 128`)
     - Workload A2: `_fused_add_rmsnorm_kernel` at `(M, D) = (8192, 8192)` BF16 (`512.05 MiB`, `.reqntid 256`)
     - Workload B: `128 x 256 x 64` BF16 GEMM (`M = N = K = 4096`, `grid = 512`, `256` threads/CTA) across
       `maxnreg in {255, 168, 128, 80, 64, 48}`
  4. Bit-level SM103 SASS control-word (`word1[61:41]`) decoding and `SB0..SB5` producer-consumer hazard
     linting on the compiled B300 GEMM and RMSNorm cubins via `ch17_inspect_all.py`.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from ch17_inspect_all import (  # noqa: E402
    check,
    compute_b300_occupancy,
    lint_sass_scoreboards,
    parse_cuobjdump_sass,
    parse_nvdisasm_plr,
    parse_res_usage,
)

import torch

DUMP_ROOT = SCRIPT_DIR / "dumps" / "exp5"


def parse_ptxas_verbose(stderr_txt: str) -> Dict[str, int]:
    regs = stack = spill_st = spill_ld = barriers = 0
    m_reg = re.search(r"Used\s+(\d+)\s+registers", stderr_txt)
    if m_reg:
        regs = int(m_reg.group(1))
    m_bar = re.search(r"used\s+(\d+)\s+barriers", stderr_txt)
    if m_bar:
        barriers = int(m_bar.group(1))
    m_sp = re.search(
        r"(\d+)\s+bytes\s+stack\s+frame,\s*(\d+)\s+bytes\s+spill\s+stores,\s*(\d+)\s+bytes\s+spill\s+loads",
        stderr_txt,
    )
    if m_sp:
        stack, spill_st, spill_ld = int(m_sp.group(1)), int(m_sp.group(2)), int(m_sp.group(3))
    return {
        "regs": regs,
        "stack_bytes": stack,
        "spill_store_bytes": spill_st,
        "spill_load_bytes": spill_ld,
        "barriers": barriers,
    }


def bench_cuda_us(fn, warmup: int = 20, reps: int = 100, trials: int = 5) -> Tuple[float, float, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts: List[float] = []
    for _ in range(trials):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(reps):
            fn()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1000.0 / reps)
    ts.sort()
    return ts[len(ts) // 2], ts[0], ts[-1]


def run_offline_and_gpu(ncu_only: str | None = None) -> None:
    import triton
    import triton.language as tl
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, compile as triton_compile

    DUMP_ROOT.mkdir(parents=True, exist_ok=True)
    target = GPUTarget("cuda", 103, 32)

    @triton.jit
    def _fused_add_rmsnorm_kernel(X, R, W, Y, H, RSTD, D_v, eps_v, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        m = cols < D_v
        xv = tl.load(X + row * D_v + cols, mask=m, other=0.0).to(tl.float32)
        rv = tl.load(R + row * D_v + cols, mask=m, other=0.0).to(tl.float32)
        wv = tl.load(W + cols, mask=m, other=0.0).to(tl.float32)
        hb = (xv + rv).to(H.dtype.element_ty)
        hf = hb.to(tl.float32)
        rs = 1.0 / tl.sqrt(tl.sum(hf * hf, axis=0) / D_v + eps_v)
        yv = (hf * rs * wv).to(Y.dtype.element_ty)
        tl.store(H + row * D_v + cols, hb, mask=m)
        tl.store(Y + row * D_v + cols, yv, mask=m)
        tl.store(RSTD + row, rs)

    @triton.jit
    def matmul_ptr_epi(
        a_ptr, b_ptr, c_ptr, M_v, N_v, K_v, stride_am, stride_bk, stride_cm,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_pid_n = tl.cdiv(N_v, BLOCK_N)
        pid_m = pid // num_pid_n
        pid_n = pid % num_pid_n
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :]
        b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :]
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for _ in range(0, K_v, BLOCK_K):
            av = tl.load(a_ptrs)
            bv = tl.load(b_ptrs)
            acc = tl.dot(av, bv, acc)
            a_ptrs += BLOCK_K
            b_ptrs += BLOCK_K * stride_bk
        c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :]
        tl.store(c_ptrs, acc.to(tl.bfloat16))

    has_gpu = torch.cuda.is_available()

    if ncu_only is not None and has_gpu:
        # Modes: rmsnorm8k_mr80, rmsnorm8k_mr24, gemm_mr255, gemm_mr64
        torch.manual_seed(20261209)
        if ncu_only.startswith("rmsnorm8k_mr"):
            mr = int(ncu_only.split("mr")[1])
            M, D = 8192, 8192
            src = ASTSource(
                fn=_fused_add_rmsnorm_kernel,
                signature={"X": "*bf16", "R": "*bf16", "W": "*bf16", "Y": "*bf16", "H": "*bf16", "RSTD": "*fp32", "D_v": "i32", "eps_v": "fp32"},
                constexprs={"BLOCK": D},
                attrs={(i,): [["tt.divisibility", 16]] for i in range(7)},
            )
            cc = triton_compile(src, target=target, options={"num_warps": 8, "maxnreg": mr})
            x = torch.randn((M, D), device="cuda", dtype=torch.bfloat16)
            r = torch.randn((M, D), device="cuda", dtype=torch.bfloat16)
            w = torch.randn((D,), device="cuda", dtype=torch.bfloat16)
            y = torch.empty_like(x)
            h = torch.empty_like(x)
            s = torch.empty((M,), device="cuda", dtype=torch.float32)
            for _ in range(2):
                cc[(M, 1, 1)](x, r, w, y, h, s, D, 1e-6)
            torch.cuda.synchronize()
            torch.cuda.nvtx.range_push("ncu_target")
            cc[(M, 1, 1)](x, r, w, y, h, s, D, 1e-6)
            torch.cuda.synchronize()
            torch.cuda.nvtx.range_pop()
            return
        if ncu_only.startswith("gemm_mr"):
            mr = int(ncu_only.split("mr")[1])
            Mg = Ng = Kg = 4096
            src = ASTSource(
                fn=matmul_ptr_epi,
                signature={"a_ptr": "*bf16", "b_ptr": "*bf16", "c_ptr": "*bf16", "M_v": "i32", "N_v": "i32", "K_v": "i32", "stride_am": "i32", "stride_bk": "i32", "stride_cm": "i32"},
                constexprs={"BLOCK_M": 128, "BLOCK_N": 256, "BLOCK_K": 64},
                attrs={(i,): [["tt.divisibility", 16]] for i in range(9)},
            )
            cc = triton_compile(src, target=target, options={"num_warps": 8, "num_stages": 3, "maxnreg": mr})
            A = torch.randn((Mg, Kg), device="cuda", dtype=torch.bfloat16)
            B = torch.randn((Kg, Ng), device="cuda", dtype=torch.bfloat16)
            C = torch.empty((Mg, Ng), device="cuda", dtype=torch.bfloat16)
            grid_g = ((Mg // 128) * (Ng // 256), 1, 1)
            for _ in range(2):
                cc[grid_g](A, B, C, Mg, Ng, Kg, A.stride(0), B.stride(0), C.stride(0))
            torch.cuda.synchronize()
            torch.cuda.nvtx.range_push("ncu_target")
            cc[grid_g](A, B, C, Mg, Ng, Kg, A.stride(0), B.stride(0), C.stride(0))
            torch.cuda.synchronize()
            torch.cuda.nvtx.range_pop()
            return

    summary_json: Dict[str, object] = {"rmsnorm_sweeps": {}, "gemm_sweep": []}

    # =========================================================================
    # 1. Check directive precedence and the register requirement of the x128 load
    # =========================================================================
    print("================================================================================")
    print("1. PTXAS DIRECTIVE PRECEDENCE & LDTM.x128 CONTIGUOUS-REGISTER FLOOR")
    print("================================================================================")
    src_r4k = ASTSource(
        fn=_fused_add_rmsnorm_kernel,
        signature={"X": "*bf16", "R": "*bf16", "W": "*bf16", "Y": "*bf16", "H": "*bf16", "RSTD": "*fp32", "D_v": "i32", "eps_v": "fp32"},
        constexprs={"BLOCK": 4096},
        attrs={(i,): [["tt.divisibility", 16]] for i in range(7)},
    )
    cc_r4k_def = triton_compile(src_r4k, target=target, options={"num_warps": 4})
    p_r4k_ptx = DUMP_ROOT / "r4k_reqntid.ptx"
    p_r4k_ptx.write_text(cc_r4k_def.asm["ptx"])
    r_cli_ign = subprocess.run(
        ["ptxas", "--gpu-name=sm_103a", "-maxrregcount=32", "-v", str(p_r4k_ptx), "-o", str(DUMP_ROOT / "r4k_cli32.cubin")],
        capture_output=True,
        text=True,
        check=True,
    )
    info_ign = parse_ptxas_verbose(r_cli_ign.stderr)
    check(info_ign["regs"] > 32, f"Expected -maxrregcount=32 to be ignored under .reqntid, got {info_ign}")
    print(f"  [ptxas -maxrregcount=32 on .reqntid 128 PTX] -> Used {info_ign['regs']} registers (CLI cap silently ignored!)")

    override = subprocess.run(
        ["ptxas", "--gpu-name=sm_103a", "-maxrregcount=32", "--override-directive-values",
         "-v", str(p_r4k_ptx), "-o", str(DUMP_ROOT / "r4k_override32.cubin")],
        capture_output=True, text=True, check=True,
    )
    override_regs = parse_ptxas_verbose(override.stderr)["regs"]
    check(0 < override_regs <= 32, f"Register override failed: {override.stderr}")
    print(f"  [ptxas with --override-directive-values] Used {override_regs} registers")

    src_gemm = ASTSource(
        fn=matmul_ptr_epi,
        signature={"a_ptr": "*bf16", "b_ptr": "*bf16", "c_ptr": "*bf16", "M_v": "i32", "N_v": "i32", "K_v": "i32", "stride_am": "i32", "stride_bk": "i32", "stride_cm": "i32"},
        constexprs={"BLOCK_M": 128, "BLOCK_N": 256, "BLOCK_K": 64},
        attrs={(i,): [["tt.divisibility", 16]] for i in range(9)},
    )
    cc_g_def = triton_compile(src_gemm, target=target, options={"num_warps": 8, "num_stages": 3})
    original = cc_g_def.asm["ptx"]
    check("tcgen05.ld.sync.aligned.32x32b.x128" in original, "Expected a monolithic TMEM load")
    # Triton emits either the one-dimensional form or the explicit y,z dimensions.
    patched, edits = re.subn(
        r"(?m)^[ \t]*\.reqntid[ \t]+256(?:[ \t]*,[ \t]*1[ \t]*,[ \t]*1)?[ \t]*$",
        r"\g<0>\n.maxnreg 64", original,
    )
    check(edits == 1 and patched.count(".maxnreg") == 1, "Expected one PTX register cap")
    p_x128_ptx = DUMP_ROOT / "gemm_x128_patched_maxnreg64.ptx"
    p_x128_ptx.write_text(patched)
    rejected = subprocess.run(
        ["ptxas", "--gpu-name=sm_103a", "-v", str(p_x128_ptx), "-o", str(DUMP_ROOT / "gemm_x128_probe.cubin")],
        capture_output=True, text=True,
    )
    check(rejected.returncode != 0 and "Insufficient registers" in rejected.stderr,
          f"Expected an insufficient-register diagnostic, got {rejected.stderr}")
    print("  [Expected rejection for x128 with .maxnreg 64]", rejected.stderr.splitlines()[0])

    # =========================================================================
    # 2. Sweep `.maxnreg` on Fused Add + RMSNorm (4096x4096 & 8192x8192)
    # =========================================================================
    maxnreg_list = [255, 128, 80, 64, 48, 32, 24]
    for (M, D, nw) in [(4096, 4096, 4), (8192, 8192, 8)]:
        traffic_b = 4 * M * D * 2 + D * 2 + M * 4
        print("\n================================================================================")
        print(f"2. MAXNREG SWEEP — Fused Add + RMSNorm ({M}x{D} BF16, {traffic_b / (1024**2):.2f} MiB, .reqntid {nw * 32})")
        print("================================================================================")
        src_r = ASTSource(
            fn=_fused_add_rmsnorm_kernel,
            signature={"X": "*bf16", "R": "*bf16", "W": "*bf16", "Y": "*bf16", "H": "*bf16", "RSTD": "*fp32", "D_v": "i32", "eps_v": "fp32"},
            constexprs={"BLOCK": D},
            attrs={(i,): [["tt.divisibility", 16]] for i in range(7)},
        )
        if has_gpu:
            torch.manual_seed(20261209)
            x = torch.randn((M, D), device="cuda", dtype=torch.bfloat16)
            r = torch.randn((M, D), device="cuda", dtype=torch.bfloat16)
            w = torch.randn((D,), device="cuda", dtype=torch.bfloat16)
            y = torch.empty_like(x)
            h = torch.empty_like(x)
            s = torch.empty((M,), device="cuda", dtype=torch.float32)

            h_ref = x + r
            s_ref = torch.rsqrt(h_ref.double().square().mean(1) + 1e-6).float()
            y_ref = (h_ref.float() * s_ref[:, None] * w.float()).bfloat16()

        rows_out = []
        for mr in maxnreg_list:
            cc = triton_compile(src_r, target=target, options={"num_warps": nw, "maxnreg": mr})
            ptx_p = DUMP_ROOT / f"rmsnorm_{D}_mr{mr}.ptx"
            cub_p = DUMP_ROOT / f"rmsnorm_{D}_mr{mr}.cubin"
            ptx_p.write_text(cc.asm["ptx"])
            rv = subprocess.run(["ptxas", "--gpu-name=sm_103a", "-v", str(ptx_p), "-o", str(cub_p)], capture_output=True, text=True, check=True)
            pinfo = parse_ptxas_verbose(rv.stderr)
            sass_txt = subprocess.check_output(["cuobjdump", "-sass", str(cub_p)], text=True)
            stl_cnt = sass_txt.count("STL")
            ldl_cnt = sass_txt.count("LDL")
            occ = compute_b300_occupancy(pinfo["regs"], nw * 32, cc.metadata.shared)

            med_us = bw_gbs = 0.0
            if has_gpu:
                y.fill_(float("nan"))
                h.fill_(float("nan"))
                s.fill_(float("nan"))
                cc[(M, 1, 1)](x, r, w, y, h, s, D, 1e-6)
                check(torch.equal(h, h_ref), f"D={D}, maxnreg={mr}: residual mismatch")
                torch.testing.assert_close(s, s_ref, rtol=2e-6, atol=1e-7)
                torch.testing.assert_close(y, y_ref, rtol=0.008, atol=0)
                med_us, _, _ = bench_cuda_us(lambda: cc[(M, 1, 1)](x, r, w, y, h, s, D, 1e-6), warmup=20, reps=100, trials=5)
                bw_gbs = traffic_b / (med_us * 1e-6) / 1e9
            row = {
                "maxnreg": mr,
                "phys_regs": pinfo["regs"],
                "alloc_regs": occ["alloc_regs_per_thread"],
                "ctas_per_sm": occ["ctas_per_sm"],
                "occupancy_pct": occ["occupancy_pct"],
                "stack_bytes": pinfo["stack_bytes"],
                "spill_stores_b": pinfo["spill_store_bytes"],
                "spill_loads_b": pinfo["spill_load_bytes"],
                "stl_insts": stl_cnt,
                "ldl_insts": ldl_cnt,
                "median_us": med_us,
                "bw_gbs": bw_gbs,
            }
            rows_out.append(row)
            print(
                f"  maxnreg={mr:3d} -> REG={pinfo['regs']:2d} (alloc {occ['alloc_regs_per_thread']:2d}) | "
                f"occ={occ['occupancy_pct']:5.1f}% ({occ['ctas_per_sm']:2d} CTAs/SM) | "
                f"STACK={pinfo['stack_bytes']:3d} B spill_st/ld={pinfo['spill_store_bytes']:3d}/{pinfo['spill_load_bytes']:3d} B "
                f"(STL={stl_cnt:3d} LDL={ldl_cnt:3d}) | med={med_us:7.2f} us | BW={bw_gbs:6.1f} GB/s"
            )
        summary_json["rmsnorm_sweeps"][f"{M}x{D}"] = rows_out

    # =========================================================================
    # 3. Sweep `.maxnreg` on 128x256x64 Tiled BF16 GEMM (M=N=K=4096)
    # =========================================================================
    print("\n================================================================================")
    print("3. MAXNREG SWEEP — 4096^3 BF16 GEMM (128x256x64, .reqntid 256, Triton auto TMEM chunking)")
    print("================================================================================")
    Mg = Ng = Kg = 4096
    flops_g = 2.0 * Mg * Ng * Kg
    if has_gpu:
        torch.manual_seed(20261209)
        A = torch.randn((Mg, Kg), device="cuda", dtype=torch.bfloat16)
        B = torch.randn((Kg, Ng), device="cuda", dtype=torch.bfloat16)
        C = torch.empty((Mg, Ng), device="cuda", dtype=torch.bfloat16)
        grid_g = ((Mg // 128) * (Ng // 256), 1, 1)

        C_ref = A.float() @ B.float()

    gemm_rows = []
    for mr in [255, 168, 128, 80, 64, 48]:
        cc_g = triton_compile(src_gemm, target=target, options={"num_warps": 8, "num_stages": 3, "maxnreg": mr})
        ptx_p = DUMP_ROOT / f"gemm_mr{mr}.ptx"
        cub_p = DUMP_ROOT / f"gemm_mr{mr}.cubin"
        ptx_p.write_text(cc_g.asm["ptx"])
        rv = subprocess.run(["ptxas", "--gpu-name=sm_103a", "-v", str(ptx_p), "-o", str(cub_p)], capture_output=True, text=True, check=True)
        pinfo = parse_ptxas_verbose(rv.stderr)
        sass_txt = subprocess.check_output(["cuobjdump", "-sass", str(cub_p)], text=True)
        cub_p.with_suffix(".sass").write_text(sass_txt)
        if mr == 255:
            plr_txt = subprocess.check_output(["nvdisasm", "-plr", "-lrm", "count", str(cub_p)], text=True)
            cub_p.with_suffix(".plr.txt").write_text(plr_txt)
        stl_cnt = sass_txt.count("STL")
        ldl_cnt = sass_txt.count("LDL")
        x128_cnt = cc_g.asm["ptx"].count("tcgen05.ld.sync.aligned.32x32b.x128")
        x64_cnt = cc_g.asm["ptx"].count("tcgen05.ld.sync.aligned.32x32b.x64")
        x32_cnt = cc_g.asm["ptx"].count("tcgen05.ld.sync.aligned.32x32b.x32")
        x16_cnt = cc_g.asm["ptx"].count("tcgen05.ld.sync.aligned.32x32b.x16")
        occ_g = compute_b300_occupancy(pinfo["regs"], 256, cc_g.metadata.shared, cc_g.metadata.tmem_size)
        med_us = tflops = 0.0
        if has_gpu:
            C.fill_(float("nan"))
            cc_g[grid_g](A, B, C, Mg, Ng, Kg, A.stride(0), B.stride(0), C.stride(0))
            torch.testing.assert_close(C.float(), C_ref, rtol=0.004, atol=0.002)
            med_us, _, _ = bench_cuda_us(
                lambda: cc_g[grid_g](A, B, C, Mg, Ng, Kg, A.stride(0), B.stride(0), C.stride(0)),
                warmup=20,
                reps=50,
                trials=5,
            )
            tflops = flops_g / (med_us * 1e-6) / 1e12
        row_g = {
            "maxnreg": mr,
            "phys_regs": pinfo["regs"],
            "alloc_regs": occ_g["alloc_regs_per_thread"],
            "ctas_per_sm": occ_g["ctas_per_sm"],
            "occupancy_pct": occ_g["occupancy_pct"],
            "stack_bytes": pinfo["stack_bytes"],
            "spill_stores_b": pinfo["spill_store_bytes"],
            "spill_loads_b": pinfo["spill_load_bytes"],
            "stl_insts": stl_cnt,
            "ldl_insts": ldl_cnt,
            "ldtm_x128": x128_cnt,
            "ldtm_x64": x64_cnt,
            "ldtm_x32": x32_cnt,
            "ldtm_x16": x16_cnt,
            "median_us": med_us,
            "tflops": tflops,
        }
        gemm_rows.append(row_g)
        print(
            f"  maxnreg={mr:3d} -> REG={pinfo['regs']:3d} | occ={occ_g['occupancy_pct']:4.1f}% ({occ_g['ctas_per_sm']} CTA/SM) | "
            f"STACK={pinfo['stack_bytes']:3d} B (STL={stl_cnt:3d} LDL={ldl_cnt:3d}) | "
            f"tcgen05.ld(x128={x128_cnt},x64={x64_cnt},x32={x32_cnt},x16={x16_cnt}) | med={med_us:7.2f} us | {tflops:6.1f} TFLOP/s"
        )
    summary_json["gemm_sweep"] = gemm_rows
    (DUMP_ROOT / "exp5_sweep_summary.json").write_text(json.dumps(summary_json, indent=2))

    # =========================================================================
    # 4. 128-Bit SM103 SASS Control-Word Decoding & Scoreboard Hazard Table
    # =========================================================================
    print("\n================================================================================")
    print("4. 128-BIT SM103 SASS SCOREBOARD TABLE (gemm_mr255.cubin)")
    print("================================================================================")
    sass_gemm_255 = (DUMP_ROOT / "gemm_mr255.sass").read_text()
    insts = parse_cuobjdump_sass(sass_gemm_255)
    check(len(insts) > 50, f"Expected >50 SASS instructions, got {len(insts)}")
    lint_res = lint_sass_scoreboards(insts)
    print(f"Total decoded 128-bit SASS instructions: {len(insts)}")
    print(f"Candidate producer->consumer matches in disassembly order: {len(lint_res['resolved_events'])}")
    shown = 0
    for ins in insts:
        c = ins["ctrl"]
        if any(k in ins["mnemonic"] for k in ("S2R", "IABS", "LDG", "STS", "LDSM", "LDTM", "UTCHMMA", "LOP3", "ISETP")) and (
            c.wrtdb < 6 or c.watdb != 0 or c.reuse != 0
        ):
            print(
                f"  {ins['pc_hex']} {ins['asm'][:46]:46s} | w1=0x{ins['w1']:016x} | "
                f"stall={c.stall:2d} yield={str(c.yield_hint):5s} wrt={c.write_barrier_str:4s} "
                f"rd={c.read_barrier_str:4s} wait={','.join(c.wait_barriers) or '-':14s} "
                f"reuse={','.join(c.reuse_operands) or '-'}"
            )
            shown += 1
            if shown >= 14:
                break


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ncu-only", default=None)
    args = ap.parse_args()
    print(f"python: {sys.executable}")
    if not (shutil.which("ptxas") and shutil.which("cuobjdump")):
        if torch.cuda.is_available():
            raise RuntimeError("GPU runs need ptxas and cuobjdump on PATH")
        print("SKIP: missing ptxas or cuobjdump")
        return
    run_offline_and_gpu(ncu_only=args.ncu_only)
    if not torch.cuda.is_available():
        print("Offline checks passed. GPU checks skipped.")
    elif args.ncu_only:
        print("Profiling launch complete.")
    else:
        print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()

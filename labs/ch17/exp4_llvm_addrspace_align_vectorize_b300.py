#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Chapter 17 · Experiment 4: LLVM NVPTX `addrspacecast` Hazard & Alignment Vectorization (`align 4` vs `align 16`).

Part A — Generic Pointer (`addrspacecast` to `addrspace(0)`) vs Disjoint `addrspace(1)` + `addrspace(3)`:
  - Compiles two LLVM IR kernels via standalone `opt -O3` + `llc -march=nvptx64 -mcpu=sm_103a` (and verifies
    Triton's embedded `triton._C.libtriton.llvm` `translate_to_asm` after `llvm.init_targets()`):
    Both kernels use disjoint global buffers and one scratch word per global thread.
    kern_generic selects between two address spaces at run time. kern_disjoint uses
    a global destination. Inspect the shared load and scratch stores in the 32-step
    inner loop. Pass sink_off=0 for global scratch or 256 for a separate shared tile.

Part B — Alignment Proofs & Load/Store Vectorization on a 256.0 MiB (`67,108,864` FP32 = `512.0 MiB` traffic) Buffer:
  - LLVM IR `<4 x float>` load/store with `align 16` (`LDG.E.128` + `STG.E.128`) vs `align 4` (scalarized `4x LDG.E` + `4x STG.E`)
  - Triton BF16 copy/scale with `tt.divisibility = 16` (`sizePerThread = [8]`, `LDG.E.128`) vs `tt.divisibility = 1`
    (`sizePerThread = [1]`, scalar `LDG.E.U16`).
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from ch17_inspect_all import check, parse_res_usage  # noqa: E402

import torch

DUMP_ROOT = SCRIPT_DIR / "dumps" / "exp4"

LLVM_ADDRSPACE_MODULE = """\
target datalayout = "e-p3:32:32-p4:32:32-p5:32:32-p6:32:32-p7:32:32-i64:64-i128:128-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

@smem_tile = internal addrspace(3) global [4096 x float] undef, align 16

define ptx_kernel void @kern_generic(
    ptr addrspace(1) noalias %g_in,
    ptr addrspace(1) noalias %g_scratch,
    ptr addrspace(1) noalias %g_out,
    i32 %sink_off,
    i32 %n_vec4) #0 {
entry:
  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %bid = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %bdim = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %gdim = call i32 @llvm.nvvm.read.ptx.sreg.nctaid.x()
  %s_coeff_ptr = getelementptr inbounds [4096 x float], ptr addrspace(3) @smem_tile, i32 0, i32 %tid
  %s_sink_idx = add i32 %tid, %sink_off
  %s_sink_ptr = getelementptr inbounds [4096 x float], ptr addrspace(3) @smem_tile, i32 0, i32 %s_sink_idx
  store float 1.250000e+00, ptr addrspace(3) %s_coeff_ptr, align 4
  call void @llvm.nvvm.barrier0()

  %cond = icmp sgt i32 %sink_off, 0
  %s_gen = addrspacecast ptr addrspace(3) %s_sink_ptr to ptr
  %boff = mul i32 %bid, %bdim
  %gtid = add i32 %boff, %tid
  %g_scr_ptr = getelementptr inbounds float, ptr addrspace(1) %g_scratch, i32 %gtid
  %g_gen = addrspacecast ptr addrspace(1) %g_scr_ptr to ptr
  %dst_gen = select i1 %cond, ptr %s_gen, ptr %g_gen
  %step = mul i32 %gdim, %bdim
  %cmp0 = icmp slt i32 %gtid, %n_vec4
  br i1 %cmp0, label %loop, label %exit

loop:
  %idx = phi i32 [ %gtid, %entry ], [ %next, %after_inner ]
  %idx64 = sext i32 %idx to i64
  %pin = getelementptr inbounds <4 x float>, ptr addrspace(1) %g_in, i64 %idx64
  %v = load <4 x float>, ptr addrspace(1) %pin, align 16
  %acc0 = extractelement <4 x float> %v, i32 0
  br label %inner

inner:
  %it = phi i32 [ 0, %loop ], [ %it_next, %inner ]
  %acc = phi float [ %acc0, %loop ], [ %acc_next, %inner ]
  %coeff = load float, ptr addrspace(3) %s_coeff_ptr, align 4
  %acc_next = call float @llvm.fma.f32(float %acc, float %coeff, float 1.250000e-01)
  store float %acc_next, ptr %dst_gen, align 4
  %it_next = add nuw nsw i32 %it, 1
  %ic = icmp slt i32 %it_next, 32
  br i1 %ic, label %inner, label %after_inner

after_inner:
  %vo0 = insertelement <4 x float> %v, float %acc_next, i32 0
  %pout = getelementptr inbounds <4 x float>, ptr addrspace(1) %g_out, i64 %idx64
  store <4 x float> %vo0, ptr addrspace(1) %pout, align 16
  %next = add nsw i32 %idx, %step
  %cmp = icmp slt i32 %next, %n_vec4
  br i1 %cmp, label %loop, label %exit

exit:
  ret void
}

define ptx_kernel void @kern_disjoint(
    ptr addrspace(1) noalias %g_in,
    ptr addrspace(1) noalias %g_scratch,
    ptr addrspace(1) noalias %g_out,
    i32 %sink_off,
    i32 %n_vec4) #0 {
entry:
  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %bid = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %bdim = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %gdim = call i32 @llvm.nvvm.read.ptx.sreg.nctaid.x()
  %s_coeff_ptr = getelementptr inbounds [4096 x float], ptr addrspace(3) @smem_tile, i32 0, i32 %tid
  store float 1.250000e+00, ptr addrspace(3) %s_coeff_ptr, align 4
  call void @llvm.nvvm.barrier0()

  %boff = mul i32 %bid, %bdim
  %gtid = add i32 %boff, %tid
  %g_scr_ptr = getelementptr inbounds float, ptr addrspace(1) %g_scratch, i32 %gtid
  %step = mul i32 %gdim, %bdim
  %cmp0 = icmp slt i32 %gtid, %n_vec4
  br i1 %cmp0, label %loop, label %exit

loop:
  %idx = phi i32 [ %gtid, %entry ], [ %next, %after_inner ]
  %idx64 = sext i32 %idx to i64
  %pin = getelementptr inbounds <4 x float>, ptr addrspace(1) %g_in, i64 %idx64
  %v = load <4 x float>, ptr addrspace(1) %pin, align 16
  %acc0 = extractelement <4 x float> %v, i32 0
  br label %inner

inner:
  %it = phi i32 [ 0, %loop ], [ %it_next, %inner ]
  %acc = phi float [ %acc0, %loop ], [ %acc_next, %inner ]
  %coeff_d = load float, ptr addrspace(3) %s_coeff_ptr, align 4
  %acc_next = call float @llvm.fma.f32(float %acc, float %coeff_d, float 1.250000e-01)
  store float %acc_next, ptr addrspace(1) %g_scr_ptr, align 4
  %it_next = add nuw nsw i32 %it, 1
  %ic = icmp slt i32 %it_next, 32
  br i1 %ic, label %inner, label %after_inner

after_inner:
  %vo0 = insertelement <4 x float> %v, float %acc_next, i32 0
  %pout = getelementptr inbounds <4 x float>, ptr addrspace(1) %g_out, i64 %idx64
  store <4 x float> %vo0, ptr addrspace(1) %pout, align 16
  %next = add nsw i32 %idx, %step
  %cmp = icmp slt i32 %next, %n_vec4
  br i1 %cmp, label %loop, label %exit

exit:
  ret void
}

declare float @llvm.fma.f32(float, float, float)
declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.nctaid.x()
declare void @llvm.nvvm.barrier0()
attributes #0 = { "nvvm.maxntid"="256,1,1" }
"""

LLVM_ALIGN_TEMPLATE = """\
target datalayout = "e-p3:32:32-p4:32:32-p5:32:32-p6:32:32-p7:32:32-i64:64-i128:128-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define ptx_kernel void @kern_align{align}(ptr addrspace(1) noalias %in, ptr addrspace(1) noalias %out, i32 %n_vec4) #0 {{
entry:
  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %bid = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %bdim = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %gdim = call i32 @llvm.nvvm.read.ptx.sreg.nctaid.x()
  %boff = mul i32 %bid, %bdim
  %gtid = add i32 %boff, %tid
  %step = mul i32 %gdim, %bdim
  %cmp0 = icmp slt i32 %gtid, %n_vec4
  br i1 %cmp0, label %loop, label %exit

loop:
  %idx = phi i32 [ %gtid, %entry ], [ %next, %loop ]
  %idx64 = sext i32 %idx to i64
  %pin = getelementptr inbounds <4 x float>, ptr addrspace(1) %in, i64 %idx64
  %v = load <4 x float>, ptr addrspace(1) %pin, align {align}
  %vs = fmul <4 x float> %v, <float 1.125000e+00, float 1.125000e+00, float 1.125000e+00, float 1.125000e+00>
  %pout = getelementptr inbounds <4 x float>, ptr addrspace(1) %out, i64 %idx64
  store <4 x float> %vs, ptr addrspace(1) %pout, align {align}
  %next = add nsw i32 %idx, %step
  %cmp = icmp slt i32 %next, %n_vec4
  br i1 %cmp, label %loop, label %exit

exit:
  ret void
}}

declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.nctaid.x()
attributes #0 = {{ "nvvm.maxntid"="256,1,1" }}
"""


def compile_offline_llvm_artifacts() -> Dict[str, Path]:
    DUMP_ROOT.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}

    # 1. Address-space module
    p_as_ll = DUMP_ROOT / "addrspace.ll"
    p_as_o3 = DUMP_ROOT / "addrspace_O3.ll"
    p_as_ptx = DUMP_ROOT / "addrspace_O3.ptx"
    p_as_cubin = DUMP_ROOT / "addrspace_O3.cubin"
    p_as_sass = DUMP_ROOT / "addrspace_O3.sass"
    p_as_ll.write_text(LLVM_ADDRSPACE_MODULE)

    o3_txt = subprocess.check_output(["opt", "-O3", "-S", str(p_as_ll)], text=True)
    p_as_o3.write_text(o3_txt)
    ptx_txt = subprocess.check_output(["llc", "-march=nvptx64", "-mcpu=sm_103a", "-O3", str(p_as_o3), "-o", "-"], text=True)
    p_as_ptx.write_text(ptx_txt)

    # Also verify Triton's embedded LLVM NVPTX translator (with llvm.init_targets())
    from triton._C.libtriton import llvm as triton_llvm
    triton_llvm.init_targets()
    ptx_via_triton = triton_llvm.translate_to_asm(o3_txt, "nvptx64-nvidia-cuda", "sm_103a", "+ptx88", [], False, False)
    check(".target sm_103a" in ptx_via_triton, "Triton embedded llvm.translate_to_asm failed to emit .target sm_103a")

    subprocess.check_call(["ptxas", "--gpu-name=sm_103a", "-O3", str(p_as_ptx), "-o", str(p_as_cubin)])
    sass_as = subprocess.check_output(["cuobjdump", "-sass", str(p_as_cubin)], text=True)
    p_as_sass.write_text(sass_as)
    paths["addrspace_cubin"] = p_as_cubin

    print("================================================================================")
    print("PART A (Offline IR/SASS): Generic addrspace(0) vs Disjoint addrspace(1)+addrspace(3)")
    print("================================================================================")
    # Split SASS by function
    parts_sass = sass_as.split("Function :")
    for sec in parts_sass[1:]:
        fn_name = sec.splitlines()[0].strip()
        lds_cnt = sec.count("LDS")
        ste_cnt = sec.count("ST.E ")
        stge_cnt = sec.count("STG.E ")
        sts_cnt = sec.count("STS ")
        print(f"  [{fn_name:14s}] LDS={lds_cnt:2d} ST.E(generic)={ste_cnt:2d} STG.E={stge_cnt:2d} STS={sts_cnt:2d}")
    print(f"  PTX cvta.shared.u64 count: {ptx_txt.count('cvta.shared.u64')}, cvta.global.u64 count: {ptx_txt.count('cvta.global.u64')}")

    # 2. Alignment vectorization modules (align 16 vs align 4)
    print("\n================================================================================")
    print("PART B (Offline IR/SASS): <4 x float> with align 16 vs align 4")
    print("================================================================================")
    for align in (16, 4):
        p_ll = DUMP_ROOT / f"vec_align{align}.ll"
        p_o3 = DUMP_ROOT / f"vec_align{align}_O3.ll"
        p_ptx = DUMP_ROOT / f"vec_align{align}.ptx"
        p_cubin = DUMP_ROOT / f"vec_align{align}.cubin"
        p_sass = DUMP_ROOT / f"vec_align{align}.sass"
        p_ll.write_text(LLVM_ALIGN_TEMPLATE.format(align=align))
        o3_a = subprocess.check_output(["opt", "-O3", "-S", str(p_ll)], text=True)
        p_o3.write_text(o3_a)
        ptx_a = subprocess.check_output(["llc", "-march=nvptx64", "-mcpu=sm_103a", "-O3", str(p_o3), "-o", "-"], text=True)
        p_ptx.write_text(ptx_a)
        subprocess.check_call(["ptxas", "--gpu-name=sm_103a", "-O3", str(p_ptx), "-o", str(p_cubin)])
        sass_a = subprocess.check_output(["cuobjdump", "-sass", str(p_cubin)], text=True)
        p_sass.write_text(sass_a)
        res_a = parse_res_usage(subprocess.check_output(["cuobjdump", "-res-usage", str(p_cubin)], text=True))[0]
        paths[f"align{align}_cubin"] = p_cubin
        print(
            f"  [align {align:2d}] REG={res_a.get('REG', 0):2d} | "
            f"LDG.E.128={sass_a.count('LDG.E.128')} LDG.E.CONSTANT(scalar)={sass_a.count('LDG.E.CONSTANT')} "
            f"STG.E.128={sass_a.count('STG.E.128')} STG.E(scalar)={sass_a.count('STG.E ')}"
        )
    return paths


def run_b300_benchmarks(paths: Dict[str, Path], ncu_only: str | None = None) -> None:
    from cuda.core import Device, LaunchConfig, ObjectCode, launch
    import triton
    import triton.language as tl
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, compile as triton_compile

    dev = Device(0)
    dev.set_current()

    class TorchStreamWrap:
        def __init__(self, st):
            self.st = st

        def __cuda_stream__(self):
            return (0, self.st.cuda_stream)

    stream = dev.create_stream(TorchStreamWrap(torch.cuda.current_stream()))
    torch.manual_seed(20261209)

    # 256.0 MiB FP32 input (`67,108,864` floats = `16,777,216` vec4)
    n_elems = 67_108_864
    n_vec4 = n_elems // 4
    traffic_bytes = 2 * n_elems * 4  # 536,870,912 B (512.0 MiB)
    x = torch.randn((n_elems,), device="cuda", dtype=torch.float32)
    y = torch.empty_like(x)
    grid, threads = 148 * 8, 256
    scratch = torch.zeros((grid * threads,), device="cuda", dtype=torch.float32)
    cfg = LaunchConfig(grid=grid, block=threads)

    obj_as = ObjectCode.from_cubin(paths["addrspace_cubin"].read_bytes())
    obj_a16 = ObjectCode.from_cubin(paths["align16_cubin"].read_bytes())
    obj_a4 = ObjectCode.from_cubin(paths["align4_cubin"].read_bytes())

    if ncu_only is not None:
        mapping = {
            "generic": (obj_as.get_kernel("kern_generic"), (x.data_ptr(), scratch.data_ptr(), y.data_ptr(), np.int32(0), np.int32(n_vec4))),
            "disjoint": (obj_as.get_kernel("kern_disjoint"), (x.data_ptr(), scratch.data_ptr(), y.data_ptr(), np.int32(0), np.int32(n_vec4))),
            "align16": (obj_a16.get_kernel("kern_align16"), (x.data_ptr(), y.data_ptr(), np.int32(n_vec4))),
            "align4": (obj_a4.get_kernel("kern_align4"), (x.data_ptr(), y.data_ptr(), np.int32(n_vec4))),
        }
        kern, kargs = mapping[ncu_only]
        for _ in range(3):
            launch(stream, cfg, kern, *kargs)
        stream.sync()
        torch.cuda.nvtx.range_push("ncu_target")
        launch(stream, cfg, kern, *kargs)
        stream.sync()
        torch.cuda.nvtx.range_pop()
        return

    def bench_cubin(kern, *kargs) -> Tuple[float, float, float]:
        for _ in range(15):
            launch(stream, cfg, kern, *kargs)
        stream.sync()
        ts: List[float] = []
        for _ in range(5):
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(40):
                launch(stream, cfg, kern, *kargs)
            e1.record()
            torch.cuda.synchronize()
            ts.append(e0.elapsed_time(e1) * 1000.0 / 40.0)
        ts.sort()
        return ts[2], ts[0], ts[-1]

    print("\n================================================================================")
    print("B300 EXECUTION — PART A: addrspacecast Generic vs Disjoint addrspace(1)+(3)")
    print("================================================================================")
    y_gen = torch.empty_like(x)
    y_dis = torch.empty_like(x)
    k_gen = obj_as.get_kernel("kern_generic")
    k_dis = obj_as.get_kernel("kern_disjoint")
    # Only the first component of each float4 is transformed. Round once per FMA.
    expected = x.clone()
    acc = expected[::4]
    for _ in range(32):
        acc.copy_((acc.double() * 1.25 + 0.125).float())
    # Each thread's last grid-stride iteration determines its scratch word.
    tid = torch.arange(scratch.numel(), device=x.device)
    last_idx = tid + ((n_vec4 - 1 - tid) // scratch.numel()) * scratch.numel()
    last = acc[last_idx]
    for kernel, dst, offset in ((k_gen, y_gen, 256), (k_gen, y_gen, 0), (k_dis, y_dis, 0)):
        scratch.fill_(float("nan"))
        dst.fill_(float("nan"))
        launch(stream, cfg, kernel, x.data_ptr(), scratch.data_ptr(), dst.data_ptr(),
               np.int32(offset), np.int32(n_vec4))
        stream.sync()
        check(torch.equal(dst, expected), f"Incorrect float4 output, sink_off={offset}")
        if offset == 0:
            check(torch.equal(scratch, last), "Incorrect final global scratch values")
        else:
            check(torch.isnan(scratch).all().item(), "Shared sink modified global scratch")
    print("PASS: all float4 outputs and scratch checks for global and shared sinks")

    med_g, mn_g, mx_g = bench_cubin(k_gen, x.data_ptr(), scratch.data_ptr(), y_gen.data_ptr(), np.int32(0), np.int32(n_vec4))
    med_d, mn_d, mx_d = bench_cubin(k_dis, x.data_ptr(), scratch.data_ptr(), y_dis.data_ptr(), np.int32(0), np.int32(n_vec4))
    print(f"[kern_generic  (addrspacecast)] med={med_g:7.2f} us [{mn_g:7.2f}..{mx_g:7.2f}] | eff_BW={traffic_bytes / (med_g * 1e-6) / 1e9:6.1f} GB/s")
    print(f"[kern_disjoint (static spaces)] med={med_d:7.2f} us [{mn_d:7.2f}..{mx_d:7.2f}] | eff_BW={traffic_bytes / (med_d * 1e-6) / 1e9:6.1f} GB/s | speedup={med_g / med_d:.2f}x")

    print("\n================================================================================")
    print("B300 EXECUTION — PART B: LLVM align 16 vs align 4 & Triton divisibility 16 vs 1")
    print("================================================================================")
    y_ref = x * 1.125
    for align, obj in [(16, obj_a16), (4, obj_a4)]:
        kern = obj.get_kernel(f"kern_align{align}")
        y.zero_()
        launch(stream, cfg, kern, x.data_ptr(), y.data_ptr(), np.int32(n_vec4))
        stream.sync()
        err = (y - y_ref).abs().max().item()
        check(err == 0.0, f"align {align} parity err={err}")
        med, mn, mx = bench_cubin(kern, x.data_ptr(), y.data_ptr(), np.int32(n_vec4))
        print(f"[LLVM <4xfloat> align {align:2d}] med={med:7.2f} us [{mn:7.2f}..{mx:7.2f}] | BW={traffic_bytes / (med * 1e-6) / 1e9:6.1f} GB/s")

    # Triton tt.divisibility = 16 vs 1 on 256.0 MiB BF16 (134,217,728 elements -> 512.0 MiB total traffic)
    @triton.jit
    def triton_scale_bf16(in_ptr, out_ptr, n_el, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < n_el
        v = tl.load(in_ptr + offs, mask=m).to(tl.float32) * 1.125
        tl.store(out_ptr + offs, v.to(tl.bfloat16), mask=m)

    n_bf16 = 134_217_728  # 256.0 MiB in + 256.0 MiB out = 512.0 MiB
    xb = torch.randn((n_bf16,), device="cuda", dtype=torch.bfloat16)
    yb = torch.empty_like(xb)
    target = GPUTarget("cuda", 103, 32)
    grid_tri = (n_bf16 // 1024, 1, 1)
    for div in (16, 1):
        attrs = {(0,): [["tt.divisibility", div]], (1,): [["tt.divisibility", div]], (2,): [["tt.divisibility", div]]} if div == 16 else {}
        src = ASTSource(
            fn=triton_scale_bf16,
            signature={"in_ptr": "*bf16", "out_ptr": "*bf16", "n_el": "i32"},
            constexprs={"BLOCK": 1024},
            attrs=attrs,
        )
        cc = triton_compile(src, target=target, options={"num_warps": 4})
        (DUMP_ROOT / f"triton_div{div}.ttgir").write_text(cc.asm["ttgir"])
        cub_p = DUMP_ROOT / f"triton_div{div}.cubin"
        cub_p.write_bytes(cc.asm["cubin"])
        sass_t = subprocess.check_output(["cuobjdump", "-sass", str(cub_p)], text=True)
        yb.fill_(float("nan"))
        cc[grid_tri](xb, yb, n_bf16)
        check(torch.equal(yb, (xb.float() * 1.125).bfloat16()), f"BF16 scale failed for div={div}")
        for _ in range(15):
            cc[grid_tri](xb, yb, n_bf16)
        torch.cuda.synchronize()
        ts_t: List[float] = []
        for _ in range(5):
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(40):
                cc[grid_tri](xb, yb, n_bf16)
            e1.record()
            torch.cuda.synchronize()
            ts_t.append(e0.elapsed_time(e1) * 1000.0 / 40.0)
        ts_t.sort()
        med_t = ts_t[2]
        enc_line = [l.strip() for l in cc.asm["ttgir"].splitlines() if l.startswith("#blocked")][0]
        print(
            f"[Triton BF16 div={div:2d}]      med={med_t:7.2f} us [{ts_t[0]:7.2f}..{ts_t[-1]:7.2f}] | "
            f"BW={traffic_bytes / (med_t * 1e-6) / 1e9:6.1f} GB/s | "
            f"LDG.E.128={sass_t.count('LDG.E.128')} LDG.E.U16={sass_t.count('LDG.E.U16')} | {enc_line}"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ncu-only", default=None)
    args = ap.parse_args()
    print(f"python: {sys.executable}")
    if shutil.which("opt") and shutil.which("llc") and shutil.which("ptxas"):
        paths = compile_offline_llvm_artifacts()
    else:
        print("Standalone LLVM23/CUDA13 CLI tools not on PATH — skipping offline LLVM compile.")
        paths = {}
    if not torch.cuda.is_available():
        print("No GPU detected on host — skipping B300 execution cleanly.")
        return
    if not paths:
        raise RuntimeError("GPU runs need opt, llc and ptxas on PATH")
    run_b300_benchmarks(paths, ncu_only=args.ncu_only)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Chapter 17 · Experiment 1: End-to-End IR & SASS Census Across Triton, CuTe DSL, and cuTile.

Workload A: 4096 x 4096 BF16 Fused Add + RMSNorm (128.02 MiB HBM traffic per call)
  - Triton (`_fused_add_rmsnorm_kernel`, BLOCK=4096, num_warps=4): compiler infers `sizePerThread=[8]` -> `LDG.E.128`
  - CuTe DSL (`CuteFusedAddRMSNorm` with `CopyAtom` `num_bits_per_copy=128` vs `16`): preserves user `CopyAtom`
  - cuTile (`add_rmsnorm_cutile` at `occupancy=None` [default], `2`, `4`): closed `tileiras` TMA staging vs register cap

Workload B: 4096^3 BF16 GEMM (137.44 GFLOP per call)
  - Triton pointer epilogue (`tl.store`): Tier-3 `#linear -> #blocked1` SMEM shuffle + monolithic `LDTM.x128`
  - Triton TMA epilogue (`c_desc.store`): direct SMEM staging + `UTMASTG` (`0` `ttg.convert_layout` in epilogue)
  - CuTe DSL (`cute_blackwell_dense_gemm.py`, 1-CTA `128x128` TMA store): chunked `LDTM.x32` (`REG:39`)
  - cuTile (`cutile_gemm`, `tm=128, tn=256, tk=64`): `tileiras` `UTMALDG` + `UTCHMMA`
  - PyTorch `torch.matmul` (cuBLAS) reference ceiling
"""

import argparse
import glob
import math
import operator
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from ch17_inspect_all import (  # noqa: E402
    check,
    compute_b300_occupancy,
    parse_nvdisasm_plr,
    parse_res_usage,
)

import torch

DUMP_ROOT = SCRIPT_DIR / "dumps" / "exp1"


def bench_cuda_us(fn, warmup: int = 15, reps: int = 50, trials: int = 5) -> Tuple[float, float, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times_us: List[float] = []
    for _ in range(trials):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(reps):
            fn()
        ev1.record()
        torch.cuda.synchronize()
        times_us.append(ev0.elapsed_time(ev1) * 1000.0 / reps)
    times_us.sort()
    return times_us[len(times_us) // 2], times_us[0], times_us[-1]


def run_cubin_forensics(cubin_path: Path) -> Dict[str, object]:
    res_txt = subprocess.check_output(["cuobjdump", "-res-usage", str(cubin_path)], text=True)
    sass_txt = subprocess.check_output(["cuobjdump", "-sass", str(cubin_path)], text=True)
    plr_txt = ""
    try:
        plr_txt = subprocess.check_output(["nvdisasm", "-plr", "-lrm", "count", str(cubin_path)], text=True)
    except Exception:
        pass
    res_list = parse_res_usage(res_txt)
    r0 = res_list[0] if res_list else {}
    plr_rows = parse_nvdisasm_plr(plr_txt) if plr_txt else []
    peak_live_r = max((x[2] for x in plr_rows), default=0)
    peak_live_ur = max((x[3] for x in plr_rows), default=0)
    # Static .nv.shared size via cuobjdump -elf
    elf_txt = subprocess.check_output(["cuobjdump", "-elf", str(cubin_path)], text=True, errors="ignore")
    static_smem = 0
    for line in elf_txt.splitlines():
        if ".nv.shared." in line:
            parts = line.split()
            for i, tok in enumerate(parts):
                if tok.startswith(".nv.shared.") and i + 3 < len(parts):
                    try:
                        static_smem = max(static_smem, int(parts[i + 3], 16))
                    except ValueError:
                        pass
    sass_path = cubin_path.with_suffix(".sass")
    sass_path.write_text(sass_txt)
    if plr_txt:
        cubin_path.with_suffix(".plr.txt").write_text(plr_txt)
    return {
        "reg": int(r0.get("REG", 0)),
        "stack": int(r0.get("STACK", 0)),
        "shared_res": int(r0.get("SHARED", 0)),
        "static_smem": static_smem,
        "const0": int(r0.get("CONSTANT[0]", 0)),
        "peak_live_r": peak_live_r,
        "peak_live_ur": peak_live_ur,
        "ldg128": sass_txt.count("LDG.E.128"),
        "ldgu16": sass_txt.count("LDG.E.U16"),
        "stg128": sass_txt.count("STG.E.128"),
        "stgu16": sass_txt.count("STG.E.U16"),
        "utmaldg": sass_txt.count("UTMALDG"),
        "utmastg": sass_txt.count("UTMASTG"),
        "utchmma": sass_txt.count("UTCHMMA"),
        "ldtm": sass_txt.count("LDTM"),
        "sts128": sass_txt.count("STS.128"),
        "ldsm": sass_txt.count("LDSM"),
        "shfl": sass_txt.count("SHFL"),
        "plr_rows": plr_rows,
    }


def run_gpu_experiments(ncu_only: str | None = None) -> None:
    import cuda.bindings.driver as cuda
    import cuda.tile as ct
    import cutlass
    import cutlass.cute as cute
    from cutlass import AddressSpace, BFloat16, Float32, Int32
    from cutlass.cute.runtime import make_ptr
    from cutlass.memory import SmemAllocator
    import triton
    import triton.language as tl
    from triton.tools.tensor_descriptor import TensorDescriptor

    DUMP_ROOT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(20261209)
    device = torch.device("cuda:0")

    # =========================================================================
    # WORKLOAD A: 4096 x 4096 BF16 Fused Add + RMSNorm
    # =========================================================================
    M, D = 4096, 4096
    eps = 1e-6
    x = torch.randn((M, D), device=device, dtype=torch.bfloat16)
    r = torch.randn((M, D), device=device, dtype=torch.bfloat16)
    w = torch.randn((D,), device=device, dtype=torch.bfloat16)
    traffic_bytes = 4 * M * D * 2 + D * 2 + M * 4  # 134,242,304 B (128.02 MiB)

    # Reference in FP64
    h_ref = x + r
    hd = h_ref.double()
    rstd_ref = torch.rsqrt((hd * hd).mean(-1) + eps).float()
    y_ref = (hd * rstd_ref.double()[:, None] * w.double()).to(torch.bfloat16)

    # 1. Triton Fused Add + RMSNorm
    @triton.jit
    def triton_add_rmsnorm(X, R, W, Y, H, RSTD, D_val, eps_val, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        m = cols < D_val
        xv = tl.load(X + row * D_val + cols, mask=m, other=0.0).to(tl.float32)
        rv = tl.load(R + row * D_val + cols, mask=m, other=0.0).to(tl.float32)
        wv = tl.load(W + cols, mask=m, other=0.0).to(tl.float32)
        hb = (xv + rv).to(H.dtype.element_ty)
        hf = hb.to(tl.float32)
        rs = 1.0 / tl.sqrt(tl.sum(hf * hf, axis=0) / D_val + eps_val)
        yv = (hf * rs * wv).to(Y.dtype.element_ty)
        tl.store(H + row * D_val + cols, hb, mask=m)
        tl.store(Y + row * D_val + cols, yv, mask=m)
        tl.store(RSTD + row, rs)

    y_tri = torch.empty_like(x)
    h_tri = torch.empty_like(x)
    s_tri = torch.empty((M,), device=device, dtype=torch.float32)

    # 2. CuTe DSL Fused Add + RMSNorm (128-bit vs 16-bit CopyAtom)
    def make_cute_rmsnorm_runner(copy_bits: int, dump_tag: str):
        vec_size = copy_bits // 16
        num_threads = 128
        num_vec_blocks = D // (vec_size * num_threads)

        class CuteAddRMSNorm:
            @cute.jit
            def __call__(
                self,
                x_ptr: cute.Pointer,
                r_ptr: cute.Pointer,
                w_ptr: cute.Pointer,
                y_ptr: cute.Pointer,
                h_ptr: cute.Pointer,
                rstd_ptr: cute.Pointer,
                M_in: Int32,
                eps_in: Float32,
                stream: cuda.CUstream,
            ):
                mX = cute.make_tensor(x_ptr, cute.make_layout((M_in, D), stride=(D, 1)))
                mR = cute.make_tensor(r_ptr, cute.make_layout((M_in, D), stride=(D, 1)))
                mW = cute.make_tensor(w_ptr, cute.make_layout((1, D), stride=(0, 1)))
                mY = cute.make_tensor(y_ptr, cute.make_layout((M_in, D), stride=(D, 1)))
                mH = cute.make_tensor(h_ptr, cute.make_layout((M_in, D), stride=(D, 1)))
                mRSTD = cute.make_tensor(rstd_ptr, cute.make_layout((M_in,), stride=(1,)))
                tv = cute.make_layout(
                    ((num_threads, 1), (vec_size, num_vec_blocks)),
                    stride=((vec_size, 1), (1, vec_size * num_threads)),
                )
                self.kern(mX, mR, mW, mY, mH, mRSTD, eps_in, tv, (1, D)).launch(
                    grid=[M_in, 1, 1], block=[num_threads, 1, 1], smem=64, stream=stream
                )

            @cute.kernel
            def kern(
                self,
                mX: cute.Tensor,
                mR: cute.Tensor,
                mW: cute.Tensor,
                mY: cute.Tensor,
                mH: cute.Tensor,
                mRSTD: cute.Tensor,
                eps_in: Float32,
                tv: cute.Layout,
                tiler: cute.Shape,
            ):
                tidx, _, _ = cute.arch.thread_idx()
                bidx, _, _ = cute.arch.block_idx()
                red_buf = SmemAllocator().allocate_tensor(Float32, cute.make_layout((4,)), byte_alignment=16)
                ca = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=copy_bits)
                tc = cute.make_tiled_copy(ca, tv, tiler).get_slice(tidx)
                tXgX = tc.partition_S(cute.local_tile(mX, tiler, (bidx, 0)))
                tRgR = tc.partition_S(cute.local_tile(mR, tiler, (bidx, 0)))
                tWgW = tc.partition_S(cute.local_tile(mW, tiler, (0, 0)))
                tYgY = tc.partition_D(cute.local_tile(mY, tiler, (bidx, 0)))
                tHgH = tc.partition_D(cute.local_tile(mH, tiler, (bidx, 0)))
                rX, rR, rW = cute.make_fragment_like(tXgX), cute.make_fragment_like(tRgR), cute.make_fragment_like(tWgW)
                rY, rH = cute.make_fragment_like(tYgY), cute.make_fragment_like(tHgH)
                cute.copy(ca, tXgX, rX)
                cute.copy(ca, tRgR, rR)
                cute.copy(ca, tWgW, rW)
                hb = (rX.load().to(Float32) + rR.load().to(Float32)).to(BFloat16)
                rH.store(hb)
                cute.copy(ca, rH, tHgH)
                hf = hb.to(Float32)
                ws = cute.arch.warp_reduction((hf * hf).reduce(cute.ReductionOp.ADD, Float32(0.0), 0), operator.add)
                lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
                if lane == 0:
                    red_buf[warp] = ws
                cute.arch.barrier()
                bv = red_buf[lane] if lane < 4 else Float32(0.0)
                rs = cute.math.rsqrt(cute.arch.warp_reduction(bv, operator.add) / Float32(D) + eps_in, fastmath=False)
                if tidx == 0:
                    mRSTD[bidx] = rs
                rY.store((hf * rs * rW.load().to(Float32)).to(BFloat16))
                cute.copy(ca, rY, tYgY)

        ddir = DUMP_ROOT / dump_tag
        if ddir.exists():
            shutil.rmtree(ddir)
        ddir.mkdir(parents=True, exist_ok=True)
        # Compile via subprocess-safe env or before/after dump dir
        y_o = torch.empty_like(x)
        h_o = torch.empty_like(x)
        s_o = torch.empty((M,), device=device, dtype=torch.float32)
        xp = make_ptr(BFloat16, x.data_ptr(), AddressSpace.gmem, assumed_align=16)
        rp = make_ptr(BFloat16, r.data_ptr(), AddressSpace.gmem, assumed_align=16)
        wp = make_ptr(BFloat16, w.data_ptr(), AddressSpace.gmem, assumed_align=16)
        yp = make_ptr(BFloat16, y_o.data_ptr(), AddressSpace.gmem, assumed_align=16)
        hp = make_ptr(BFloat16, h_o.data_ptr(), AddressSpace.gmem, assumed_align=16)
        sp = make_ptr(Float32, s_o.data_ptr(), AddressSpace.gmem, assumed_align=16)
        st = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        compiled = cute.compile(CuteAddRMSNorm(), xp, rp, wp, yp, hp, sp, Int32(M), Float32(eps), st)
        return compiled, xp, rp, wp, yp, hp, sp, y_o, h_o, s_o, st

    # 3. cuTile Fused Add + RMSNorm (occupancy = default, 2, 4)
    def make_cutile_rmsnorm(occ: int | None):
        kwargs = {"occupancy": occ} if occ is not None else {}

        @ct.kernel(**kwargs)
        def cutile_add_rmsnorm(
            X, R, W, Y, H, RSTD, D_c: ct.Constant[int], eps_c: ct.Constant[float], TILE_N: ct.Constant[int]
        ):
            row = ct.bid(0)
            xv = ct.load(X, index=(row, 0), shape=(1, TILE_N), padding_mode=ct.PaddingMode.ZERO)
            rv = ct.load(R, index=(row, 0), shape=(1, TILE_N), padding_mode=ct.PaddingMode.ZERO)
            wv = ct.load(W, index=(0,), shape=(TILE_N,), padding_mode=ct.PaddingMode.ZERO)
            hb = ct.astype(ct.astype(xv, ct.float32) + ct.astype(rv, ct.float32), H.dtype)
            hf = ct.astype(hb, ct.float32)
            rs = 1.0 / ct.sqrt(ct.sum(hf * hf, axis=1) / D_c + eps_c)
            yv = hf * rs * ct.astype(wv, ct.float32)
            ct.store(H, index=(row, 0), tile=hb)
            ct.store(Y, index=(row, 0), tile=ct.astype(yv, Y.dtype))
            ct.store(RSTD, index=(row,), tile=rs)

        return cutile_add_rmsnorm

    if ncu_only is not None:
        if ncu_only == "triton_rmsnorm":
            for _ in range(3):
                triton_add_rmsnorm[(M,)](x, r, w, y_tri, h_tri, s_tri, D, eps, BLOCK=4096, num_warps=4)
            torch.cuda.synchronize()
            torch.cuda.nvtx.range_push("ncu_target")
            triton_add_rmsnorm[(M,)](x, r, w, y_tri, h_tri, s_tri, D, eps, BLOCK=4096, num_warps=4)
            torch.cuda.synchronize()
            torch.cuda.nvtx.range_pop()
            return
        if ncu_only in ("cutile_rmsnorm_def", "cutile_rmsnorm_occ4"):
            occ = None if ncu_only.endswith("def") else 4
            kern = make_cutile_rmsnorm(occ)
            for _ in range(3):
                ct.launch(torch.cuda.current_stream(), (M, 1, 1), kern, (x, r, w, y_tri, h_tri, s_tri, D, eps, 4096))
            torch.cuda.synchronize()
            torch.cuda.nvtx.range_push("ncu_target")
            ct.launch(torch.cuda.current_stream(), (M, 1, 1), kern, (x, r, w, y_tri, h_tri, s_tri, D, eps, 4096))
            torch.cuda.synchronize()
            torch.cuda.nvtx.range_pop()
            return

    print("================================================================================")
    print("WORKLOAD A: 4096 x 4096 BF16 Fused Add + RMSNorm (134,242,304 B = 128.02 MiB)")
    print("================================================================================")

    # Run Triton RMSNorm & dump IR
    cc_tri = triton_add_rmsnorm[(M,)](x, r, w, y_tri, h_tri, s_tri, D, eps, BLOCK=4096, num_warps=4)
    torch.cuda.synchronize()
    check(torch.equal(h_tri, h_ref), "tri: incorrect BF16 residual")
    torch.testing.assert_close(s_tri, rstd_ref, rtol=2e-6, atol=1e-7)
    err_tri = (y_tri.float() - y_ref.float()).abs().max().item()
    check(err_tri < 7e-2, f"Triton RMSNorm max_abs_err={err_tri}")
    tri_dir = DUMP_ROOT / "triton_rmsnorm"
    tri_dir.mkdir(parents=True, exist_ok=True)
    for stg in ("ttir", "ttgir", "llir", "ptx"):
        (tri_dir / f"rmsnorm.{stg}").write_text(cc_tri.asm[stg])
    tri_cubin = tri_dir / "rmsnorm.cubin"
    tri_cubin.write_bytes(cc_tri.asm["cubin"])
    tri_f = run_cubin_forensics(tri_cubin)
    med_tri, mn_tri, mx_tri = bench_cuda_us(
        lambda: triton_add_rmsnorm[(M,)](x, r, w, y_tri, h_tri, s_tri, D, eps, BLOCK=4096, num_warps=4)
    )
    occ_tri = compute_b300_occupancy(tri_f["reg"], 128, cc_tri.metadata.shared)
    print(
        f"[Triton BLOCK=4096 nw=4] med={med_tri:.2f} us [{mn_tri:.2f}..{mx_tri:.2f}] | "
        f"BW={traffic_bytes / (med_tri * 1e-6) / 1e9:.1f} GB/s | REG={tri_f['reg']} STACK={tri_f['stack']} "
        f"SMEM_dyn={cc_tri.metadata.shared} B | occ={occ_tri['occupancy_pct']:.1f}% ({occ_tri['ctas_per_sm']} CTAs/SM) | "
        f"LDG.E.128={tri_f['ldg128']} LDG.E.U16={tri_f['ldgu16']} max_err={err_tri:.3e}"
    )

    # Run CuTe DSL 128-bit & 16-bit via subprocess helper to capture CUTE_DSL_KEEP cubin cleanly
    for copy_bits in (128, 16):
        cc_cute, xp, rp, wp, yp, hp, sp, y_c, h_c, s_c, st = make_cute_rmsnorm_runner(copy_bits, f"cute_rmsnorm_{copy_bits}b")
        cc_cute(xp, rp, wp, yp, hp, sp, Int32(M), Float32(eps), st)
        torch.cuda.synchronize()
        check(torch.equal(h_c, h_ref), "c: incorrect BF16 residual")
        torch.testing.assert_close(s_c, rstd_ref, rtol=2e-6, atol=1e-7)
        err_c = (y_c.float() - y_ref.float()).abs().max().item()
        check(err_c < 7e-2, f"CuTe {copy_bits}b RMSNorm max_abs_err={err_c}")
        med_c, mn_c, mx_c = bench_cuda_us(lambda: cc_cute(xp, rp, wp, yp, hp, sp, Int32(M), Float32(eps), st))
        # Offline cubin dump via isolated subprocess with CUTE_DSL_KEEP
        ddir = DUMP_ROOT / f"cute_rmsnorm_{copy_bits}b"
        sub_code = (
            "import os, operator; import cuda.bindings.driver as cuda; import cutlass, cutlass.cute as cute; "
            "from cutlass.memory import SmemAllocator; from cutlass import Float32, Int32, BFloat16, AddressSpace; "
            "from cutlass.cute.runtime import make_ptr\n"
            f"cb={copy_bits}; vs=cb//16; nb=4096//(vs*128)\n"
            "class K:\n"
            "  @cute.jit\n"
            "  def __call__(self, xp:cute.Pointer, rp:cute.Pointer, wp:cute.Pointer, yp:cute.Pointer, hp:cute.Pointer, sp:cute.Pointer, M:Int32, eps:Float32, st:cuda.CUstream):\n"
            "    mX=cute.make_tensor(xp,cute.make_layout((M,4096),stride=(4096,1))); mR=cute.make_tensor(rp,cute.make_layout((M,4096),stride=(4096,1)))\n"
            "    mW=cute.make_tensor(wp,cute.make_layout((1,4096),stride=(0,1))); mY=cute.make_tensor(yp,cute.make_layout((M,4096),stride=(4096,1)))\n"
            "    mH=cute.make_tensor(hp,cute.make_layout((M,4096),stride=(4096,1))); mS=cute.make_tensor(sp,cute.make_layout((M,),stride=(1,)))\n"
            "    tv=cute.make_layout(((128,1),(vs,nb)),stride=((vs,1),(1,vs*128)))\n"
            "    self.k(mX,mR,mW,mY,mH,mS,eps,tv,(1,4096)).launch(grid=[M,1,1],block=[128,1,1],smem=64,stream=st)\n"
            "  @cute.kernel\n"
            "  def k(self, mX:cute.Tensor, mR:cute.Tensor, mW:cute.Tensor, mY:cute.Tensor, mH:cute.Tensor, mS:cute.Tensor, eps:Float32, tv:cute.Layout, tiler:cute.Shape):\n"
            "    tidx,_,_=cute.arch.thread_idx(); bidx,_,_=cute.arch.block_idx(); rb=SmemAllocator().allocate_tensor(Float32,cute.make_layout((4,)),byte_alignment=16)\n"
            "    ca=cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(),BFloat16,num_bits_per_copy=cb); tc=cute.make_tiled_copy(ca,tv,tiler).get_slice(tidx)\n"
            "    tX,tR,tW=tc.partition_S(cute.local_tile(mX,tiler,(bidx,0))),tc.partition_S(cute.local_tile(mR,tiler,(bidx,0))),tc.partition_S(cute.local_tile(mW,tiler,(0,0)))\n"
            "    tY,tH=tc.partition_D(cute.local_tile(mY,tiler,(bidx,0))),tc.partition_D(cute.local_tile(mH,tiler,(bidx,0)))\n"
            "    rX,rR,rW,rY,rH=cute.make_fragment_like(tX),cute.make_fragment_like(tR),cute.make_fragment_like(tW),cute.make_fragment_like(tY),cute.make_fragment_like(tH)\n"
            "    cute.copy(ca,tX,rX); cute.copy(ca,tR,rR); cute.copy(ca,tW,rW)\n"
            "    hb=(rX.load().to(Float32)+rR.load().to(Float32)).to(BFloat16); rH.store(hb); cute.copy(ca,rH,tH); hf=hb.to(Float32)\n"
            "    ws=cute.arch.warp_reduction((hf*hf).reduce(cute.ReductionOp.ADD,Float32(0.0),0),operator.add); l,w=cute.arch.lane_idx(),cute.arch.warp_idx()\n"
            "    if l==0: rb[w]=ws\n"
            "    cute.arch.barrier(); bv=rb[l] if l<4 else Float32(0.0)\n"
            "    rs=cute.math.rsqrt(cute.arch.warp_reduction(bv,operator.add)/Float32(4096)+eps,fastmath=False)\n"
            "    if tidx==0: mS[bidx]=rs\n"
            "    rY.store((hf*rs*rW.load().to(Float32)).to(BFloat16)); cute.copy(ca,rY,tY)\n"
            "args=[make_ptr(BFloat16,16*(i+1),AddressSpace.gmem,assumed_align=16) for i in range(5)]+[make_ptr(Float32,96,AddressSpace.gmem,assumed_align=16)]\n"
            "cute.compile(K(),*args,Int32(4096),Float32(1e-6),cuda.CUstream(0))\n"
        )
        env_sub = dict(os.environ)
        env_sub["CUTE_DSL_ARCH"] = "sm_103a"
        env_sub["CUTE_DSL_KEEP"] = "ir,ptx,cubin"
        env_sub["CUTE_DSL_DUMP_DIR"] = str(ddir)
        subprocess.check_call([sys.executable, "-W", "ignore", "-c", sub_code], env=env_sub)
        cubins = list(ddir.glob("*.cubin"))
        cf = run_cubin_forensics(cubins[0])
        occ_c = compute_b300_occupancy(cf["reg"], 128, 64)
        print(
            f"[CuTe DSL CopyAtom={copy_bits:3d}b] med={med_c:.2f} us [{mn_c:.2f}..{mx_c:.2f}] | "
            f"BW={traffic_bytes / (med_c * 1e-6) / 1e9:.1f} GB/s | REG={cf['reg']} STACK={cf['stack']} | "
            f"occ={occ_c['occupancy_pct']:.1f}% ({occ_c['ctas_per_sm']} CTAs/SM) | "
            f"LDG.E.128={cf['ldg128']} STG.E.128={cf['stg128']} LDG.E.U16={cf['ldgu16']} STG.E.U16={cf['stgu16']} max_err={err_c:.3e}"
        )

    # Run cuTile RMSNorm across occupancy=None, 2, 4 and dump TileIR + cubin
    for occ in (None, 2, 4):
        tag = f"cutile_rmsnorm_occ_{'def' if occ is None else occ}"
        tdir = DUMP_ROOT / tag
        if tdir.exists():
            shutil.rmtree(tdir)
        tdir.mkdir(parents=True, exist_ok=True)
        # Dump TileIR & bytecode via isolated env vars in subprocess so cache doesn't collide
        sub_ct = (
            "import torch, cuda.tile as ct\n"
            f"occ={repr(occ)}; kw={{'occupancy':occ}} if occ is not None else {{}}\n"
            "@ct.kernel(**kw)\n"
            "def k(X,R,W,Y,H,S,D:ct.Constant[int],eps:ct.Constant[float],TN:ct.Constant[int]):\n"
            "  row=ct.bid(0); xv=ct.load(X,index=(row,0),shape=(1,TN),padding_mode=ct.PaddingMode.ZERO)\n"
            "  rv=ct.load(R,index=(row,0),shape=(1,TN),padding_mode=ct.PaddingMode.ZERO); wv=ct.load(W,index=(0,),shape=(TN,),padding_mode=ct.PaddingMode.ZERO)\n"
            "  hb=ct.astype(ct.astype(xv,ct.float32)+ct.astype(rv,ct.float32),H.dtype); hf=ct.astype(hb,ct.float32)\n"
            "  rs=1.0/ct.sqrt(ct.sum(hf*hf,axis=1)/D+eps); yv=hf*rs*ct.astype(wv,ct.float32)\n"
            "  ct.store(H,index=(row,0),tile=hb); ct.store(Y,index=(row,0),tile=ct.astype(yv,Y.dtype)); ct.store(S,index=(row,),tile=rs)\n"
            "x=torch.zeros((4,4096),device='cuda',dtype=torch.bfloat16); w=torch.ones((4096,),device='cuda',dtype=torch.bfloat16); s=torch.zeros((4,),device='cuda',dtype=torch.float32)\n"
            "ct.launch(torch.cuda.current_stream(),(4,1,1),k,(x,x,w,x,x,s,4096,1e-6,4096)); torch.cuda.synchronize()\n"
        )
        env_ct = dict(os.environ)
        env_ct["CUDA_TILE_DUMP_TILEIR"] = str(tdir)
        env_ct["CUDA_TILE_DUMP_BYTECODE"] = str(tdir)
        env_ct["CUDA_TILE_CACHE_DIR"] = str(tdir / "cache")
        subprocess.check_call([sys.executable, "-W", "ignore", "-c", sub_ct], env=env_ct)
        bc_files = list(tdir.glob("*.tileirbc"))
        check(len(bc_files) >= 1, f"Missing .tileirbc in {tdir}")
        cubin_ct = tdir / f"{tag}.cubin"
        # Compile bytecode with tileiras using matching Hints inside .tileirbc
        subprocess.check_call(["tileiras", "--gpu-name", "sm_103", "-O3", "--lineinfo", str(bc_files[0]), "-o", str(cubin_ct)])
        ctf = run_cubin_forensics(cubin_ct)

        kern_ct = make_cutile_rmsnorm(occ)
        y_ct = torch.empty_like(x)
        h_ct = torch.empty_like(x)
        s_ct = torch.empty((M,), device=device, dtype=torch.float32)
        ct.launch(torch.cuda.current_stream(), (M, 1, 1), kern_ct, (x, r, w, y_ct, h_ct, s_ct, D, eps, 4096))
        torch.cuda.synchronize()
        check(torch.equal(h_ct, h_ref), "ct: incorrect BF16 residual")
        torch.testing.assert_close(s_ct, rstd_ref, rtol=2e-6, atol=1e-7)
        err_ct = (y_ct.float() - y_ref.float()).abs().max().item()
        check(err_ct < 7e-2, f"cuTile occ={occ} max_err={err_ct}")
        med_ct, mn_ct, mx_ct = bench_cuda_us(
            lambda: ct.launch(torch.cuda.current_stream(), (M, 1, 1), kern_ct, (x, r, w, y_ct, h_ct, s_ct, D, eps, 4096))
        )
        # Extract threads/CTA from PTX/ELF or compute_b300_occupancy (256 threads = 8 warps for 4096 tile in cuTile)
        occ_calc = compute_b300_occupancy(ctf["reg"], 256, ctf["static_smem"])
        print(
            f"[cuTile occ={str(occ):>4s}] med={med_ct:.2f} us [{mn_ct:.2f}..{mx_ct:.2f}] | "
            f"BW={traffic_bytes / (med_ct * 1e-6) / 1e9:.1f} GB/s | REG={ctf['reg']} STACK={ctf['stack']} "
            f"static_SMEM={ctf['static_smem']} B ({ctf['static_smem'] / 1024:.2f} KiB) | "
            f"occ={occ_calc['occupancy_pct']:.1f}% ({occ_calc['ctas_per_sm']} CTAs/SM) | "
            f"UTMALDG={ctf['utmaldg']} LDG.E.128={ctf['ldg128']} max_err={err_ct:.3e}"
        )

    # =========================================================================
    # WORKLOAD B: 4096^3 BF16 GEMM Across Triton (Ptr vs TMA), CuTe DSL, cuTile
    # =========================================================================
    print("\n================================================================================")
    print("WORKLOAD B: 4096 x 4096 x 4096 BF16 GEMM (2*M*N*K = 137.439 GFLOP)")
    print("================================================================================")
    Mg = Ng = Kg = 4096
    flops_gemm = 2.0 * Mg * Ng * Kg
    A = torch.randn((Mg, Kg), device=device, dtype=torch.bfloat16)
    B = torch.randn((Kg, Ng), device=device, dtype=torch.bfloat16)
    C_ref = torch.matmul(A, B)
    med_cublas, mn_cb, mx_cb = bench_cuda_us(lambda: torch.matmul(A, B))
    print(
        f"[cuBLAS torch.matmul] med={med_cublas:.2f} us [{mn_cb:.2f}..{mx_cb:.2f}] | "
        f"TFLOP/s={flops_gemm / (med_cublas * 1e-6) / 1e12:.1f}"
    )

    # 1. Triton GEMM with pointer epilogue (Tier-3 #linear -> #blocked1 SMEM shuffle)
    @triton.jit
    def triton_gemm_ptr_epi(
        a_ptr, b_ptr, c_ptr, M_v, N_v, K_v, stride_am, stride_bk, stride_cm,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M_v, BLOCK_M)
        num_pid_n = tl.cdiv(N_v, BLOCK_N)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m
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

    C_ptr = torch.empty((Mg, Ng), device=device, dtype=torch.bfloat16)
    grid_gemm = ((Mg // 128) * (Ng // 256),)
    cc_gptr = triton_gemm_ptr_epi[grid_gemm](
        A, B, C_ptr, Mg, Ng, Kg, A.stride(0), B.stride(0), C_ptr.stride(0),
        BLOCK_M=128, BLOCK_N=256, BLOCK_K=64, GROUP_M=8, num_warps=8, num_stages=3,
    )
    torch.cuda.synchronize()
    err_gptr = (C_ptr.float() - C_ref.float()).abs().max().item()
    check(err_gptr < 1.0, f"Triton ptr GEMM err={err_gptr}")
    gptr_dir = DUMP_ROOT / "triton_gemm_ptr"
    gptr_dir.mkdir(parents=True, exist_ok=True)
    for stg in ("ttir", "ttgir", "llir", "ptx"):
        (gptr_dir / f"gemm_ptr.{stg}").write_text(cc_gptr.asm[stg])
    gptr_cubin = gptr_dir / "gemm_ptr.cubin"
    gptr_cubin.write_bytes(cc_gptr.asm["cubin"])
    gf_ptr = run_cubin_forensics(gptr_cubin)
    med_gptr, mn_gp, mx_gp = bench_cuda_us(
        lambda: triton_gemm_ptr_epi[grid_gemm](
            A, B, C_ptr, Mg, Ng, Kg, A.stride(0), B.stride(0), C_ptr.stride(0),
            BLOCK_M=128, BLOCK_N=256, BLOCK_K=64, GROUP_M=8, num_warps=8, num_stages=3,
        )
    )
    print(
        f"[Triton GEMM ptr epilogue] med={med_gptr:.2f} us [{mn_gp:.2f}..{mx_gp:.2f}] | "
        f"TFLOP/s={flops_gemm / (med_gptr * 1e-6) / 1e12:.1f} | REG={gf_ptr['reg']} peak_live_R={gf_ptr['peak_live_r']} "
        f"SMEM_dyn={cc_gptr.metadata.shared} B TMEM={cc_gptr.metadata.tmem_size} cols | "
        f"convert_layout={cc_gptr.asm['ttgir'].count('ttg.convert_layout')} STS.128={gf_ptr['sts128']} LDSM={gf_ptr['ldsm']} UTMASTG={gf_ptr['utmastg']}"
    )

    # 2. Triton GEMM with TMA TensorDescriptor loads + TMA descriptor store epilogue
    @triton.jit
    def triton_gemm_tma_epi(
        a_desc, b_desc, c_desc, M_v, N_v, K_v,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M_v, BLOCK_M)
        num_pid_n = tl.cdiv(N_v, BLOCK_N)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m
        offs_am = pid_m * BLOCK_M
        offs_bn = pid_n * BLOCK_N
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k in range(0, K_v, BLOCK_K):
            av = a_desc.load([offs_am, k])
            bv = b_desc.load([k, offs_bn])
            acc = tl.dot(av, bv, acc)
        c_desc.store([offs_am, offs_bn], acc.to(tl.bfloat16))

    C_tma = torch.empty((Mg, Ng), device=device, dtype=torch.bfloat16)
    a_desc = TensorDescriptor.from_tensor(A, [128, 64])
    b_desc = TensorDescriptor.from_tensor(B, [64, 256])
    c_desc = TensorDescriptor.from_tensor(C_tma, [128, 256])
    cc_gtma = triton_gemm_tma_epi[grid_gemm](
        a_desc, b_desc, c_desc, Mg, Ng, Kg,
        BLOCK_M=128, BLOCK_N=256, BLOCK_K=64, GROUP_M=8, num_warps=8, num_stages=4,
    )
    torch.cuda.synchronize()
    err_gtma = (C_tma.float() - C_ref.float()).abs().max().item()
    check(err_gtma < 1.0, f"Triton TMA GEMM err={err_gtma}")
    gtma_dir = DUMP_ROOT / "triton_gemm_tma"
    gtma_dir.mkdir(parents=True, exist_ok=True)
    for stg in ("ttir", "ttgir", "llir", "ptx"):
        (gtma_dir / f"gemm_tma.{stg}").write_text(cc_gtma.asm[stg])
    gtma_cubin = gtma_dir / "gemm_tma.cubin"
    gtma_cubin.write_bytes(cc_gtma.asm["cubin"])
    gf_tma = run_cubin_forensics(gtma_cubin)
    med_gtma, mn_gt, mx_gt = bench_cuda_us(
        lambda: triton_gemm_tma_epi[grid_gemm](
            a_desc, b_desc, c_desc, Mg, Ng, Kg,
            BLOCK_M=128, BLOCK_N=256, BLOCK_K=64, GROUP_M=8, num_warps=8, num_stages=4,
        )
    )
    print(
        f"[Triton GEMM TMA epilogue] med={med_gtma:.2f} us [{mn_gt:.2f}..{mx_gt:.2f}] | "
        f"TFLOP/s={flops_gemm / (med_gtma * 1e-6) / 1e12:.1f} | REG={gf_tma['reg']} peak_live_R={gf_tma['peak_live_r']} "
        f"SMEM_dyn={cc_gtma.metadata.shared} B TMEM={cc_gtma.metadata.tmem_size} cols | "
        f"convert_layout={cc_gtma.asm['ttgir'].count('ttg.convert_layout')} STS.128={gf_tma['sts128']} LDSM={gf_tma['ldsm']} UTMASTG={gf_tma['utmastg']}"
    )

    # 3. CuTe DSL Blackwell Dense GEMM (1-CTA 128x128 & 2-CTA 256x128 TMA store)
    cute_gemm_script = SCRIPT_DIR / "kernels" / "cute_blackwell_dense_gemm.py"
    for cta_tag, tiler_mn, cshape, extra_flags in [
        ("cute_gemm_1cta", "128,128", "1,1", []),
        ("cute_gemm_2cta", "256,128", "2,1", ["--use_2cta_instrs"]),
    ]:
        cg_dir = DUMP_ROOT / cta_tag
        if cg_dir.exists():
            shutil.rmtree(cg_dir)
        cg_dir.mkdir(parents=True, exist_ok=True)
        wrapper = (
            "import sys, runpy; import cutlass.cute.testing as T\n"
            "_orig = T.benchmark\n"
            "def _b(*a, **k):\n"
            "  us = _orig(*a, **k); print(f'CUTE_BENCH_US={us:.3f}'); return us\n"
            "T.benchmark = _b\n"
            f"sys.argv = [{repr(str(cute_gemm_script))}, '--ab_dtype', 'BFloat16', '--c_dtype', 'BFloat16', "
            f"'--acc_dtype', 'Float32', '--mma_tiler_mn', {repr(tiler_mn)}, '--cluster_shape_mn', {repr(cshape)}, "
            f"'--mnkl', '4096,4096,4096,1', '--warmup_iterations', '15', '--iterations', '50', '--use_tma_store'] + {repr(extra_flags)}\n"
            f"runpy.run_path({repr(str(cute_gemm_script))}, run_name='__main__')\n"
        )
        env_cg = dict(os.environ)
        env_cg["CUTE_DSL_KEEP"] = "ir,ptx,cubin"
        env_cg["CUTE_DSL_DUMP_DIR"] = str(cg_dir)
        out_cg = subprocess.check_output([sys.executable, "-W", "ignore", "-c", wrapper], env=env_cg, text=True)
        us_cg = 0.0
        for line in out_cg.splitlines():
            if line.startswith("CUTE_BENCH_US="):
                us_cg = float(line.split("=")[1])
        cubins_cg = [p for p in cg_dir.glob("*.cubin") if "DenseGemm" in p.name or "kernel" in p.name] or list(cg_dir.glob("*.cubin"))
        gf_cg = run_cubin_forensics(cubins_cg[0])
        print(
            f"[CuTe DSL {cta_tag}] med={us_cg:.2f} us | TFLOP/s={flops_gemm / (us_cg * 1e-6) / 1e12:.1f} | "
            f"REG={gf_cg['reg']} peak_live_R={gf_cg['peak_live_r']} STACK={gf_cg['stack']} "
            f"LDTM={gf_cg['ldtm']} UTMASTG={gf_cg['utmastg']} UTCHMMA={gf_cg['utchmma']}"
        )

    # 4. cuTile 4096^3 BF16 GEMM (`tm=128, tn=256, tk=64`)
    @ct.kernel(num_ctas=ct.ByTarget(sm_100=2, sm_103=2, default=1))
    def cutile_matmul_k(A_t, B_t, C_t, tm: ct.Constant[int], tn: ct.Constant[int], tk: ct.Constant[int]):
        GROUP_M = 8
        M_t = A_t.shape[0]
        N_t = B_t.shape[1]
        bid = ct.bid(0)
        num_bid_m = ct.cdiv(M_t, tm)
        num_bid_n = ct.cdiv(N_t, tn)
        num_in_grp = GROUP_M * num_bid_n
        grp_id = bid // num_in_grp
        first_m = grp_id * GROUP_M
        grp_sz = min(num_bid_m - first_m, GROUP_M)
        bidx = first_m + (bid % grp_sz)
        bidy = (bid % num_in_grp) // grp_sz
        num_k = ct.num_tiles(A_t, axis=1, shape=(tm, tk))
        acc = ct.full((tm, tn), 0, dtype=ct.float32)
        zp = ct.PaddingMode.ZERO
        for k in range(num_k):
            av = ct.load(A_t, index=(bidx, k), shape=(tm, tk), padding_mode=zp)
            bv = ct.load(B_t, index=(k, bidy), shape=(tk, tn), padding_mode=zp)
            acc = ct.mma(av, bv, acc)
        ct.store(C_t, index=(bidx, bidy), tile=ct.astype(acc, C_t.dtype))

    C_ct = torch.empty((Mg, Ng), device=device, dtype=torch.bfloat16)
    tm_c, tn_c, tk_c = 128, 256, 64
    grid_ct_gemm = ((Mg // tm_c) * (Ng // tn_c), 1, 1)
    ct.launch(torch.cuda.current_stream(), grid_ct_gemm, cutile_matmul_k, (A, B, C_ct, tm_c, tn_c, tk_c))
    torch.cuda.synchronize()
    err_ctg = (C_ct.float() - C_ref.float()).abs().max().item()
    check(err_ctg < 1.0, f"cuTile GEMM err={err_ctg}")
    med_ctg, mn_ctg, mx_ctg = bench_cuda_us(
        lambda: ct.launch(torch.cuda.current_stream(), grid_ct_gemm, cutile_matmul_k, (A, B, C_ct, tm_c, tn_c, tk_c))
    )
    ctg_dir = DUMP_ROOT / "cutile_gemm"
    if ctg_dir.exists():
        shutil.rmtree(ctg_dir)
    ctg_dir.mkdir(parents=True, exist_ok=True)
    sub_ctg = (
        "import torch, cuda.tile as ct\n"
        "@ct.kernel(num_ctas=ct.ByTarget(sm_100=2, sm_103=2, default=1))\n"
        "def gm(A,B,C,tm:ct.Constant[int],tn:ct.Constant[int],tk:ct.Constant[int]):\n"
        "  bid=ct.bid(0); nm=ct.cdiv(A.shape[0],tm); nn=ct.cdiv(B.shape[1],tn); ng=8*nn; g=bid//ng; fm=g*8; gs=min(nm-fm,8)\n"
        "  bx=fm+(bid%gs); by=(bid%ng)//gs; nk=ct.num_tiles(A,axis=1,shape=(tm,tk)); acc=ct.full((tm,tn),0,dtype=ct.float32); zp=ct.PaddingMode.ZERO\n"
        "  for k in range(nk):\n"
        "    acc=ct.mma(ct.load(A,index=(bx,k),shape=(tm,tk),padding_mode=zp),ct.load(B,index=(k,by),shape=(tk,tn),padding_mode=zp),acc)\n"
        "  ct.store(C,index=(bx,by),tile=ct.astype(acc,C.dtype))\n"
        "a=torch.zeros((256,128),device='cuda',dtype=torch.bfloat16); b=torch.zeros((128,256),device='cuda',dtype=torch.bfloat16); c=torch.zeros((256,256),device='cuda',dtype=torch.bfloat16)\n"
        "ct.launch(torch.cuda.current_stream(),(2,1,1),gm,(a,b,c,128,256,64)); torch.cuda.synchronize()\n"
    )
    env_ctg = dict(os.environ)
    env_ctg["CUDA_TILE_DUMP_TILEIR"] = str(ctg_dir)
    env_ctg["CUDA_TILE_DUMP_BYTECODE"] = str(ctg_dir)
    env_ctg["CUDA_TILE_CACHE_DIR"] = str(ctg_dir / "cache")
    subprocess.check_call([sys.executable, "-W", "ignore", "-c", sub_ctg], env=env_ctg)
    bc_g = list(ctg_dir.glob("*.tileirbc"))
    cubin_ctg = ctg_dir / "cutile_gemm.cubin"
    subprocess.check_call(["tileiras", "--gpu-name", "sm_103", "-O3", "--lineinfo", str(bc_g[0]), "-o", str(cubin_ctg)])
    gf_ctg = run_cubin_forensics(cubin_ctg)
    print(
        f"[cuTile GEMM 128x256x64] med={med_ctg:.2f} us [{mn_ctg:.2f}..{mx_ctg:.2f}] | "
        f"TFLOP/s={flops_gemm / (med_ctg * 1e-6) / 1e12:.1f} | REG={gf_ctg['reg']} peak_live_R={gf_ctg['peak_live_r']} "
        f"static_SMEM={gf_ctg['static_smem']} B | UTMALDG={gf_ctg['utmaldg']} UTMASTG={gf_ctg['utmastg']} UTCHMMA={gf_ctg['utchmma']}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ncu-only", default=None)
    args = ap.parse_args()
    print(f"python: {sys.executable}")
    if not torch.cuda.is_available():
        print("No GPU detected on host — skipping B300 hardware execution cleanly.")
        return
    run_gpu_experiments(ncu_only=args.ncu_only)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()

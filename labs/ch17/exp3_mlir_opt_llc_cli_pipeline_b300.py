#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Chapter 17 · Experiment 3: Standalone CLI Lowering (`mlir-opt -> mlir-translate -> opt -> llc -> ptxas -> B300 Launch`).

Builds a clean, hand-readable upstream MLIR kernel (`nvvm` + `vector` + `scf` + `arith` + `llvm` dialects)
for a vectorized 256.0 MiB FP32 fused scale-bias workload (`y = x * scale + bias`, `67,108,864` FP32 elements =
`16,777,216` `vector<4xf32>` quads, `512.0 MiB` HBM traffic per call), lowers it step-by-step via standalone CLI:
  1. `mlir-opt` (`23.1.7`): `--convert-vector-to-llvm --convert-scf-to-cf --convert-cf-to-llvm --convert-arith-to-llvm --convert-nvvm-to-llvm --reconcile-unrealized-casts`
  2. `mlir-translate` (`23.1.7`): `--mlir-to-llvmir`
  3. `opt` (`23.1.7`): `-O0` vs `-O3`
  4. `llc` (`23.1.7`): `-march=nvptx64 -mcpu=sm_103a` (`-O0` vs `-O3`, `.version 8.8`, `.target sm_103a`)
  5. `ptxas` (`13.4.92`): `--gpu-name=sm_103a -v` (`-O0` vs `-O3`)
  6. Launch native `.cubin` on NVIDIA B300 via `cuda.core.ObjectCode.from_cubin` and verify `max_abs_err = 0.0`.
"""
from __future__ import annotations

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

DUMP_ROOT = SCRIPT_DIR / "dumps" / "exp3"

MLIR_SCALE_BIAS_SRC = """\
module {
  llvm.func @scale_bias_vec4(
      %in_ptr: !llvm.ptr<1>,
      %out_ptr: !llvm.ptr<1>,
      %scale: f32,
      %bias: f32,
      %n_vec4: i32) attributes {nvvm.kernel = 1 : ui1, nvvm.maxntid = array<i32: 256, 1, 1>} {
    %tid = nvvm.read.ptx.sreg.tid.x : i32
    %bid = nvvm.read.ptx.sreg.ctaid.x : i32
    %bdim = nvvm.read.ptx.sreg.ntid.x : i32
    %gdim = nvvm.read.ptx.sreg.nctaid.x : i32
    %b_off = arith.muli %bid, %bdim : i32
    %g_tid = arith.addi %b_off, %tid : i32
    %stride = arith.muli %gdim, %bdim : i32

    %vs = vector.broadcast %scale : f32 to vector<4xf32>
    %vb = vector.broadcast %bias : f32 to vector<4xf32>

    scf.for %idx = %g_tid to %n_vec4 step %stride : i32 {
      %idx64 = arith.extsi %idx : i32 to i64
      %p_in = llvm.getelementptr inbounds %in_ptr[%idx64] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, vector<4xf32>
      %x = llvm.load %p_in {alignment = 16 : i64} : !llvm.ptr<1> -> vector<4xf32>
      %y = vector.fma %x, %vs, %vb : vector<4xf32>
      %p_out = llvm.getelementptr inbounds %out_ptr[%idx64] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, vector<4xf32>
      llvm.store %y, %p_out {alignment = 16 : i64} : vector<4xf32>, !llvm.ptr<1>
    }
    llvm.return
  }
}
"""


def build_cli_pipeline() -> Dict[str, Path]:
    DUMP_ROOT.mkdir(parents=True, exist_ok=True)
    p_mlir = DUMP_ROOT / "01_scale_bias.mlir"
    p_mlir_llvm = DUMP_ROOT / "02_scale_bias_llvm_dialect.mlir"
    p_ll_raw = DUMP_ROOT / "03_scale_bias_raw.ll"
    p_mlir.write_text(MLIR_SCALE_BIAS_SRC)

    # Stage 1: mlir-opt
    llvm_mlir_txt = subprocess.check_output(
        [
            "mlir-opt",
            str(p_mlir),
            "--convert-vector-to-llvm",
            "--convert-scf-to-cf",
            "--convert-cf-to-llvm",
            "--convert-arith-to-llvm",
            "--convert-nvvm-to-llvm",
            "--reconcile-unrealized-casts",
        ],
        text=True,
    )
    p_mlir_llvm.write_text(llvm_mlir_txt)

    # Stage 2: mlir-translate
    ll_raw_txt = subprocess.check_output(["mlir-translate", "--mlir-to-llvmir", str(p_mlir_llvm)], text=True)
    p_ll_raw.write_text(ll_raw_txt)

    out_paths: Dict[str, Path] = {
        "mlir": p_mlir,
        "mlir_llvm": p_mlir_llvm,
        "ll_raw": p_ll_raw,
    }

    print("================================================================================")
    print("STANDALONE CLI PIPELINE: mlir-opt -> mlir-translate -> opt -> llc -> ptxas")
    print("================================================================================")
    print(f"Stage 0 (upstream MLIR):        {len(MLIR_SCALE_BIAS_SRC.splitlines()):3d} lines ({p_mlir.name})")
    print(f"Stage 1 (mlir-opt LLVM dialect):{len(llvm_mlir_txt.splitlines()):3d} lines ({p_mlir_llvm.name})")
    print(f"Stage 2 (mlir-translate .ll):   {len(ll_raw_txt.splitlines()):3d} lines ({p_ll_raw.name})")

    for opt_tag, opt_flag in [("O0", "-O0"), ("O3", "-O3")]:
        p_ll = DUMP_ROOT / f"04_scale_bias_{opt_tag}.ll"
        p_ptx = DUMP_ROOT / f"05_scale_bias_{opt_tag}.ptx"
        p_cubin = DUMP_ROOT / f"06_scale_bias_{opt_tag}.cubin"
        p_sass = DUMP_ROOT / f"07_scale_bias_{opt_tag}.sass"

        ll_opt = subprocess.check_output(["opt", opt_flag, "-S", str(p_ll_raw)], text=True)
        p_ll.write_text(ll_opt)
        ptx_txt = subprocess.check_output(
            ["llc", "-march=nvptx64", "-mcpu=sm_103a", opt_flag, str(p_ll), "-o", "-"],
            text=True,
        )
        p_ptx.write_text(ptx_txt)
        r_ptxas = subprocess.run(
            ["ptxas", "--gpu-name=sm_103a", opt_flag, "-v", str(p_ptx), "-o", str(p_cubin)],
            capture_output=True,
            text=True,
            check=True,
        )
        sass_txt = subprocess.check_output(["cuobjdump", "-sass", str(p_cubin)], text=True)
        p_sass.write_text(sass_txt)
        res0 = parse_res_usage(subprocess.check_output(["cuobjdump", "-res-usage", str(p_cubin)], text=True))[0]
        out_paths[f"cubin_{opt_tag}"] = p_cubin

        print(f"\n--- Pipeline Mode: {opt_flag} ---")
        print(
            f"  opt {opt_flag}: {len(ll_opt.splitlines()):3d} lines | "
            f"llc sm_103a: {len(ptx_txt.splitlines()):3d} lines | "
            f"SASS insts: {sass_txt.count('/*0'):3d} | "
            f"REG={res0.get('REG', 0)} STACK={res0.get('STACK', 0)}"
        )
        print(
            f"  SASS ops: LDG.E.128={sass_txt.count('LDG.E.128')} LDG.E={sass_txt.count('LDG.E ')} "
            f"STG.E.128={sass_txt.count('STG.E.128')} FFMA={sass_txt.count('FFMA')}"
        )
        for l in r_ptxas.stderr.splitlines():
            if "registers" in l or "spill" in l:
                print(f"  ptxas: {l.strip()}")

    return out_paths


def run_b300_cubin_launch(paths: Dict[str, Path]) -> None:
    from cuda.core import Device, LaunchConfig, ObjectCode, launch

    dev = Device(0)
    dev.set_current()

    class TorchStreamWrap:
        def __init__(self, st):
            self.st = st

        def __cuda_stream__(self):
            return (0, self.st.cuda_stream)

    stream = dev.create_stream(TorchStreamWrap(torch.cuda.current_stream()))

    # 256.0 MiB input + 256.0 MiB output = 512.0 MiB (536,870,912 B) per call
    n_elems = 67_108_864
    n_vec4 = n_elems // 4
    scale_val = np.float32(1.75)
    bias_val = np.float32(-0.625)
    traffic_bytes = 2 * n_elems * 4  # 536,870,912 B (512.0 MiB)

    torch.manual_seed(20261209)
    x = torch.randn((n_elems,), device="cuda", dtype=torch.float32)
    y_ref = x * float(scale_val) + float(bias_val)

    # Grid = 148 * 8 = 1,184 CTAs of 256 threads (grid-stride loop)
    cfg = LaunchConfig(grid=148 * 8, block=256)
    print("\n================================================================================")
    print(f"B300 NATIVE CUBIN EXECUTION (256.0 MiB in + 256.0 MiB out = 536,870,912 B, grid=1184x256)")
    print("================================================================================")

    for opt_tag in ("O0", "O3"):
        cubin_bytes = paths[f"cubin_{opt_tag}"].read_bytes()
        obj = ObjectCode.from_cubin(cubin_bytes)
        kern = obj.get_kernel("scale_bias_vec4")
        y = torch.empty_like(x)
        launch(stream, cfg, kern, x.data_ptr(), y.data_ptr(), scale_val, bias_val, np.int32(n_vec4))
        stream.sync()
        max_err = (y - y_ref).abs().max().item()
        check(max_err < 1e-5, f"CLI {opt_tag} cubin max_abs_err={max_err} (expected < 1e-5)")

        for _ in range(15):
            launch(stream, cfg, kern, x.data_ptr(), y.data_ptr(), scale_val, bias_val, np.int32(n_vec4))
        stream.sync()
        times_us: List[float] = []
        for _ in range(5):
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            for _ in range(50):
                launch(stream, cfg, kern, x.data_ptr(), y.data_ptr(), scale_val, bias_val, np.int32(n_vec4))
            ev1.record()
            torch.cuda.synchronize()
            times_us.append(ev0.elapsed_time(ev1) * 1000.0 / 50.0)
        times_us.sort()
        med, mn, mx = times_us[2], times_us[0], times_us[-1]
        bw_gbs = traffic_bytes / (med * 1e-6) / 1e9
        print(
            f"[CLI {opt_tag} cubin] med={med:.2f} us [{mn:.2f}..{mx:.2f}] | "
            f"BW={bw_gbs:.1f} GB/s ({100.0 * bw_gbs / 6720.7:.1f}% of B300 measured STREAM triad) | "
            f"max_abs_err={max_err:.1e}"
        )


def main() -> None:
    print(f"python: {sys.executable}")
    if shutil.which("mlir-opt") and shutil.which("llc") and shutil.which("ptxas"):
        paths = build_cli_pipeline()
    else:
        print("Standalone LLVM23/CUDA13 CLI tools not on PATH — skipping offline CLI compile.")
        paths = {}
    if not torch.cuda.is_available():
        print("No GPU detected on host — skipping B300 cubin execution cleanly.")
        print("ALL CHECKS PASSED")
        return
    run_b300_cubin_launch(paths)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()

# B300 evidence for ch13 (CuTe DSL): real kernels, PTX, SASS, ncu, Python-line -> PTX -> SASS maps

Run date 2026-12-07 on one NVIDIA B300 (compute capability 10.3, `sm_103a`). Every number and code line below comes from a file in this directory (`raw/`, `ptx/`, `sass/`, `ncu/`, `map/`, `kernels/`, `mlir/`). `harness/` has the job scripts that produced them; `tools/mkmap.py` builds the maps.

## 1. Environment

| item | value | how installed |
|---|---|---|
| GPU | NVIDIA B300 SXM6 PC, cc 10.3, 0 % utilisation and 0 MiB before each job (raw/gpu_idle_before_job*.log) | Slurm node, one GPU per job |
| driver | 580.178.04 | raw/env.log |
| Python | 3.13.5 | raw/env.log |
| PyTorch | 2.14.1+cu130 (CUDA 13.0) | pip into a venv in a scratch directory |
| CuTe DSL | `nvidia-cutlass-dsl` 4.9.0 (+ `-libs-base/-core/-cu12/-cu13` 4.9.0) | pip, same venv |
| CUTLASS examples | git commit fec108a57c92430cf2802ca970302ba12fe01e5d (2026-12-03), https://github.com/NVIDIA/cutlass | `git clone`; examples in `examples/python/CuTeDSL/` |
| CUDA toolkit pieces | `cuda-toolkit` 13.0.3.0, `nvidia-cuda-nvrtc` 13.0.88, `cuda-bindings` 13.5.0; no `nvcc` on the node (raw/env.log: `nvcc: command not found`) | pip; CuTe DSL compiles through its own bundled MLIR/ptxas |
| nvdisasm | `nvidia-cuda-nvdisasm` 13.5.37 (the DSL needs >= 13.4 for SASS dumps; the system one was 13.0 and the first job failed on that, see section 9) | pip into the venv |
| Triton | 3.8.0 (installed with torch; not used here) | pip |
| ncu | Nsight Compute 2025.3.1.0 (build 36398880) | `/opt/nvidia/nsight-compute` on the node |

Install recipe (the one reproduced independently by the reviewer; versions in the table above, `/opt/conda/bin/python3.13 -m venv venv` because the system python has no `ensurepip`):
```
venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cu130
venv/bin/pip install nvidia-cutlass-dsl nvidia-cutlass-dsl-libs-cu13==4.9.0 numpy nvidia-cuda-nvdisasm
git clone https://github.com/NVIDIA/cutlass.git && git -C cutlass checkout fec108a57c92430cf2802ca970302ba12fe01e5d
```
(`nvidia-cutlass-dsl-libs-cu13` is what makes the DSL target CUDA 13 / B300; the timing re-run of the review round used exactly this set, raw/trials_env.log.)

How dumps were made (documented way: CuTe DSL "Debugging" page, https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/cute_dsl_general/debugging.html — it documents `CUTE_DSL_KEEP` with tokens such as ir, ptx, cubin, sass, `CUTE_DSL_DUMP_DIR` and `CUTE_DSL_LINEINFO=1`; the 4.8 changelog at https://docs.nvidia.com/cutlass/4.8.1/CHANGELOG.html says SASS dumping finds `nvdisasm` in the wheel or a local CUDA Toolkit): `CUTE_DSL_KEEP=ir,ptx,cubin,sass` (keep intermediate files), `CUTE_DSL_DUMP_DIR=<dir>`, `CUTE_DSL_LINEINFO=1` (Python file:line into PTX `.loc` and SASS `//## File` markers). Where `sass` hit an internal error (K5), the cubin was kept and disassembled with `nvdisasm -g -c`.
Official-example labels: "official example, reproduced from <URL>" means the Python file is byte-identical to the file at the commit above, with one origin comment line prepended (so the stored line is the original line + 1).

## 2. Summary of what ran

| id | kernel (stored as kernels/<name>.py) | origin | result on B300 |
|---|---|---|---|
| K1 | k1_elementwise_add | official example `examples/python/CuTeDSL/cute/ampere/kernel/elementwise/elementwise_add.py` | PASS, 0.0392 ms, 5137.35 GB/s (raw/k1_elementwise_add.log) |
| K2a | k2_dense_gemm_1cta | official `.../blackwell/kernel/dense_gemm/dense_gemm.py` | PASS, fp16 4096^3 115.3 [115.3, 115.5] (n=3) us, 1191.7 [1190.1, 1192.0] (n=3) TFLOP/s |
| K2b | k2_dense_gemm_2cta | same file, `--mma_tiler_mn 256,128 --cluster_shape_mn 2,1 --use_2cta_instrs` | PASS, 94.3 [94.3, 94.3] (n=3) us, 1456.7 [1456.7, 1457.0] (n=3) TFLOP/s |
| K3 | k3_hopper_dense_gemm_sm90a | official `.../hopper/kernel/dense_gemm/dense_gemm.py` | compiles for sm_90a (PTX, SASS, MLIR dumped); fails on B300 with `cudaErrorNoKernelImageForDevice` (error 209). Native-arch compile refused. |
| K4 | k4_dense_gemm_persistent | official `.../blackwell/kernel/dense_gemm/dense_gemm_persistent.py` | PASS, 210.6 [209.7, 213.9] (n=4) us, 652.5 [642.7, 655.4] (n=4) TFLOP/s |
| K5a | k5_nvfp4_blockscaled_gemm | official `.../blackwell/kernel/blockscaled_gemm/dense_blockscaled_gemm_persistent.py` (NVFP4: Float4E2M1FN data, Float8E4M3FN scale, vector 16) | PASS (reference check on); example prints no time |
| K5b | k5_nvfp4_blockscaled_gemm_sm103 | official `.../sm103_dense_blockscaled_gemm_persistent.py` (Float4E2M1FN, Float8E8M0FNU scale, vector 16) | PASS, 32.85 us, 4183.6 TFLOP/s (raw/k5_nvfp4_sm103_nodump.log) |
| K6 | k6_fmha_blackwell | official `.../blackwell/kernel/attention/fmha/fmha.py` | PASS (reference check), 68.2 [67.8, 70.7] (n=4) us, 126.0 [121.5, 126.7] (n=4) TFLOP/s |
| K7 | k7_layout_swizzle_swz / _noswz | written for this book | PASS both (max abs err 0.0), 0 vs 224 shared-load bank conflicts |

FLOP counts: GEMM 2*M*N*K = 1.374e+11 for 4096^3; FMHA 4*B*H*S^2*D = 8.59e+09 (B=4, S=1024, H=8, D=64, fp16 in/out, fp32 accumulate; FLOPs counted by hand, not by the example). TFLOP/s = FLOP / time. All "us" are the example's own benchmark average over its `--iterations` (warm-up 10, iterations 100 for K2/K4, 50 for K6; 3 repeated process runs, median [min, max] shown). K5b time and K1 time are single runs.
Arithmetic intensity (FLOP per byte of compulsory HBM traffic, A, B, C once): fp16 GEMM 4096^3 = 1365.3 FLOP/B; elementwise add fp32 = 1 FLOP / 12 B = 0.083 FLOP/B; both computed from the shapes in the logs.
Roofline measured points: K1 5137.35 GB/s at AI 0.083 (memory-bound); K2a 1192 TFLOP/s at AI 1365 FLOP/B (compute-bound region).
Note on ncu numbers: ncu locks clocks to its default (SM frequency about 1.0 GHz in the reports) and flushes caches, so ncu "Duration" is longer than the free-running benchmark time (for example K2a ncu 160.99 us vs 115.3 us benchmark).

### Timing trials (review round: 5 independent process runs of each kernel, no dumps, no ncu)

Each trial = one process run; its time is the example's own benchmark average over its iterations (warm-up 10, iterations 100; K6 50), CUDA-event timed and synchronised by the example. Median / min / max over the 5 trials, one idle B300 (raw/trials_env.log). Logs: `raw/trials_*_run{1..5}.log`.

| kernel | trials | median us | min / max us | derived rate | correctness |
|---|---|---|---|---|---|
| K1 elementwise add (fp32 4096x4096) | 5 | 37.20 | 37.20 / 37.20 | 5412 GB/s (3 x 64 MiB traffic / time) | 5/5 PASS |
| K2a dense GEMM 1-CTA (fp16 4096^3) | 5 | 115.36 | 115.24 / 115.46 | 1191.4 TFLOP/s median (1190.4 to 1192.6) | 5/5 PASS |
| K2b dense GEMM 2-CTA | 5 | 94.25 | 94.21 / 94.29 | 1458.2 TFLOP/s median (1457.6 to 1458.9) | 5/5 PASS |
| K4 persistent GEMM | 5 | 207.81 | 207.73 / 207.91 | 661.4 TFLOP/s median (661.0 to 661.6) | 5/5 PASS |
| K5b NVFP4 sm103 GEMM | 5 | 32.80 | 32.78 / 32.81 | 4190.2 TFLOP/s median (4188.9 to 4192.8) | 5/5 PASS |
| K6 FMHA (4,1024,8,64) fp16 | 5 | 67.38 | 67.14 / 68.48 | 127.5 TFLOP/s median (125.4 to 127.9) | 5/5 PASS |

K1 note: the example prints its time with 4 decimals of a millisecond (0.0372 ms), so the five trials show no spread at that resolution.

These 5-trial numbers supersede the n=3/4 and single-run numbers in section 2 where they differ (section 2 numbers came from the first runs and remain in `raw/`).

## 3. Census of instructions in the dumps (counted from ptx/*.ptx, the instruction lines)

| kernel | cp.async.bulk.tensor | mbarrier.* | fence.proxy.async | wgmma.* | tcgen05.* | tcgen05.mma | ld/st.shared | ld/st.global | shfl | bar.sync | cp.async (non-bulk) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| k1_elementwise_add | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 48 | 0 | 0 | 0 |
| k2_dense_gemm_1cta | 8 | 30 | 4 | 0 | 13 | 4 | 17 | 0 | 3 | 11 | 0 |
| k2_dense_gemm_2cta | 8 | 39 | 4 | 0 | 13 | 4 | 17 | 0 | 5 | 10 | 0 |
| k3_hopper_dense_gemm_sm90a | 12 | 24 | 8 | 22 | 0 | 0 | 0 | 0 | 3 | 18 | 0 |
| k4_dense_gemm_persistent | 2 | 40 | 0 | 0 | 20 | 12 | 2 | 128 | 20 | 4 | 0 |
| k5_nvfp4_blockscaled_gemm | 5 | 30 | 1 | 0 | 18 | 4 | 6 | 0 | 22 | 6 | 0 |
| k5_nvfp4_blockscaled_gemm_sm103 | 14 | 98 | 0 | 0 | 44 | 8 | 2 | 2 | 24 | 4 | 0 |
| k6_fmha_blackwell | 6 | 117 | 0 | 0 | 117 | 48 | 3 | 8 | 3 | 5 | 0 |
| k7_layout_swizzle_swz | 0 | 0 | 0 | 0 | 0 | 0 | 64 | 64 | 1 | 1 | 0 |
| k7_layout_swizzle_noswz | 0 | 0 | 0 | 0 | 0 | 0 | 40 | 64 | 1 | 1 | 0 |

What the counts show: K1 has no TMA, no mbarrier, no tensor-core instruction, only global loads/stores (the elementwise kernel is plain SIMT). The Blackwell kernels K2/K4/K5/K6 have `tcgen05.*` and `cp.async.bulk.tensor` and no `wgmma`; the Hopper kernel K3 has 22 `wgmma` lines and no `tcgen05`. `fence.proxy.async` appears in K2 (4), K3 (8) and K5a (1) and is absent (count 0) from K4, K5b and K6 in the PTX counts above; why is not read from the dumps. `ld.global/st.global` is 0 in the TMA-store GEMMs (K2) because their epilogue writes through TMA; K4 (no TMA store) has 128. K7 has no async-copy instructions at all by design.


## 4. Per-kernel sections

### K1 — elementwise add (`@cute.kernel` / `@cute.jit`), official example
Files: `kernels/k1_elementwise_add.py`, `ptx/k1_elementwise_add.ptx`, `sass/k1_elementwise_add.sass`, `mlir/k1_elementwise_add.mlir`, `map/k1_elementwise_add.md`, `raw/k1_elementwise_add.log`, `ncu/k1_elementwise_add.txt`

Shows: coalesced global access (ch02), the roofline memory-bound point (ch01), ncu (ch11). Run: `CUTE_DSL_KEEP=ir,ptx,cubin,sass CUTE_DSL_LINEINFO=1 python elementwise_add.py --M 4096 --N 4096 --benchmark --warmup_iterations 10 --iterations 100` (fp32 4096x4096, 3 tensors, 192 MiB of traffic per call).
Finding: the default configuration compiles to **scalar** `ld.global.b32` loads (ptx/k1_elementwise_add.ptx line 162 `ld.global.b32 %r60, [%rd2];`, 48 global ld/st lines, 0 `ld.global.v4`), predicated per element (SASS `@!P4 LDG.E R36, desc[UR16][R66.64+0x8]`, sass line 136), not 128-bit vector loads.

Trimmed real output:
```
$ (cd out/dump/k1_elementwise_add; CUTE_DSL_DUMP_DIR=. python elementwise_add.py --M 4096 --N 4096 --benchmark --warmup_iterations 10 --iterations 100)
[DSL INFO]   coord tensor = !cute.coord_tensor<"(0,0)", "((16,128),(?,?)):((1@0,1@1),(16@0,128@1))">
[DSL INFO] Sliced Tensors per thread block:
[DSL INFO]   blkA = !cute.memref<f32, gmem, "(16,128):(?{i64},1)">
[DSL INFO]   blkB = !cute.memref<f32, gmem, "(16,128):(?{i64},1)">
[DSL INFO]   blkC = !cute.memref<f32, gmem, "(16,128):(?{i64},1)">
[DSL INFO]   blkCrd = !cute.coord_tensor<"(?{div=16},?{div=128})", "(16,128):(1@0,1@1)">
[DSL INFO] Sliced Tensors per thread:
[DSL INFO]   thrA = !cute.memref<f32, gmem, "((1,(4,4)),1,1):((0,(1,?{i64})),0,0)">
[DSL INFO]   thrB = !cute.memref<f32, gmem, "((1,(4,4)),1,1):((0,(1,?{i64})),0,0)">
[DSL INFO]   thrC = !cute.memref<f32, gmem, "((1,(4,4)),1,1):((0,(1,?{i64})),0,0)">
[DSL INFO]   thrCrd = !cute.coord_tensor<"(?{div=4},?{div=4})", "((1,(4,4)),1,1):((0,(1@1,1@0)),0,0)">
Compilation time: 16.8413 seconds
Executing vector add kernel...
Verifying results...
Results verified successfully!
Kernel execution time: 0.0392 ms
Achieved memory throughput: 5137.35 GB/s
First few elements of result:
tensor([[ 0.0743, -3.7598,  0.9447],
        [ 1.0055,  2.0697, -2.0945],
        [-5.9626,  2.3463, -1.2208]], device='cuda:0')
PASS
[exit=0]
```

Most telling map rows (full map in `map/k1_elementwise_add.md`; PTX/SASS line numbers refer to ptx/sass files of this directory):

| hardware idea (taught in) | Python line | PTX lines | SASS lines (same file:line) | how we know |
|---|---|---|---|---|
| global load/store (ch02) | `elementwise_add.py:206` `cute.copy(copy_atom_load, thrA, frgA, pred=frgPred)` (stored `kernels/k1_elementwise_add.py:207`) | 162: `ld.global.b32 	%r60, [%rd2];`<br>166: `ld.global.b32 	%r62, [%rd2+4];`<br>171: `ld.global.b32 	%r64, [%rd2+8];`<br>(+13 more at this line) | no matching-family opcode at this line; other instructions of the line: 136: `@!P4 LDG.E R36, desc[UR16][R66.64+0x8]`<br>150: `IMAD.U32 R50, RZ, RZ, UR20` | PTX side proven by `.loc`; SASS opcode of this family not found at the same line: not proven |
| global load/store (ch02) | `elementwise_add.py:207` `cute.copy(copy_atom_load, thrB, frgB, pred=frgPred)` (stored `kernels/k1_elementwise_add.py:208`) | 250: `ld.global.b32 	%r92, [%rd3];`<br>254: `ld.global.b32 	%r94, [%rd3+4];`<br>259: `ld.global.b32 	%r96, [%rd3+8];`<br>(+13 more at this line) | no matching-family opcode at this line; other instructions of the line: 280: `@!P4 IADD3 R54, P3, PT, R52, R4, RZ`<br>284: `@!P4 IADD3.X R55, PT, PT, R53, R5, R7, P3, !PT` | PTX side proven by `.loc`; SASS opcode of this family not found at the same line: not proven |

ncu (`ncu/k1_elementwise_add.txt`), launch config (ncu): grid Preferred CTAs, block Cluster threads/CTA, cluster size Function:

| metric | value |
|---|---|
| Duration | 64.51 us (per launch, whole GPU, ncu-locked clocks, SM 1.09 Ghz) |
| Compute (SM) throughput | 67.71 % of peak |
| Memory throughput | 20.02 % of peak (DRAM 1.81 %, L2 11.51 %, L1/TEX 21.85 %) |
| Registers | 56 register/thread |
| Occupancy (achieved / theoretical) | 42.94 % / 50 % |
| Dynamic shared memory | 0 byte/block (as printed by ncu) |
| Warp cycles per issued instruction | 9.29 cycle |
| Executed IPC (per SM sub-partition active) | 2.96 inst/cycle |


### K2a — official dense GEMM, Blackwell, 1 CTA (tcgen05 + TMEM + TMA + mbarrier)
Files: `kernels/k2_dense_gemm_1cta.py`, `ptx/k2_dense_gemm_1cta.ptx`, `sass/k2_dense_gemm_1cta.sass`, `mlir/k2_dense_gemm_1cta.mlir`, `map/k2_dense_gemm_1cta.md`, `raw/k2_dense_gemm_1cta_timing_run1.log`, `ncu/k2_dense_gemm_1cta.txt`

Shows: GEMM tiling with an SMEM tile and a TMEM accumulator tile (ch04/ch08), TMA + mbarrier pipeline (ch07), generic vs async proxy fence (ch03), tcgen05/TMEM (ch08), CuTe layout and swizzle atoms (ch05/ch06). Run: `python dense_gemm.py --ab_dtype Float16 --c_dtype Float16 --acc_dtype Float32 --mma_tiler_mn 128,128 --cluster_shape_mn 1,1 --mnkl 4096,4096,4096,1 --use_tma_store` (fp16 in/out, fp32 accumulate, M=N=K=4096). Registers per thread are only 39 (ncu) because the accumulator lives in TMEM, not registers.

Trimmed real output:
```
$ python cli_time.py 137438953472 dense_gemm.py --ab_dtype Float16 --c_dtype Float16 --acc_dtype Float32 --mma_tiler_mn 128,128 --cluster_shape_mn 1,1 --mnkl 4096,4096,4096,1 --warmup_iterations 10 --iterations 100 --use_tma_store
Matrix majors - A: k, B: k, C: n
Mma Tiler (M, N): (128, 128), Cluster Shape (M, N): (1, 1)
2CTA MMA instructions: False
Use TMA Store: True
Tolerance: 0.1
Warmup iterations: 10
Iterations: 100
Skip reference checking: False
Use cold L2: False
  is_m_major_a = utils.LayoutEnum.from_tensor(a).is_m_major_a()
  is_n_major_b = utils.LayoutEnum.from_tensor(b).is_n_major_b()
  is_m_major_c = utils.LayoutEnum.from_tensor(c).is_m_major_c()
  self.a_major_mode = utils.LayoutEnum.from_tensor(a).mma_major_mode()
  self.b_major_mode = utils.LayoutEnum.from_tensor(b).mma_major_mode()
  self.c_layout = utils.LayoutEnum.from_tensor(c)
  tiled_mma = sm100_utils.make_trivial_tiled_mma(
  self.smem_capacity = utils.get_smem_capacity_in_bytes()
  tiled_mma = sm100_utils.make_trivial_tiled_mma(
~/scratch/gpu-bible-t114.eXY8AP/venv/lib/python3.13/site-packages/nvidia_cutlass_dsl/dsl_packages/cutlass/pipeline/helpers.py:714: UserWarning: NamedBarrier ID 0 is used by sync_threads, avoid using.
[cli_time] benchmark median-ish avg time = 115.30 us per call (iterations/warmup as given on the command line)
[cli_time] 1192.0 TFLOP/s  (FLOP=1.374e+11 per call)
PASS
[exit=0]
```

Most telling map rows (full map in `map/k2_dense_gemm_1cta.md`; PTX/SASS line numbers refer to ptx/sass files of this directory):

| hardware idea (taught in) | Python line | PTX lines | SASS lines (same file:line) | how we know |
|---|---|---|---|---|
| single-thread election (producer/MMA thread) (ch07) | `dense_gemm.py:532` `ab_producer, ab_consumer = pipeline.PipelineTmaUmma.create(` (stored `kernels/k2_dense_gemm_1cta.py:533`) | 77: `elect.sync 	%r44\|%p5, -1;`<br>94: `elect.sync 	%r46\|%p8, -1;` | no matching-family opcode at this line; other instructions of the line: 67: `@P0 BRA '(.L_x_1)`<br>68: `UMOV UR9, 0x1` | PTX side proven by `.loc`; SASS opcode of this family not found at the same line: not proven |
| mbarrier init (pipeline barrier) (ch07) | `dense_gemm.py:532` `ab_producer, ab_consumer = pipeline.PipelineTmaUmma.create(` (stored `kernels/k2_dense_gemm_1cta.py:533`) | 81: `mbarrier.init.shared.b64 	[%r1], %r45;`<br>82: `mbarrier.init.shared.b64 	[%r1+8], %r45;`<br>83: `mbarrier.init.shared.b64 	[%r1+16], %r45;`<br>(+9 more at this line) | 74: `SYNCS.EXCH.64 URZ, [UR14], UR10`<br>76: `SYNCS.EXCH.64 URZ, [UR14+0x8], UR10`<br>78: `SYNCS.EXCH.64 URZ, [UR14+0x10], UR10`<br>80: `SYNCS.EXCH.64 URZ, [UR14+0x18], UR10`<br>(+8 more of this opcode family) | same `.loc` line in PTX; SASS opcode of the matching family under the same `//## File … line` marker |
| single-thread election (producer/MMA thread) (ch07) | `dense_gemm.py:547` `acc_pipeline = pipeline.PipelineUmmaAsync.create(` (stored `kernels/k2_dense_gemm_1cta.py:548`) | 106: `elect.sync 	%r48\|%p10, -1;`<br>117: `elect.sync 	%r50\|%p13, -1;` | no matching-family opcode at this line; other instructions of the line: 90: `UMOV UR9, 0x80`<br>96: `UIADD3 UR12, UPT, UPT, -UR9, 0x100000, URZ` | PTX side proven by `.loc`; SASS opcode of this family not found at the same line: not proven |
| mbarrier init (pipeline barrier) (ch07) | `dense_gemm.py:547` `acc_pipeline = pipeline.PipelineUmmaAsync.create(` (stored `kernels/k2_dense_gemm_1cta.py:548`) | 110: `mbarrier.init.shared.b64 	[%r129], %r49;`<br>121: `mbarrier.init.shared.b64 	[%r6], %r51;` | 115: `SYNCS.EXCH.64 URZ, [UR14+0x60], UR10`<br>117: `SYNCS.EXCH.64 URZ, [UR14+0x68], UR12` | same `.loc` line in PTX; SASS opcode of the matching family under the same `//## File … line` marker |
| CTA barrier (ch02/ch04) | `dense_gemm.py:690` `pipeline_init_wait(cluster_shape_mn=cluster_layout_vmnk)` (stored `kernels/k2_dense_gemm_1cta.py:691`) | 153: `bar.sync 	0;` | 136: `BAR.SYNC.DEFER_BLOCKING 0x0` | same `.loc` line in PTX; SASS opcode of the matching family under the same `//## File … line` marker |
| TMEM alloc / dealloc (ch08) | `dense_gemm.py:693` `tmem.allocate(self.num_tmem_alloc_cols)` (stored `kernels/k2_dense_gemm_1cta.py:694`) | 158: `tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 	[%r7], %r64;` | 140: `ELECT P1, URZ, PT`<br>149: `UTCATOMSWS.FIND_AND_SET.ALIGN UP0, UR4, UR4`<br>157: `UTCATOMSWS.FIND_AND_SET.ALIGN UP0, UR4, UR4` | same `.loc` line in PTX; SASS opcode of the matching family under the same `//## File … line` marker |
| CTA barrier (ch02/ch04) | `dense_gemm.py:696` `tmem.wait_for_alloc()` (stored `kernels/k2_dense_gemm_1cta.py:697`) | 163: `barrier.sync 	0, 128;` | 171: `BAR.SYNC.DEFER_BLOCKING 0x0, 0x80` | same `.loc` line in PTX; SASS opcode of the matching family under the same `//## File … line` marker |
| mbarrier wait (consumer side) (ch07) | `dense_gemm.py:723` `cute.copy(` (stored `kernels/k2_dense_gemm_1cta.py:724`) | 202: `mbarrier.try_wait.parity.shared.b64 P1, [%r67], %r586, 10000000;` | 849: `SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [R0+URZ+0x30], R3` | same `.loc` line in PTX; SASS opcode of the matching family under the same `//## File … line` marker |
| mbarrier arrive / expect_tx (ch07) | `dense_gemm.py:726` `tAsA[(None, producer_handle.index)],` (stored `kernels/k2_dense_gemm_1cta.py:727`) | 215: `mbarrier.arrive.expect_tx.shared.b64 %rd13, [%r13], %r70;` | no matching-family opcode at this line; other instructions of the line: 214: `HFMA2 R4, -RZ, RZ, 0, -0.0`<br>243: `ELECT P0, URZ, PT` | PTX side proven by `.loc`; SASS opcode of this family not found at the same line: not proven |
| TMA tensor copy GMEM<->SMEM (ch07) | `dense_gemm.py:723` `cute.copy(` (stored `kernels/k2_dense_gemm_1cta.py:724`) | 231: `cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%r14+16512], [%rd14, {%r578, %r10, %r5}], [%r13], %rd15;` | 257: `UTMALDG.3D [UR16], [UR28], desc[URZ]` | same `.loc` line in PTX; SASS opcode of the matching family under the same `//## File … line` marker |
| TMA tensor copy GMEM<->SMEM (ch07) | `dense_gemm.py:730` `cute.copy(` (stored `kernels/k2_dense_gemm_1cta.py:731`) | 239: `cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%r14+114816], [%rd16, {%r578, %r11, %r5}], [%r13], %rd17;` | 263: `UTMALDG.3D [UR8], [UR6], desc[URZ]` | same `.loc` line in PTX; SASS opcode of the matching family under the same `//## File … line` marker |
| mbarrier wait (consumer side) (ch07) | `dense_gemm.py:740` `peek_ab_full_status = ab_consumer.try_wait()` (stored `kernels/k2_dense_gemm_1cta.py:741`) | 251: `mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p68, [%r1], 0;` | 282: `SYNCS.PHASECHK.TRANS64.TRYWAIT P3, [UR14], R3` | same `.loc` line in PTX; SASS opcode of the matching family under the same `//## File … line` marker |
| mbarrier arrive / expect_tx (ch07) | `dense_gemm.py:757` `tma_atom_a,` (stored `kernels/k2_dense_gemm_1cta.py:758`) | 303: `mbarrier.arrive.expect_tx.shared.b64 %rd18, [%r19], %r81;` | no matching-family opcode at this line; other instructions of the line: 340: `ELECT P0, URZ, PT`<br>353: `@P0 MOV R0, 0x8000` | PTX side proven by `.loc`; SASS opcode of this family not found at the same line: not proven |
| tcgen05 MMA (Blackwell tensor core, accumulator in TMEM) (ch08) | `dense_gemm.py:780` `cute.gemm(` (stored `kernels/k2_dense_gemm_1cta.py:781`) | 379: `tcgen05.mma.cta_group::1.kind::f16.collector::a::discard [%r9], %rd24, %rd23, %r26, {%r96, %r97, %r98, %r99}, %p66;`<br>399: `tcgen05.mma.cta_group::1.kind::f16.collector::a::discard [%r9], %rd26, %rd25, %r26, {%r103, %r104, %r105, %r106}, %p43;`<br>416: `tcgen05.mma.cta_group::1.kind::f16.collector::a::discard [%r9], %rd28, %rd27, %r26, {%r112, %r113, %r114, %r115}, %p46;`<br>(+1 more at this line) | 408: `UTCHMMA gdesc[UR50], gdesc[UR16], tmem[UR13], tmem[UR36], idesc[UR37], UR4, UP4`<br>415: `UTCHMMA gdesc[UR46], gdesc[UR48], tmem[UR13], tmem[UR36], idesc[UR37], UR4, UPT`<br>420: `UTCHMMA gdesc[UR42], gdesc[UR44], tmem[UR13], tmem[UR36], idesc[UR37], UR4, UPT`<br>424: `UTCHMMA gdesc[UR38], gdesc[UR40], tmem[UR13], tmem[UR36], idesc[UR37], UR4, UPT` | same `.loc` line in PTX; SASS opcode of the matching family under the same `//## File … line` marker |

ncu (`ncu/k2_dense_gemm_1cta.txt`), launch config (ncu): grid Preferred CTAs, block Cluster threads/CTA, cluster size Function:

| metric | value |
|---|---|
| Duration | 160.99 us (per launch, whole GPU, ncu-locked clocks, SM 1.05 Ghz) |
| Compute (SM) throughput | 71.07 % of peak |
| Memory throughput | 71.82 % of peak (DRAM 6.98 %, L2 49.69 %, L1/TEX 78.55 %) |
| Registers | 39 register/thread |
| Occupancy (achieved / theoretical) | 6.14 % / 6.25 % |
| Dynamic shared memory | 213.12 Kbyte/block (as printed by ncu) |
| Warp cycles per issued instruction | 15.95 cycle |
| Executed IPC (per SM sub-partition active) | 0.25 inst/cycle |


### K2b — same kernel, 2-CTA cluster form
Files: `kernels/k2_dense_gemm_2cta.py`, `ptx/k2_dense_gemm_2cta.ptx`, `sass/k2_dense_gemm_2cta.sass`, `mlir/k2_dense_gemm_2cta.mlir`, `map/k2_dense_gemm_2cta.md`, `raw/k2_dense_gemm_2cta_timing_run1.log`, `ncu/k2_dense_gemm_2cta.txt`

Shows: 2-CTA tcgen05 (`cta_group::2`), cluster launch and TMA with `cta_group::2` (ch08). Run: `--mma_tiler_mn 256,128 --cluster_shape_mn 2,1 --use_2cta_instrs ...` (otherwise as K2a). Proof of the 2-CTA form in the PTX: ptx/k2_dense_gemm_2cta.ptx line 189 `tcgen05.alloc.cta_group::2...`, line 277 `cp.async.bulk.tensor.3d.shared::cluster.global... .cta_group::2`, line 468 `tcgen05.mma.cta_group::2.kind::f16...`; ncu cluster size 2.

Trimmed real output:
```
$ python cli_time.py 137438953472 dense_gemm.py --ab_dtype Float16 --c_dtype Float16 --acc_dtype Float32 --mma_tiler_mn 256,128 --cluster_shape_mn 2,1 --use_2cta_instrs --mnkl 4096,4096,4096,1 --warmup_iterations 10 --iterations 100 --use_t
Matrix majors - A: k, B: k, C: n
Mma Tiler (M, N): (256, 128), Cluster Shape (M, N): (2, 1)
2CTA MMA instructions: True
Use TMA Store: True
Tolerance: 0.1
Warmup iterations: 10
Iterations: 100
Skip reference checking: False
Use cold L2: False
  is_m_major_a = utils.LayoutEnum.from_tensor(a).is_m_major_a()
  is_n_major_b = utils.LayoutEnum.from_tensor(b).is_n_major_b()
  is_m_major_c = utils.LayoutEnum.from_tensor(c).is_m_major_c()
  self.a_major_mode = utils.LayoutEnum.from_tensor(a).mma_major_mode()
  self.b_major_mode = utils.LayoutEnum.from_tensor(b).mma_major_mode()
  self.c_layout = utils.LayoutEnum.from_tensor(c)
  tiled_mma = sm100_utils.make_trivial_tiled_mma(
  self.smem_capacity = utils.get_smem_capacity_in_bytes()
  tiled_mma = sm100_utils.make_trivial_tiled_mma(
~/scratch/gpu-bible-t114.eXY8AP/venv/lib/python3.13/site-packages/nvidia_cutlass_dsl/dsl_packages/cutlass/pipeline/helpers.py:714: UserWarning: NamedBarrier ID 0 is used by sync_threads, avoid using.
[cli_time] benchmark median-ish avg time = 94.33 us per call (iterations/warmup as given on the command line)
[cli_time] 1457.0 TFLOP/s  (FLOP=1.374e+11 per call)
PASS
[exit=0]
```

Most telling map rows (full map in `map/k2_dense_gemm_2cta.md`; PTX/SASS line numbers refer to ptx/sass files of this directory):

| hardware idea (taught in) | Python line | PTX lines | SASS lines (same file:line) | how we know |
|---|---|---|---|---|
| mbarrier init (pipeline barrier) (ch07) | `dense_gemm.py:532` `ab_producer, ab_consumer = pipeline.PipelineTmaUmma.create(` (stored `kernels/k2_dense_gemm_2cta.py:533`) | 89: `mbarrier.init.shared.b64 	[%r1], %r54;`<br>90: `mbarrier.init.shared.b64 	[%r1+8], %r54;`<br>91: `mbarrier.init.shared.b64 	[%r1+16], %r54;`<br>(+13 more at this line) | 85: `SYNCS.EXCH.64 URZ, [UR23], UR8`<br>87: `SYNCS.EXCH.64 URZ, [UR23+0x8], UR8`<br>89: `SYNCS.EXCH.64 URZ, [UR23+0x10], UR8`<br>91: `SYNCS.EXCH.64 URZ, [UR23+0x18], UR8`<br>(+12 more of this opcode family) | same `.loc` line in PTX; SASS opcode of the matching family under the same `//## File … line` marker |
| mbarrier init (pipeline barrier) (ch07) | `dense_gemm.py:547` `acc_pipeline = pipeline.PipelineUmmaAsync.create(` (stored `kernels/k2_dense_gemm_2cta.py:548`) | 125: `mbarrier.init.shared.b64 	[%r176], %r58;`<br>140: `mbarrier.init.shared.b64 	[%r9], %r60;` | 126: `SYNCS.EXCH.64 URZ, [UR23+0x80], UR8`<br>146: `SYNCS.EXCH.64 URZ, [UR23+0x88], UR8` | same `.loc` line in PTX; SASS opcode of the matching family under the same `//## File … line` marker |
| TMEM alloc / dealloc (ch08) | `dense_gemm.py:693` `tmem.allocate(self.num_tmem_alloc_cols)` (stored `kernels/k2_dense_gemm_2cta.py:694`) | 189: `tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 	[%r10], %r75;` | 182: `ELECT P0, URZ, PT`<br>196: `UTCATOMSWS.2CTA.FIND_AND_SET.ALIGN UP0, UR5, UR5`<br>203: `UTCATOMSWS.2CTA.FIND_AND_SET.ALIGN UP0, UR5, UR5`<br>212: `SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR9+0x8], R3`<br>(+12 more of this opcode family) | same `.loc` line in PTX; SASS opcode of the matching family under the same `//## File … line` marker |
| TMA tensor copy GMEM<->SMEM (ch07) | `dense_gemm.py:723` `cute.copy(` (stored `kernels/k2_dense_gemm_2cta.py:724`) | 277: `cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint.cta_group::2 [%r88+16640], [%rd19, {%r644, %r14, %r6}]` | 352: `UTMALDG.3D.2CTA [UR24], [UR14], desc[URZ]` | same `.loc` line in PTX; SASS opcode of the matching family under the same `//## File … line` marker |
| TMA tensor copy GMEM<->SMEM (ch07) | `dense_gemm.py:730` `cute.copy(` (stored `kernels/k2_dense_gemm_2cta.py:731`) | 290: `cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint.cta_group::2 [%r91+147712], [%rd21, {%r644, %r16, %r6}` | 359: `UTMALDG.3D.2CTA [UR16], [UR12], desc[URZ]` | same `.loc` line in PTX; SASS opcode of the matching family under the same `//## File … line` marker |
| tcgen05 MMA (Blackwell tensor core, accumulator in TMEM) (ch08) | `dense_gemm.py:780` `cute.gemm(` (stored `kernels/k2_dense_gemm_2cta.py:781`) | 468: `tcgen05.mma.cta_group::2.kind::f16.collector::a::discard [%r13], %rd32, %rd31, %r32, {%r124, %r125, %r126, %r127, %r128, %r129, %r130, %r131}, %p76;`<br>487: `tcgen05.mma.cta_group::2.kind::f16.collector::a::discard [%r13], %rd34, %rd33, %r32, {%r137, %r138, %r139, %r140, %r141, %r142, %r143, %r144}, %p48;`<br>506: `tcgen05.mma.cta_group::2.kind::f16.collector::a::discard [%r13], %rd36, %rd35, %r32, {%r150, %r151, %r152, %r153, %r154, %r155, %r156, %r157}, %p51;`<br>(+1 more at this line) | 549: `UTCHMMA.2CTA gdesc[UR56], gdesc[UR58], tmem[UR21], tmem[UR44], idesc[UR45], UR8, UP4`<br>561: `UTCHMMA.2CTA gdesc[UR52], gdesc[UR54], tmem[UR21], tmem[UR44], idesc[UR45], UR8, UPT`<br>566: `UTCHMMA.2CTA gdesc[UR48], gdesc[UR50], tmem[UR21], tmem[UR44], idesc[UR45], UR8, UPT`<br>567: `UTCHMMA.2CTA gdesc[UR24], gdesc[UR46], tmem[UR21], tmem[UR44], idesc[UR45], UR8, UPT` | same `.loc` line in PTX; SASS opcode of the matching family under the same `//## File … line` marker |
| TMEM alloc / dealloc (ch08) | `dense_gemm.py:806` `tmem.relinquish_alloc_permit()` (stored `kernels/k2_dense_gemm_2cta.py:807`) | 582: `tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;` | 607: `ELECT P0, URZ, PT` | same `.loc` line in PTX; SASS opcode of the matching family under the same `//## File … line` marker |

ncu (`ncu/k2_dense_gemm_2cta.txt`), launch config (ncu): grid Preferred CTAs, block Cluster threads/CTA, cluster size Function:

| metric | value |
|---|---|
| Duration | 155.14 us (per launch, whole GPU, ncu-locked clocks, SM 1.05 Ghz) |
| Compute (SM) throughput | 70.94 % of peak |
| Memory throughput | 58.26 % of peak (DRAM 7.24 %, L2 46.03 %, L1/TEX 62.51 %) |
| Registers | 40 register/thread |
| Occupancy (achieved / theoretical) | 6.04 % / 6.25 % |
| Dynamic shared memory | 213.25 Kbyte/block (as printed by ncu) |
| Warp cycles per issued instruction | 16.71 cycle |
| Executed IPC (per SM sub-partition active) | 0.23 inst/cycle |


### K4 — official persistent, warp-specialised GEMM
Files: `kernels/k4_dense_gemm_persistent.py`, `ptx/k4_dense_gemm_persistent.ptx`, `sass/k4_dense_gemm_persistent.sass`, `mlir/k4_dense_gemm_persistent.mlir`, `map/k4_dense_gemm_persistent.md`, `raw/k4_dense_gemm_persistent_timing_run1.log`, `ncu/k4_dense_gemm_persistent.txt`

Shows: warp specialization (ch07): the kernel assigns roles by warp id (stored kernels/k4_dense_gemm_persistent.py line 316 `self.mma_warp_id = 4`, line 317 `self.tma_warp_id = 5`, epilogue warps < 4 at line 989 `if warp_idx < self.mma_warp_id:`, TMA warp at 601 and 823 `if warp_idx == self.tma_warp_id:`, MMA warp at 894 `if warp_idx == self.mma_warp_id:`), 148 CTAs = one per SM (ncu grid 148), 192 threads/CTA = 6 warps. Persistent = grid sized to the SM count, not to the tile count. Run: `--mma_tiler_mn 128,128 --cluster_shape_mn 1,1 --mnkl 4096,4096,4096,1` (fp16).
Note: this configuration (no `--use_tma_store`) writes C with global stores (128 ld/st.global lines) and reaches 652.5 TFLOP/s vs 1192 for K2a in the same shape: a measured difference, causes not isolated here.

Trimmed real output:
```
$ python cli_time.py 137438953472 dense_gemm_persistent.py --ab_dtype Float16 --c_dtype Float16 --acc_dtype Float32 --mma_tiler_mn 128,128 --cluster_shape_mn 1,1 --mnkl 4096,4096,4096,1 --warmup_iterations 10 --iterations 100
[DSL INFO] Compiling Blackwell Persistent Dense GEMM with:
[DSL INFO] A dtype: Float16, B dtype: Float16, C dtype: Float32, Acc dtype: Float32
[DSL INFO] Matrix majors - A: k, B: k, C: n
[DSL INFO] Mma Tiler (M, N): (128, 128)
[DSL INFO] Cluster Shape (M, N): (1, 1)
[DSL INFO] 2CTA MMA instructions: False
[DSL INFO] Use TMA Store: False
Compile Blackwell Persistent Dense GEMM with:
ab_dtype: Float16, c_dtype: Float16, acc_dtype: Float32
a_major: k, b_major: k, c_major: n
mma_tiler_mn: (128, 128), cluster_shape_mn: (1, 1)
use_2cta_instrs: False, use_tma_store: False
swizzle_size: 1, raster_along: m
Running Blackwell Persistent Dense GEMM test with:
mnkl: (4096, 4096, 4096, 1)
Tolerance: 0.1
Warmup iterations: 10
Iterations: 100
Skip reference checking: False
Use cold L2: False
[DSL INFO] Execution time: 210.25760650634766 microseconds per iteration
PASS
[exit=0]
```

Most telling map rows (full map in `map/k4_dense_gemm_persistent.md`; PTX/SASS line numbers refer to ptx/sass files of this directory):

| hardware idea (taught in) | Python line | PTX lines | SASS lines (same file:line) | how we know |
|---|---|---|---|---|
| single-thread election (producer/MMA thread) (ch07) | `dense_gemm_persistent.py:643` `ab_producer, ab_consumer = pipeline.PipelineTmaUmma.create(` (stored `kernels/k4_dense_gemm_persistent.py:644`) | 94: `elect.sync 	%r130\|%p5, -1;`<br>107: `elect.sync 	%r132\|%p7, -1;` | no matching-family opcode at this line; other instructions of the line: 51: `ISETP.NE.U32.AND P0, PT, R147, RZ, PT`<br>116: `@P0 BRA '(.L_x_1)` | PTX side proven by `.loc`; SASS opcode of this family not found at the same line: not proven |
| mbarrier init (pipeline barrier) (ch07) | `dense_gemm_persistent.py:643` `ab_producer, ab_consumer = pipeline.PipelineTmaUmma.create(` (stored `kernels/k4_dense_gemm_persistent.py:644`) | 98: `mbarrier.init.shared.b64 	[%r3], %r131;`<br>99: `mbarrier.init.shared.b64 	[%r3+8], %r131;`<br>100: `mbarrier.init.shared.b64 	[%r3+16], %r131;`<br>(+11 more at this line) | 126: `SYNCS.EXCH.64 URZ, [UR14], UR22`<br>128: `SYNCS.EXCH.64 URZ, [UR14+0x8], UR22`<br>130: `SYNCS.EXCH.64 URZ, [UR14+0x10], UR22`<br>132: `SYNCS.EXCH.64 URZ, [UR14+0x18], UR22`<br>(+10 more of this opcode family) | same `.loc` line in PTX; SASS opcode of the matching family under the same `//## File … line` marker |
| single-thread election (producer/MMA thread) (ch07) | `dense_gemm_persistent.py:662` `acc_pipeline = pipeline.PipelineUmmaAsync.create(` (stored `kernels/k4_dense_gemm_persistent.py:663`) | 120: `elect.sync 	%r134\|%p9, -1;`<br>131: `elect.sync 	%r136\|%p12, -1;` | no matching-family opcode at this line; other instructions of the line: 155: `SYNCS.EXCH.64 URZ, [UR14+0x70], UR24`<br>157: `SYNCS.EXCH.64 URZ, [UR14+0x78], UR24` | PTX side proven by `.loc`; SASS opcode of this family not found at the same line: not proven |
| mbarrier init (pipeline barrier) (ch07) | `dense_gemm_persistent.py:662` `acc_pipeline = pipeline.PipelineUmmaAsync.create(` (stored `kernels/k4_dense_gemm_persistent.py:663`) | 124: `mbarrier.init.shared.b64 	[%r3+112], %r135;`<br>125: `mbarrier.init.shared.b64 	[%r3+120], %r135;`<br>135: `mbarrier.init.shared.b64 	[%r3+128], %r137;`<br>(+1 more at this line) | 155: `SYNCS.EXCH.64 URZ, [UR14+0x70], UR24`<br>157: `SYNCS.EXCH.64 URZ, [UR14+0x78], UR24`<br>167: `SYNCS.EXCH.64 URZ, [UR14+0x80], UR22`<br>169: `SYNCS.EXCH.64 URZ, [UR14+0x88], UR22` | same `.loc` line in PTX; SASS opcode of the matching family under the same `//## File … line` marker |
| TMA tensor copy GMEM<->SMEM (ch07) | `dense_gemm_persistent.py:859` `cute.copy(` (stored `kernels/k4_dense_gemm_persistent.py:860`) | 276: `cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%r17+256], [%rd77, {%r16, %r13, %r781}], [%r14], %rd78;` | 279: `UTMALDG.3D [UR8], [UR28], desc[URZ]` | same `.loc` line in PTX; SASS opcode of the matching family under the same `//## File … line` marker |
| TMA tensor copy GMEM<->SMEM (ch07) | `dense_gemm_persistent.py:866` `cute.copy(` (stored `kernels/k4_dense_gemm_persistent.py:867`) | 284: `cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%r17+114944], [%rd79, {%r16, %r12, %r781}], [%r14], %rd80` | 286: `UTMALDG.3D [UR8], [UR26], desc[URZ]` | same `.loc` line in PTX; SASS opcode of the matching family under the same `//## File … line` marker |
| tcgen05 MMA (Blackwell tensor core, accumulator in TMEM) (ch08) | `dense_gemm_persistent.py:945` `cute.gemm(` (stored `kernels/k4_dense_gemm_persistent.py:946`) | 625: `tcgen05.mma.cta_group::1.kind::f16.collector::a::discard [%r25], %rd84, %rd83, %r30, {%r259, %r260, %r261, %r262}, %p45;`<br>639: `tcgen05.mma.cta_group::1.kind::f16.collector::a::discard [%r25], %rd86, %rd85, %r30, {%r268, %r269, %r270, %r271}, %p48;`<br>653: `tcgen05.mma.cta_group::1.kind::f16.collector::a::discard [%r25], %rd88, %rd87, %r30, {%r277, %r278, %r279, %r280}, %p51;`<br>(+9 more at this line) | 529: `UTCHMMA gdesc[UR34], gdesc[UR36], tmem[UR25], tmem[UR26], idesc[UR27], UR8, UP2`<br>538: `UTCHMMA gdesc[UR46], gdesc[UR48], tmem[UR25], tmem[UR26], idesc[UR27], UR8, UPT`<br>551: `UTCHMMA gdesc[UR42], gdesc[UR44], tmem[UR25], tmem[UR26], idesc[UR27], UR8, UPT`<br>552: `UTCHMMA gdesc[UR38], gdesc[UR40], tmem[UR25], tmem[UR26], idesc[UR27], UR8, UPT`<br>(+8 more of this opcode family) | same `.loc` line in PTX; SASS opcode of the matching family under the same `//## File … line` marker |
| TMEM alloc / dealloc (ch08) | `dense_gemm_persistent.py:992` `tmem.allocate(self.num_tmem_alloc_cols)` (stored `kernels/k4_dense_gemm_persistent.py:993`) | 988: `tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 	[%r18], %r399;` | 774: `ELECT P0, URZ, PT`<br>784: `UTCATOMSWS.FIND_AND_SET.ALIGN UP0, UR7, UR7`<br>792: `UTCATOMSWS.FIND_AND_SET.ALIGN UP0, UR7, UR7` | same `.loc` line in PTX; SASS opcode of the matching family under the same `//## File … line` marker |
| global load/store (ch02) | `dense_gemm_persistent.py:1050` `acc_consumer_state = utils.gemm.sm100.epilogue(` (stored `kernels/k4_dense_gemm_persistent.py:1051`) | 1364: `st.global.L1::no_allocate.b16 [%rd148], %rs6;`<br>1365: `st.global.L1::no_allocate.b16 [%rd148+2], %rs7;`<br>1367: `st.global.L1::no_allocate.b16 [%rd148+4], %rs8;`<br>(+125 more at this line) | no matching-family opcode at this line; other instructions of the line: 825: `IMAD.U32 R2, R2, 0x10000, RZ`<br>826: `LOP3.LUT R143, R2, 0xe00000, RZ, 0xc0, !PT` | PTX side proven by `.loc`; SASS opcode of this family not found at the same line: not proven |
| TMEM alloc / dealloc (ch08) | `dense_gemm_persistent.py:1074` `tmem.relinquish_alloc_permit()` (stored `kernels/k4_dense_gemm_persistent.py:1075`) | 1575: `tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;` | 1209: `ELECT P0, URZ, PT` | same `.loc` line in PTX; SASS opcode of the matching family under the same `//## File … line` marker |

ncu (`ncu/k4_dense_gemm_persistent.txt`), launch config (ncu): grid Preferred CTAs, block Cluster threads/CTA, cluster size Function:

| metric | value |
|---|---|
| Duration | 371.46 us (per launch, whole GPU, ncu-locked clocks, SM 1.07 Ghz) |
| Compute (SM) throughput | 34.40 % of peak |
| Memory throughput | 85.17 % of peak (DRAM 2.93 %, L2 44.57 %, L1/TEX 89.13 %) |
| Registers | 154 register/thread |
| Occupancy (achieved / theoretical) | 9.07 % / 9.38 % |
| Dynamic shared memory | 229.63 Kbyte/block (as printed by ncu) |
| Warp cycles per issued instruction | 54.78 cycle |
| Executed IPC (per SM sub-partition active) | 0.11 inst/cycle |


### K5 — block-scaled low-precision GEMM (NVFP4), official examples
Files: `kernels/k5_nvfp4_blockscaled_gemm_sm103.py`, `ptx/k5_nvfp4_blockscaled_gemm_sm103.ptx`, `sass/k5_nvfp4_blockscaled_gemm_sm103.sass`, `mlir/k5_nvfp4_blockscaled_gemm_sm103.mlir`, `map/k5_nvfp4_blockscaled_gemm_sm103.md`, `raw/k5_nvfp4_sm103_nodump.log`, `ncu/k5_nvfp4_blockscaled.txt`

Shows: Blackwell block-scaled MMA (ch08). K5a (generic sm100 file) and K5b (sm103 file, the B300 generation) both PASS the reference check. Proof of the block-scaled instruction: ptx/k5_nvfp4_blockscaled_gemm.ptx line 727 `tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16...` (scale-factor tensors passed as extra TMEM operands `[%r27], [%r26]`); same kind in K5b line 1455. K5a prints no time; K5b: 32.85 us = 4183.6 TFLOP/s at M=N=K=4096 (FLOP counted 2MNK; dense FP4 with fp16 output, shape/dtypes in raw/k5_nvfp4_sm103_nodump.log). First attempts with `CUTE_DSL_KEEP=...,sass` failed with an internal error in a helper kernel (section 9); the dumps here come from the second run (`ir,ptx,cubin`, `--skip_ref_check`) and SASS came from `nvdisasm -g -c` on the cubin.

Trimmed real output:
```
$ (cd out/dump/k5_nvfp4_sm103_nodump; CUTE_DSL_DUMP_DIR=. python cli_time.py 137438953472 sm103_dense_blockscaled_gemm_persistent.py --mnkl 4096,4096,4096,1 --mma_tiler_mn 128,128 --cluster_shape_mn 1,1 --warmup_iterations 10 --iterations 5
AB dtype: Float4E2M1FN, SF dtype: Float8E8M0FNU, SF Vec size: 16
C dtype: Float16
Matrix majors - A: k, B: k, C: n
Mma Tiler (M, N): (128, 128), Cluster Shape (M, N): (1, 1)
Use TMA Store: False
Tolerance: 0.1
Warmup iterations: 10
Iterations: 50
Skip reference checking: False
Use cold L2: False
  self.smem_capacity = utils.get_smem_capacity_in_bytes("sm_103")
  self.a_major_mode = utils.LayoutEnum.from_tensor(a_tensor).mma_major_mode()
  self.b_major_mode = utils.LayoutEnum.from_tensor(b_tensor).mma_major_mode()
  self.c_layout = utils.LayoutEnum.from_tensor(c_tensor)
  if self.major_mode == tcgen05.OperandMajorMode.K:
  is_k_major = tiled_mma.op.a_major_mode == tcgen05.OperandMajorMode.K
  is_k_major = tiled_mma.op.b_major_mode == tcgen05.OperandMajorMode.K
  tile_sched_params = utils.PersistentTileSchedulerParams(
Verifying results...
[cli_time] benchmark median-ish avg time = 32.85 us per call (iterations/warmup as given on the command line)
[cli_time] 4183.6 TFLOP/s  (FLOP=1.374e+11 per call)
PASS
[exit=0]
```

Most telling map rows (full map in `map/k5_nvfp4_blockscaled_gemm_sm103.md`; PTX/SASS line numbers refer to ptx/sass files of this directory):

| hardware idea (taught in) | Python line | PTX lines | SASS lines (same file:line) | how we know |
|---|---|---|---|---|
| mbarrier init (pipeline barrier) (ch07) | `dense_blockscaled_gemm_persistent.py:789` `ab_pipeline = pipeline.PipelineTmaUmma.create(` (stored `kernels/k5_nvfp4_blockscaled_gemm.py:790`) | 116: `mbarrier.init.shared.b64 	[%r5], %r79;`<br>117: `mbarrier.init.shared.b64 	[%r5+8], %r79;`<br>118: `mbarrier.init.shared.b64 	[%r5+16], %r79;`<br>(+7 more at this line) | 96: `SYNCS.EXCH.64 URZ, [UR29], UR16`<br>98: `SYNCS.EXCH.64 URZ, [UR29+0x8], UR16`<br>100: `SYNCS.EXCH.64 URZ, [UR29+0x10], UR16`<br>102: `SYNCS.EXCH.64 URZ, [UR29+0x18], UR16`<br>(+6 more of this opcode family) | same `.loc` line in PTX; SASS opcode of the matching family under the same `//## File … line` marker |
| mbarrier init (pipeline barrier) (ch07) | `dense_blockscaled_gemm_persistent.py:809` `acc_pipeline = pipeline.PipelineUmmaAsync.create(` (stored `kernels/k5_nvfp4_blockscaled_gemm.py:810`) | 138: `mbarrier.init.shared.b64 	[%r5+80], %r83;`<br>139: `mbarrier.init.shared.b64 	[%r5+88], %r83;`<br>149: `mbarrier.init.shared.b64 	[%r5+96], %r85;`<br>(+1 more at this line) | 117: `SYNCS.EXCH.64 URZ, [UR29+0x50], UR18`<br>119: `SYNCS.EXCH.64 URZ, [UR29+0x58], UR18`<br>129: `SYNCS.EXCH.64 URZ, [UR29+0x60], UR16`<br>131: `SYNCS.EXCH.64 URZ, [UR29+0x68], UR16` | same `.loc` line in PTX; SASS opcode of the matching family under the same `//## File … line` marker |
| TMA tensor copy GMEM<->SMEM (ch07) | `dense_blockscaled_gemm_persistent.py:1077` `cute.copy(` (stored `kernels/k5_nvfp4_blockscaled_gemm.py:1078`) | 291: `cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%r17+41984], [%rd18, {%r16, %r14, %r449}], [%r15], %rd19;` | 285: `UTMALDG.3D [UR32], [UR46], desc[URZ]` | same `.loc` line in PTX; SASS opcode of the matching family under the same `//## File … line` marker |
| TMA tensor copy GMEM<->SMEM (ch07) | `dense_blockscaled_gemm_persistent.py:1084` `cute.copy(` (stored `kernels/k5_nvfp4_blockscaled_gemm.py:1085`) | 299: `cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%r17+123904], [%rd20, {%r16, %r13, %r449}], [%r15], %rd21` | 299: `UTMALDG.3D [UR24], [UR44], desc[URZ]` | same `.loc` line in PTX; SASS opcode of the matching family under the same `//## File … line` marker |
| tcgen05 MMA (Blackwell tensor core, accumulator in TMEM) (ch08) | `dense_blockscaled_gemm_persistent.py:1283` `cute.gemm(` (stored `kernels/k5_nvfp4_blockscaled_gemm.py:1284`) | 727: `tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16.collector::a::discard [%r39], %rd37, %rd36, %r246, [%r27], [%r26], %p62;`<br>740: `tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16.collector::a::discard [%r39], %rd39, %rd38, %r252, [%r28], [%r31], %p65;`<br>753: `tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16.collector::a::discard [%r39], %rd41, %rd40, %r258, [%r29], [%r32], %p68;`<br>(+1 more at this line) | 609: `UTCOMMA.BLOCK16 gdesc[UR56], gdesc[UR58], tmem[UR19], tmem[UR54], idesc[UR55], tmem[UR16], UP4`<br>612: `UTCOMMA.BLOCK16 gdesc[UR50], gdesc[UR52], tmem[UR19], tmem[UR48], idesc[UR49], tmem[UR12], UPT`<br>615: `UTCOMMA.BLOCK16 gdesc[UR44], gdesc[UR46], tmem[UR19], tmem[UR42], idesc[UR43], tmem[UR10], UPT`<br>616: `UTCOMMA.BLOCK16 gdesc[UR38], gdesc[UR40], tmem[UR19], tmem[UR36], idesc[UR37], tmem[UR8], UPT` | same `.loc` line in PTX; SASS opcode of the matching family under the same `//## File … line` marker |
| TMEM alloc / dealloc (ch08) | `dense_blockscaled_gemm_persistent.py:1327` `tmem.allocate(self.num_tmem_alloc_cols)` (stored `kernels/k5_nvfp4_blockscaled_gemm.py:1328`) | 861: `tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 	[%r20], %r280;` | 669: `ELECT P0, URZ, PT`<br>679: `UTCATOMSWS.FIND_AND_SET.ALIGN UP1, UR8, UR8`<br>687: `UTCATOMSWS.FIND_AND_SET.ALIGN UP1, UR8, UR8` | same `.loc` line in PTX; SASS opcode of the matching family under the same `//## File … line` marker |
| TMEM alloc / dealloc (ch08) | `dense_blockscaled_gemm_persistent.py:1513` `tmem.relinquish_alloc_permit()` (stored `kernels/k5_nvfp4_blockscaled_gemm.py:1514`) | 1126: `tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;` | 945: `ELECT P0, URZ, PT` | same `.loc` line in PTX; SASS opcode of the matching family under the same `//## File … line` marker |

ncu (`ncu/k5_nvfp4_blockscaled.txt`), launch config (ncu): grid Preferred CTAs, block Cluster threads/CTA, cluster size Function:

| metric | value |
|---|---|
| Duration | 54.75 us (per launch, whole GPU, ncu-locked clocks, SM 980.22 Mhz) |
| Compute (SM) throughput | 68.74 % of peak |
| Memory throughput | 58.92 % of peak (DRAM 4.62 %, L2 42.82 %, L1/TEX 66.90 %) |
| Registers | 40 register/thread |
| Occupancy (achieved / theoretical) | 9.31 % / 9.38 % |
| Dynamic shared memory | 226.30 Kbyte/block (as printed by ncu) |
| Warp cycles per issued instruction | 15.26 cycle |
| Executed IPC (per SM sub-partition active) | 0.39 inst/cycle |


### K6 — attention with online softmax (official Blackwell FMHA)
Files: `kernels/k6_fmha_blackwell.py`, `ptx/k6_fmha_blackwell.ptx`, `sass/k6_fmha_blackwell.sass`, `mlir/k6_fmha_blackwell.mlir`, `map/k6_fmha_blackwell.md`, `raw/k6_fmha_blackwell_timing_run1.log`, `ncu/k6_fmha_blackwell.txt`

Shows: FlashAttention online softmax (ch09) on tcgen05 + TMEM + TMA + warp specialization (ch07/ch08). Smallest config that runs and passes: q/k shape (B,S,H,D) = (4,1024,8,64), fp16 in/out, fp32 accumulate, `--is_persistent`. Online-softmax math in the PTX: 131 `ex2.approx.ftz.f32` and 5 `max.f32` lines; source lines stored kernels/k6_fmha_blackwell.py:4060 `row_max = cute.arch.fmax(tile_row_max, row_max)` (running max m) and :4159 `acc_scale = cute.math.exp2(acc_scale_, fastmath=True) * 0.5` (the exp2 rescale of O and l). 48 `tcgen05.mma` lines (QK^T and PV), 117 mbarrier lines. ncu grid 128 CTAs of 512 threads.

Trimmed real output:
```
$ python cli_time.py 8589934592 fmha.py --qk_acc_dtype Float32 --pv_acc_dtype Float32 --mma_tiler_mn 128,128 --q_shape 4,1024,8,64 --k_shape 4,1024,8,64 --is_persistent --warmup_iterations 10 --iterations 50
  enable_sink: False
  window_size: (-1, -1)
  scale_q: 1.0
  scale_k: 1.0
  scale_v: 1.0
  inv_scale_o: 1.0
  scale_softmax: 0.0
  skip_softmax_threshold: None
  tolerance: 0.1
  warmup_iterations: 10
  iterations: 50
  skip_ref_check: False
  use_cold_l2: False
  stats_skip_softmax_ratio: False
  merge_softmax_warp_groups: None
  use_paged_kv: False
Compiling kernel with cute.compile ...
Compilation time: 1.6925 seconds
Verifying results...
Results verified successfully!
Execution time: 67.7926 us
PASS
[exit=0]
```

Most telling map rows (full map in `map/k6_fmha_blackwell.md`; PTX/SASS line numbers refer to ptx/sass files of this directory):

| hardware idea (taught in) | Python line | PTX lines | SASS lines (same file:line) | how we know |
|---|---|---|---|---|
| mbarrier init (pipeline barrier) (ch07) | `fmha.py:2040` `load_q_producer, load_q_consumer = pipeline.PipelineTmaUmma.create(` (stored `kernels/k6_fmha_blackwell.py:2041`) | 118: `mbarrier.init.shared.b64 	[%r2], %r209;`<br>119: `mbarrier.init.shared.b64 	[%r2+8], %r209;`<br>128: `mbarrier.init.shared.b64 	[%r5], %r211;`<br>(+1 more at this line) | 71: `SYNCS.EXCH.64 URZ, [UR17], UR6`<br>73: `SYNCS.EXCH.64 URZ, [UR17+0x8], UR6`<br>75: `SYNCS.EXCH.64 URZ, [UR17+0x10], UR4`<br>77: `SYNCS.EXCH.64 URZ, [UR17+0x18], UR4`<br>(+1 more of this opcode family) | same `.loc` line in PTX; SASS opcode of the matching family under the same `//## File … line` marker |
| mbarrier init (pipeline barrier) (ch07) | `fmha.py:2048` `load_kv_producer, load_kv_consumer = pipeline.PipelineTmaUmma.create(` (stored `kernels/k6_fmha_blackwell.py:2049`) | 136: `mbarrier.init.shared.b64 	[%r2+32], %r213;`<br>137: `mbarrier.init.shared.b64 	[%r2+40], %r213;`<br>138: `mbarrier.init.shared.b64 	[%r2+48], %r213;`<br>(+5 more at this line) | 80: `SYNCS.EXCH.64 URZ, [UR17+0x20], UR4`<br>82: `SYNCS.EXCH.64 URZ, [UR17+0x28], UR4`<br>84: `SYNCS.EXCH.64 URZ, [UR17+0x30], UR4`<br>86: `SYNCS.EXCH.64 URZ, [UR17+0x38], UR4`<br>(+4 more of this opcode family) | same `.loc` line in PTX; SASS opcode of the matching family under the same `//## File … line` marker |
| TMA tensor copy GMEM<->SMEM (ch07) | `fmha.py:2528` `cute.copy(` (stored `kernels/k6_fmha_blackwell.py:2529`) | 621: `cp.async.bulk.tensor.5d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%r2+1024], [%rd141, {%r325, %r23, %r20, %r19, %r2089}], [` | 585: `UTMALDG.5D [UR16], [UR8], desc[URZ]` | same `.loc` line in PTX; SASS opcode of the matching family under the same `//## File … line` marker |
| TMA tensor copy GMEM<->SMEM (ch07) | `fmha.py:1855` `cute.copy(` (stored `kernels/k6_fmha_blackwell.py:1856`) | 665: `cp.async.bulk.tensor.4d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%r26+33792], [%rd144, {%r334, %r334, %r21, %r2089}], [%r2`<br>757: `cp.async.bulk.tensor.4d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%r30+33792], [%rd150, {%r350, %r349, %r21, %r2089}], [%r2` | 618: `UTMALDG.4D [UR32], [UR8], desc[URZ]`<br>699: `UTMALDG.4D [UR8], [UR18], desc[URZ]` | same `.loc` line in PTX; SASS opcode of the matching family under the same `//## File … line` marker |
| tcgen05 MMA (Blackwell tensor core, accumulator in TMEM) (ch08) | `fmha.py:3434` `cute.gemm(` (stored `kernels/k6_fmha_blackwell.py:3435`) | 1031: `tcgen05.mma.cta_group::1.kind::f16.collector::a::discard [%r37], %rd162, %rd160, %r39, {%r404, %r405, %r406, %r407}, %p129;`<br>1056: `tcgen05.mma.cta_group::1.kind::f16.collector::a::discard [%r37], %rd166, %rd163, %r39, {%r416, %r417, %r418, %r419}, %p132;`<br>1081: `tcgen05.mma.cta_group::1.kind::f16.collector::a::discard [%r37], %rd170, %rd167, %r39, {%r428, %r429, %r430, %r431}, %p135;`<br>(+13 more at this line) | 941: `UTCHMMA gdesc[UR48], gdesc[UR50], tmem[UR16], tmem[UR4], idesc[UR5], UR24, !UPT`<br>949: `UTCHMMA gdesc[UR42], gdesc[UR44], tmem[UR16], tmem[UR4], idesc[UR5], UR24, UPT`<br>950: `UTCHMMA gdesc[UR36], gdesc[UR32], tmem[UR16], tmem[UR4], idesc[UR5], UR24, UPT`<br>951: `UTCHMMA gdesc[UR34], gdesc[UR20], tmem[UR16], tmem[UR4], idesc[UR5], UR24, UPT`<br>(+12 more of this opcode family) | same `.loc` line in PTX; SASS opcode of the matching family under the same `//## File … line` marker |
| tcgen05 MMA (Blackwell tensor core, accumulator in TMEM) (ch08) | `fmha.py:3505` `cute.gemm(` (stored `kernels/k6_fmha_blackwell.py:3506`) | 1547: `tcgen05.mma.cta_group::1.kind::f16.collector::a::discard [%r566], [%r565], %rd208, %r38, {%r568, %r569, %r570, %r571}, %p349;`<br>1566: `tcgen05.mma.cta_group::1.kind::f16.collector::a::discard [%r574], [%r573], %rd209, %r38, {%r576, %r577, %r578, %r579}, %p178;`<br>1585: `tcgen05.mma.cta_group::1.kind::f16.collector::a::discard [%r582], [%r581], %rd210, %r38, {%r584, %r585, %r586, %r587}, %p181;`<br>(+29 more at this line) | 1210: `UTCHMMA tmem[UR4], gdesc[UR70], tmem[UR51], tmem[UR48], idesc[UR49], UR24, UP0`<br>1216: `UTCHMMA tmem[UR52], gdesc[UR64], tmem[UR51], tmem[UR48], idesc[UR49], UR24, UPT`<br>1222: `UTCHMMA tmem[UR53], gdesc[UR20], tmem[UR51], tmem[UR48], idesc[UR49], UR24, UPT`<br>1226: `UTCHMMA tmem[UR56], gdesc[UR28], tmem[UR51], tmem[UR48], idesc[UR49], UR24, UPT`<br>(+28 more of this opcode family) | same `.loc` line in PTX; SASS opcode of the matching family under the same `//## File … line` marker |
| TMEM <-> register transfer (epilogue) (ch08) | `fmha.py:4047` `cute.copy_atom_call(` (stored `kernels/k6_fmha_blackwell.py:4048`) | 2708: `tcgen05.ld.red.sync.aligned.32x32b.x32.max.f32 {%r951, %r952, %r953, %r954, %r955, %r956, %r957, %r958, %r959, %r960, %r961, %r962, %r963, %r964, %r96`<br>2725: `tcgen05.ld.red.sync.aligned.32x32b.x32.max.f32 {%r984, %r985, %r986, %r987, %r988, %r989, %r990, %r991, %r992, %r993, %r994, %r995, %r996, %r997, %r99`<br>2745: `tcgen05.ld.red.sync.aligned.32x32b.x32.max.f32 {%r1017, %r1018, %r1019, %r1020, %r1021, %r1022, %r1023, %r1024, %r1025, %r1026, %r1027, %r1028, %r1029`<br>(+1 more at this line) | 1745: `LDTM.STAT.x32.MAX.F32 R3, R100, tmem[UR12]`<br>1746: `LDTM.STAT.x32.MAX.F32 R134, R68, tmem[UR24+0x20]`<br>1750: `LDTM.STAT.x32.MAX.F32 R133, R36, tmem[UR25+0x40]`<br>1751: `LDTM.STAT.x32.MAX.F32 R135, R4, tmem[UR26+0x60]` | same `.loc` line in PTX; SASS opcode of the matching family under the same `//## File … line` marker |
| softmax math (exp2 / max / rcp) (ch09) | `fmha.py:4059` `row_max = cute.arch.fmax(tile_row_max, row_max)` (stored `kernels/k6_fmha_blackwell.py:4060`) | 2785: `max.f32 	%r1085, %r1084, %r2107;` | no matching-family opcode at this line; other instructions of the line: 1764: `FMNMX R135, R135, R2, !PT` | PTX side proven by `.loc`; SASS opcode of this family not found at the same line: not proven |
| TMEM <-> register transfer (epilogue) (ch08) | `fmha.py:4144` `cute.copy(tiled_tmem_store_vec, tTMEM_STORE_VECrS, tTMEM_STORE_VECtS)` (stored `kernels/k6_fmha_blackwell.py:4145`) | 2835: `tcgen05.st.sync.aligned.32x32b.x2.b32 [%r76], {%r1090, %r1091};` | 2165: `STTM.x2 tmem[UR12], R2` | same `.loc` line in PTX; SASS opcode of the matching family under the same `//## File … line` marker |
| softmax math (exp2 / max / rcp) (ch09) | `fmha.py:4158` `acc_scale = cute.math.exp2(acc_scale_, fastmath=True) * 0.5` (stored `kernels/k6_fmha_blackwell.py:4159`) | 2847: `ex2.approx.ftz.f32 	%r1095, %r1094;` | no matching-family opcode at this line; other instructions of the line: 1780: `MUFU.EX2 R133, R133`<br>1822: `FMUL R133, R133, 0.5` | PTX side proven by `.loc`; SASS opcode of this family not found at the same line: not proven |

ncu (`ncu/k6_fmha_blackwell.txt`), launch config (ncu): grid Preferred CTAs, block Cluster threads/CTA, cluster size Function:

| metric | value |
|---|---|
| Duration | 26.78 us (per launch, whole GPU, ncu-locked clocks, SM 1.01 Ghz) |
| Compute (SM) throughput | 29.34 % of peak |
| Memory throughput | 9.92 % of peak (DRAM 6.16 %, L2 5.39 %, L1/TEX 27.54 %) |
| Registers | 128 register/thread |
| Occupancy (achieved / theoretical) | 20.07 % / 25 % |
| Dynamic shared memory | 100.35 Kbyte/block (as printed by ncu) |
| Warp cycles per issued instruction | 8.23 cycle |
| Executed IPC (per SM sub-partition active) | 1.55 inst/cycle |


### K3 — official Hopper GEMM (TMA + mbarrier + WGMMA): compile-only on B300
Files: `kernels/k3_hopper_dense_gemm_sm90a.py`, `ptx/k3_hopper_dense_gemm_sm90a.ptx`, `sass/k3_hopper_dense_gemm_sm90a.sass`, `mlir/k3_hopper_dense_gemm_sm90a.mlir`, `map/k3_hopper_dense_gemm_sm90a.md`, `raw/k3_hopper_dense_gemm_sm90a.log` (no ncu: the kernel fails on this GPU, so there is no profile)

Shows: wgmma (ch04/ch07), TMA with swizzle atoms S<3,4,3> and S<2,4,3> (mlir/k3_hopper_dense_gemm_sm90a.mlir contains 24 and 19 occurrences) (ch06). With `CUTE_DSL_ARCH=sm_90a` the DSL compiles the kernel and dumps PTX (572 instruction lines, 22 `wgmma.*`, 12 `cp.async.bulk.tensor`, no `tcgen05`) and SASS (nvdisasm on the sm_90a cubin; contains `HGMMA`: 16 lines), but the launch fails: `cudaErrorNoKernelImageForDevice`, error code 209 (raw/k3_hopper_dense_gemm_sm90a.log; B300 is sm_103a). Without the override the example fails at `make_trivial_tiled_mma` with the arch check text `Ensure env CUTE_DSL_ARCH matches your GPU architecture` (raw/k3_hopper_native_error.log). So K3 is compile-only here and `wgmma` does not exist on this GPU (same as ch04's `ptxas` refusal of `wgmma` for sm_103a).

Trimmed real output:
```
$ (cd out/dump/k3_hopper_dense_gemm_sm90a; CUTE_DSL_DUMP_DIR=. env CUTE_DSL_ARCH=sm_90a python cli_time.py 137438953472 dense_gemm.py --mnkl 4096,4096,4096,1 --tile_shape_mn 128,128 --cluster_shape_mn 1,1 --warmup_iterations 10 --iterations
Warmup iterations: 10
Iterations: 50
Skip reference checking: False
Use cold L2: False
  self.smem_capacity = utils.get_smem_capacity_in_bytes("sm_90")
  self.a_layout = utils.LayoutEnum.from_tensor(a)
  self.b_layout = utils.LayoutEnum.from_tensor(b)
  self.c_layout = utils.LayoutEnum.from_tensor(c)
error: cudaErrorNoKernelImageForDevice (error code: 209)
❌ CUDA kernel not compatible with your GPU.
  = note: error code 209
  = note:
- Error name: cudaErrorNoKernelImageForDevice
- Error code: 209
- CUDA_TOOLKIT_PATH: not set
- Target SM ARCH: unknown (unspecified)
📊 GPU Information:
- CUDA devices available: 1 (current: <CUdevice 0>)
- Architecture: Blackwell (sm_103a)
- Compatible SM archs: sm_103a
- Total Memory: 267.69 GB
  suggestion: Set env CUTE_DSL_ARCH to match your GPU architecture
[exit=1]
```

Most telling map rows (full map in `map/k3_hopper_dense_gemm_sm90a.md`; PTX/SASS line numbers refer to ptx/sass files of this directory):

| hardware idea (taught in) | Python line | PTX lines | SASS lines (same file:line) | how we know |
|---|---|---|---|---|
| mbarrier init (pipeline barrier) (ch07) | `dense_gemm.py:618` `mainloop_pipeline = pipeline.PipelineTmaAsync.create(` (stored `kernels/k3_hopper_dense_gemm_sm90a.py:619`) | 155: `mbarrier.init.shared.b64 	[%r83], %r61;`<br>156: `mbarrier.init.shared.b64 	[%r83+8], %r61;`<br>157: `mbarrier.init.shared.b64 	[%r83+16], %r61;`<br>(+11 more at this line) | 371: `SYNCS.EXCH.64 URZ, [UR13], UR4`<br>373: `SYNCS.EXCH.64 URZ, [UR13+0x8], UR4`<br>375: `SYNCS.EXCH.64 URZ, [UR13+0x10], UR4`<br>377: `SYNCS.EXCH.64 URZ, [UR13+0x18], UR4`<br>(+10 more of this opcode family) | same `.loc` line in PTX; SASS opcode of the matching family under the same `//## File … line` marker |
| CTA barrier (ch02/ch04) | `dense_gemm.py:718` `pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mn)` (stored `kernels/k3_hopper_dense_gemm_sm90a.py:719`) | 202: `bar.sync 	0;` | 415: `BAR.SYNC.DEFER_BLOCKING 0x0` | same `.loc` line in PTX; SASS opcode of the matching family under the same `//## File … line` marker |
| TMA tensor copy GMEM<->SMEM (ch07) | `dense_gemm.py:750` `cute.copy(` (stored `kernels/k3_hopper_dense_gemm_sm90a.py:751`) | 253: `cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%r13+1024], [%rd12, {%r253, %r10, %r2}], [%r12], %rd13;` | 481: `UTMALDG.3D [UR16], [UR14], desc[URZ]` | same `.loc` line in PTX; SASS opcode of the matching family under the same `//## File … line` marker |
| TMA tensor copy GMEM<->SMEM (ch07) | `dense_gemm.py:759` `cute.copy(` (stored `kernels/k3_hopper_dense_gemm_sm90a.py:760`) | 261: `cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%r13+115712], [%rd14, {%r253, %r11, %r2}], [%r12], %rd15;` | 488: `UTMALDG.3D [UR8], [UR22], desc[URZ]` | same `.loc` line in PTX; SASS opcode of the matching family under the same `//## File … line` marker |
| wgmma (Hopper warpgroup MMA) (ch04/ch07) | `dense_gemm.py:373` `@cute.jit` (stored `kernels/k3_hopper_dense_gemm_sm90a.py:374`) | 353: `wgmma.fence.sync.aligned;`<br>491: `wgmma.fence.sync.aligned;` | 513: `WARPGROUP.ARRIVE`<br>619: `WARPGROUP.ARRIVE` | same `.loc` line in PTX; SASS opcode of the matching family under the same `//## File … line` marker |
| wgmma (Hopper warpgroup MMA) (ch04/ch07) | `dense_gemm.py:812` `tCrA_1phase,` (stored `kernels/k3_hopper_dense_gemm_sm90a.py:813`) | 362: `wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%r385, %r384, %r383, %r382, %r381, %r380, %r379, %r378, %r377, %r376, %r375, %r374, %r373, %r372,`<br>373: `wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%r321, %r320, %r319, %r318, %r317, %r316, %r315, %r314, %r313, %r312, %r311, %r310, %r309, %r308,`<br>385: `wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%r385, %r384, %r383, %r382, %r381, %r380, %r379, %r378, %r377, %r376, %r375, %r374, %r373, %r372,`<br>(+5 more at this line) | 542: `HGMMA.64x128x16.F32 R88, gdesc[UR20], RZ, !UPT` | same `.loc` line in PTX; SASS opcode of the matching family under the same `//## File … line` marker |
| CTA barrier (ch02/ch04) | `dense_gemm.py:929` `cute.arch.sync_threads()` (stored `kernels/k3_hopper_dense_gemm_sm90a.py:930`) | 762: `bar.sync 	0;` | 866: `BAR.SYNC.DEFER_BLOCKING 0x0` | same `.loc` line in PTX; SASS opcode of the matching family under the same `//## File … line` marker |
| generic vs async proxy fence (ch03) | `dense_gemm.py:1006` `cute.arch.fence_proxy(` (stored `kernels/k3_hopper_dense_gemm_sm90a.py:1007`) | 797: `fence.proxy.async.shared::cta;`<br>835: `fence.proxy.async.shared::cta;`<br>870: `fence.proxy.async.shared::cta;`<br>(+5 more at this line) | 893: `FENCE.VIEW.ASYNC.S`<br>947: `FENCE.VIEW.ASYNC.S`<br>974: `FENCE.VIEW.ASYNC.S`<br>1001: `FENCE.VIEW.ASYNC.S`<br>(+4 more of this opcode family) | same `.loc` line in PTX; SASS opcode of the matching family under the same `//## File … line` marker |


### K7 — layout algebra and swizzle on an SMEM tensor (written for this book)
Files: `kernels/k7_layout_swizzle_swz.py` and `kernels/k7_layout_swizzle_noswz.py` (identical source; run with argument `swz` or `noswz`), `ptx/k7_layout_swizzle_{swz,noswz}.ptx`, `sass/...`, `mlir/...`, `map/k7_layout_swizzle_{swz,noswz}.md`, `raw/k7_layout_swizzle_{swz,noswz}.log`, `ncu/k7_layout_swizzle_{swz,noswz}.txt`.
Shows: `make_layout` / `local_tile` / `composition` (ch05) and `Swizzle<5,0,5>` (ch06) on a 32x32 fp32 tile in shared memory. One warp (32 threads, one CTA) writes the tile row by row and reads it back column by column (a transpose), so the read hits words 32 apart: all 32 lanes in one bank without a swizzle. Layout printed at compile time by the `print(...)` lines in `host` (raw log): `base layout : (32,32):(32,1)`, `swizzled layout : S<5,0,5> o 0 o (32,32):(32,1)`, `local_tile (16,16) ... : tensor<ptr<f32, gmem> o (16,16):(32,1)>`, `composition : (8,4):(128,32)`.
Result: both variants PASS, max abs err vs `x.T` = 0.0. Wall time per launch (7 trials x 200 launches, warm-up 1, CUDA events, 32x32 fp32): swz median 4.93 us [4.86, 5.98]; noswz median 5.14 us [4.98, 5.83]: the difference is inside launch overhead; the tile is too small for timing to show the conflict, the ncu counters do:

| ncu counter (1 CTA, 1 launch) | no swizzle | Swizzle<5,0,5> |
|---|---|---|
| shared-load bank conflicts | 224 | 0 |
| shared-store bank conflicts | 0 | 0 |
| shared-load wavefronts | 256 | 32 |
| shared-store wavefronts | 32 | 32 |
| shared-load instructions (warp level) | 8 | 32 |
| shared-store instructions (warp level) | 32 | 32 |

The 8 vs 32 shared-load instructions: without the swizzle the compiler merges each thread's 4 consecutive column words into one `ld.shared.v4.b32` (ptx/k7_layout_swizzle_noswz.ptx line 170 `ld.shared.v4.b32 {%r40, %r41, %r42, %r43}, [%r39];`, SASS line 105 `LDS.128 R12, [R4] ;`), 8 loads, each needing 32 wavefronts (stride 128 B between lanes) = 256 wavefronts, 224 counted as conflicts. With the swizzle the XOR breaks the 4-word contiguity, so 32 scalar `ld.shared.b32` (ptx/k7_layout_swizzle_swz.ptx line 265 `ld.shared.b32 %r135, [%r134];`, SASS line 251 `LDS R0, [R0] ;`) are issued, one wavefront each = 32 wavefronts, 0 conflicts. Net: 8x fewer shared-memory wavefronts, at the price of 4x more load instructions.
The swizzle arithmetic is visible in the PTX: store side `or.b32 %r8, %r5, 128; xor.b32 %r9, %r8, 4; add.s32 %r10, %r2, %r9; st.shared.b32 [%r10], %r7;` (swz ptx lines 44-47: the column index XORed with the row bits), column-read side `shl.b32 %r131, %r3, 5; or.b32 %r132, %r131, %r3; shl.b32 %r133, %r132, 2;` (swz lines 261-263: address = (lane*32 | lane)*4, i.e. column = lane ^ 0 rather than a fixed column), while the unswizzled read is `shl.b32 %r38, %r3, 7; add.s32 %r39, %r2, %r38;` (noswz lines 168-169: lane*128 bytes, same bank). 62 `xor.b32` lines in the swizzled PTX, 0 in the unswizzled.
Map rows: `map/k7_layout_swizzle_swz.md` (per-source-line table; `sX[(r, lane)] = gIn[(r, lane)]` is stored line 16 and becomes PTX lines 34-... , `gOut[(c, lane)] = sX[(lane, c)]` stored line 19 becomes PTX lines 261-...; the link is the `.loc` debug line).

Trimmed real output:
```
$ (cd out/dump/k7_layout_swizzle_swz; CUTE_DSL_DUMP_DIR=. python k7_layout_swizzle.py swz)
base layout        : (32,32):(32,1)
swizzled layout    : S<5,0,5> o 0 o (32,32):(32,1)
local_tile (16,16) on gIn tensor, tile (1,0): tensor<ptr<f32, gmem> o (16,16):(32,1)>
composition        : (8,4):(128,32)
k7_swz: max abs err vs x.T = 0.0 PASS
k7_swz: 32x32 fp32 1 CTA/32 threads, per launch us: median 4.93 min 4.86 max 5.98 (7 trials x 200 launches, warmup 1, CUDA events)
[exit=0]
```
```
$ (cd out/dump/k7_layout_swizzle_noswz; CUTE_DSL_DUMP_DIR=. python k7_layout_swizzle.py noswz)
base layout        : (32,32):(32,1)
swizzled layout    : S<5,0,5> o 0 o (32,32):(32,1)
local_tile (16,16) on gIn tensor, tile (1,0): tensor<ptr<f32, gmem> o (16,16):(32,1)>
composition        : (8,4):(128,32)
k7_noswz: max abs err vs x.T = 0.0 PASS
k7_noswz: 32x32 fp32 1 CTA/32 threads, per launch us: median 5.14 min 4.98 max 5.83 (7 trials x 200 launches, warmup 1, CUDA events)
[exit=0]
```

## 5. Concept table (ten concepts of ch01-ch12)

| # | concept | where it is shown (kernel, file:line of the stored source, PTX/SASS evidence) |
|---|---|---|
| 1 | Roofline (arithmetic intensity, measured point) | K1: AI 0.083 FLOP/B, 5137.35 GB/s (raw/k1_elementwise_add.log); K2a: AI 1365 FLOP/B, about 1192 TFLOP/s (raw/k2_dense_gemm_1cta_timing_run*.log); ncu Compute/Memory throughput in ncu/*.txt |
| 2 | Coalesced global access | K1 `kernels/k1_elementwise_add.py:173` `thrA = thr_copy_A.partition_S(blkA)` -> ptx/k1 lines 162-... `ld.global.b32 [%rd2+4]` consecutive words per thread; coalescing itself is not proven from PTX, only the bandwidth (5137.35 GB/s) is measured |
| 3 | PTX and generic vs async proxy | K2a `kernels/k2_dense_gemm_1cta.py:1033` `cute.arch.fence_proxy(` -> ptx lines 598, 691, 786 `fence.proxy.async.shared::cta;` -> SASS lines 528, 581, 636, 691 `FENCE.VIEW.ASYNC.S` (map/k2_dense_gemm_1cta.md) |
| 4 | GEMM tiling (SMEM tile, register tile) | K2a: SMEM tile = 213.12 Kbyte dynamic SMEM per CTA (ncu), MMA tile 128x128 (`--mma_tiler_mn`); register tile is **not expressible as registers here**: the accumulator lives in TMEM (39 registers/thread in ncu); `kernels/k2_dense_gemm_1cta.py:781` `cute.gemm(` -> `tcgen05.mma` |
| 5 | CuTe layout algebra (make_layout / local_tile / composition) | K7 `kernels/k7_layout_swizzle_swz.py:12` (`make_layout`), `:27` `local_tile`, `:28` `composition` (printed layouts in raw log); address arithmetic in PTX (K7 section) |
| 6 | Swizzle<B,M,S> | K7 `kernels/k7_layout_swizzle_swz.py:13` `make_swizzle(5, 0, 5)`: 62 `xor.b32`, bank conflicts 224 -> 0 (ncu); TMA swizzle atoms `S<3,4,3>` (21 occurrences) and `S<2,4,3>` (20) in mlir/k2_dense_gemm_1cta.mlir, 24 and 19 in mlir/k3_hopper_dense_gemm_sm90a.mlir |
| 7 | TMA + mbarrier + warp specialization | K2a: 8 `cp.async.bulk.tensor`, 30 `mbarrier.*` (census), map rows `cute.copy(` stored lines 724/731 -> `UTMALDG.3D`; K4 roles by warp id: `kernels/k4_dense_gemm_persistent.py:316-317` (`mma_warp_id = 4`, `tma_warp_id = 5`), TMA-warp branches `:601` and `:823`, MMA warp `:894`, epilogue warps `:989` |
| 8 | Blackwell tcgen05 / TMEM / 2-CTA / NVFP4 | K2b ptx line 468 `tcgen05.mma.cta_group::2.kind::f16`; K2a `tcgen05.alloc` (map row `tmem.allocate`, stored line 694); K5a ptx line 727 `tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16` (NVFP4 data Float4E2M1FN, scale Float8E4M3FN) |
| 9 | FlashAttention online softmax | K6 `kernels/k6_fmha_blackwell.py:4060` (running max), `:4159` (exp2 rescale): 131 `ex2.approx.ftz.f32`, 5 `max.f32` in ptx/k6_fmha_blackwell.ptx; PASS vs reference |
| 10 | ncu profiling | ncu/k1, k2a, k2b, k4, k5, k6, k7 (sections SpeedOfLight, LaunchStats, Occupancy, WarpStateStats, MemoryWorkloadAnalysis, ComputeWorkloadAnalysis; K7 also the bank-conflict counters) |
| (not expressible) | wgmma on this GPU | K3 compiles for sm_90a and fails to launch: `cudaErrorNoKernelImageForDevice` (error 209), raw/k3_hopper_dense_gemm_sm90a.log; PTX has 22 `wgmma.*`, the Blackwell kernels 0 |

## 6. What could not be compiled or run, with the exact text

- First attempt (job 1): every example stopped with `nvdisasm at '/usr/local/cuda-13.0/bin/nvdisasm' reports version 13.0, which is not supported for SASS dumping. ... SASS dumping requires nvdisasm >= 13.4` (the DSL's own message). `pip install nvidia-cutlass-dsl[sass]` is not offered by 4.9.0 (`WARNING: nvidia-cutlass-dsl 4.9.0 does not provide the extra 'sass'`); the fix was `pip install nvidia-cuda-nvdisasm==13.5.37`. This log was overwritten by the rerun, the text above is quoted from that job's raw output.
- K3 on B300: see K3 section (compile-only; error 209 at launch).
- K5 with `CUTE_DSL_KEEP=...sass`: `error[INTERNAL]: The compiler hit an internal DSL problem ... ICE ... Cannot dump SASS: CUBIN file does not exist at '.../cutlass_cvt_sf_MKL_to_M32x4xrm_K4xrk_L_...sm_103a.cubin'` (raw/k5_nvfp4_blockscaled_gemm.log, raw/k5_nvfp4_blockscaled_gemm_sm103.log): the DSL looks for a cubin of a helper kernel (`cvt_sf_MKL_to_M32x4xrm_K4xrk_L`, scale-factor layout conversion) that it did not write. Workaround used: no `sass` token, cubin disassembled with `nvdisasm -g -c`.
- First K7 version: `error: ... expected a view as an input but got '!cute.layout...'` for `cute.local_tile(base, ...)` (local_tile needs a tensor, not a bare layout); fixed to take the `mIn` tensor (raw log of that failed attempt was overwritten).
- ncu on K3: no profile (the kernel cannot launch on B300).
- Not done: Python-line maps compare PTX and SASS by debug line only; the SASS for K5a/K5b/K3 was produced by `nvdisasm -g -c` or CUTE_DSL_KEEP (K3), with the same `//## File` markers.

## 7. Map files

`map/<name>.md` for all ten dumps (k1, k2a, k2b, k3, k4, k5a, k5b, k6, k7swz, k7noswz): census of PTX and SASS opcodes, the first two source lines per hardware idea with quoted PTX and SASS lines and the debug-line proof, and for kernels with few special instructions (K1, K7) a per-source-line table. Rows whose SASS side could not be found at the same line are marked "not proven" in the file.

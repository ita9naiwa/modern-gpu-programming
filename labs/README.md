## Run in Google Colab

| Part | Topics | Colab |
| --- | --- | --- |
| Part I · Ch01–04 | Roofline, Coalescing, PTX & GEMM Ladder | [Open in Colab](https://colab.research.google.com/github/ita9naiwa/ita9naiwa.github.io/blob/main/public/gpu-bible/colab/01_foundations_cuda_gemm.ipynb) |
| Part II · Ch05–06 | CuTe Layout Algebra & SMEM Swizzle | [Open in Colab](https://colab.research.google.com/github/ita9naiwa/ita9naiwa.github.io/blob/main/public/gpu-bible/colab/02_cute_layout_swizzle.ipynb) |
| Part III · Ch07–08 | TMA / mbarrier Pipeline & Blackwell NVFP4/TMEM | [Open in Colab](https://colab.research.google.com/github/ita9naiwa/ita9naiwa.github.io/blob/main/public/gpu-bible/colab/03_hopper_blackwell_async.ipynb) |
| Part IV · Ch09–10 | FlashAttention Online Softmax & Triton Fusion | [Open in Colab](https://colab.research.google.com/github/ita9naiwa/ita9naiwa.github.io/blob/main/public/gpu-bible/colab/04_flash_attention_triton.ipynb) |
| Part V · Ch11–12 | Profiling Playbook & 5D Parallelism Estimator | [Open in Colab](https://colab.research.google.com/github/ita9naiwa/ita9naiwa.github.io/blob/main/public/gpu-bible/colab/05_profiling_distributed.ipynb) |
| Part VI · Ch13–14 | CuTe DSL (Python) & cuTile / cuda.core | [Open in Colab](https://colab.research.google.com/github/ita9naiwa/ita9naiwa.github.io/blob/main/public/gpu-bible/colab/06_python_native_cute_dsl_cutile.ipynb) |

# Modern GPU Programming: Labs

This folder holds code companions for 14 chapters (ch01 to ch14). It mixes labs that run on a CPU (Python) with labs that need a GPU (CUDA, Python GPU DSLs, and shell).
The primary reference GPU is the NVIDIA B300 (SM103, compute capability 10.3, built with `-arch=sm_103a`). The GPU labs were built and run on one B300. The results are in the **B300 measured results** section below.

## Check the CPU labs

Run this one command from the `labs/` folder. It runs every CPU lab. Each lab must exit with 0, and its last line is `ALL CHECKS PASSED`.

```bash
for f in ch01_roofline_bench.py ch05_cute_layout_cpu.py ch06_swizzle_verifier.py ch07_mbarrier_pipeline_sim.py ch08_blackwell_nvfp4_tcgen05.py ch09_flash_attention_triton.py ch10_fused_rmsnorm_triton.py ch12_parallelism_estimator.py ch13_cute_dsl_python.py ch14_python_native_cuda.py; do python3 "$f" >/dev/null || { echo "FAILED: $f"; exit 1; }; done && echo "ALL CPU LABS PASSED"
```

## At a glance

Run every command from the `labs/` folder. From the book root, put `labs/` in front of the path.

| # | File | Chapter | Where it runs | Command | Expected last line | Exercise (exercises/problems) |
|---|------|---------|---------------|---------|--------------------|-------------------------------|
| 1 | `ch01_roofline_bench.py` | ch01 | CPU works (measures on a GPU when one is present, otherwise uses the analytical model) | `python3 ch01_roofline_bench.py` | `ALL CHECKS PASSED` | `ex01_roofline_occupancy` |
| 2 | `ch02_cuda_core_patterns.cu` | ch02 | **GPU only** (sm_80+) | B300: `nvcc -O3 -arch=sm_103a ch02_cuda_core_patterns.cu -o ch02 && ./ch02` (Hopper: `-arch=sm_90`) | `ALL CHECKS PASSED` | `ex02_coalescing_reduction` |
| 3 | `ch03_ptx_inline_fence.cu` | ch03 | **GPU only** (cp.async: sm_80+, mbarrier and bulk copy: sm_90+) | B300: `nvcc -O3 -arch=sm_103a ch03_ptx_inline_fence.cu -o ch03 && ./ch03` (Hopper: `-arch=sm_90`) | `ALL CHECKS PASSED` | `ex03_ptx_proxy` |
| 4 | `ch04_gemm_ladder.cu` | ch04 | **GPU only** (needs cuBLAS) | B300: `nvcc -O3 -arch=sm_103a ch04_gemm_ladder.cu -o ch04 -lcublas && ./ch04 2048` (Hopper: `-arch=sm_90`) | `ALL CHECKS PASSED` | `ex04_gemm_tiling` |
| 5 | `ch05_cute_layout_cpu.py` | ch05 | CPU | `python3 ch05_cute_layout_cpu.py` | `ALL CHECKS PASSED` | `ex05_cute_layout` |
| 6 | `ch06_swizzle_verifier.py` | ch06 | CPU | `python3 ch06_swizzle_verifier.py` | `ALL CHECKS PASSED` | `ex06_swizzle_banks` |
| 7 | `ch07_mbarrier_pipeline_sim.py` | ch07 | CPU (standard library only) | `python3 ch07_mbarrier_pipeline_sim.py` | `ALL CHECKS PASSED` | `ex07_mbarrier_pipeline` |
| 8 | `ch08_blackwell_nvfp4_tcgen05.py` | ch08 | CPU oracle (NumPy). The Blackwell-only parts run only on a GPU | `python3 ch08_blackwell_nvfp4_tcgen05.py` | `ALL CHECKS PASSED` | `ex08_nvfp4_tmem` |
| 9 | `ch09_flash_attention_triton.py` | ch09 | CPU (NumPy). Triton kernels run only with a GPU and Triton | `python3 ch09_flash_attention_triton.py` | `ALL CHECKS PASSED` | `ex09_online_softmax` |
| 10 | `ch10_fused_rmsnorm_triton.py` | ch10 | CPU (NumPy). Triton and torch parts run only on a GPU | `python3 ch10_fused_rmsnorm_triton.py` | `ALL CHECKS PASSED` | `ex10_fusion_traffic` |
| 11 | `ch11_ncu_profile_playbook.sh` | ch11 | **Shell**: help and dry-run work anywhere. Real profiles need a GPU and the Nsight tools | `./ch11_ncu_profile_playbook.sh help` and `./ch11_ncu_profile_playbook.sh ncu-quick -- ./ch04 2048` (dry-run) | dry-run: prints the command list and exits 0; `determinism --run`: `PASS: N runs identical` | `ex11_ncu_triage` |
| 12 | `ch12_parallelism_estimator.py` | ch12 | CPU (NumPy) | `python3 ch12_parallelism_estimator.py` | `ALL CHECKS PASSED` | `ex12_parallelism_sizing` |
| 13 | `ch13_cute_dsl_python.py` | ch13 | CPU model. The CuTe DSL kernels run only on a GPU with `nvidia-cutlass-dsl` | `python3 ch13_cute_dsl_python.py` | `ALL CHECKS PASSED` | (see the chapter exercises) |
| 14 | `ch14_python_native_cuda.py` | ch14 | CPU chooser checks. The five GPU translations (cuda.core, Triton, cuTile) run only on a GPU | `python3 ch14_python_native_cuda.py` | `ALL CHECKS PASSED` (the line before it counts the GPU translations that ran) | (see the chapter exercises) |
| 15 | `ch15/ch15_moe_nvfp4_cpu.py` | ch15 | CPU oracle (NumPy): Worked Examples 1–5 (116B sizing, DSV3 router, padding bounds, dual-level NVFP4 vs MXFP4, SM103 `K=96` circular SMEM & TMEM ledger) | `python3 ch15/ch15_moe_nvfp4_cpu.py` | `ALL CHECKS PASSED` | `ex15_moe_nvfp4_grouped_gemm` |

Each Python lab except ch01 prints `sys.executable` at start. The "Expected last line" column follows each file's docstring.

### GPU companion labs (B300)

Files named `*_b300.*` are GPU labs for the B300. A CPU host has no B300 to execute them. Each file header gives its build and run line. Unless a command explicitly says otherwise, run the commands below from the `labs/` folder. The variables `$CUTLASS`, `$NCCL`, and `$NVSHMEM` point to the library checkouts or installs.

| Chapter | File | Build (B300, sm_103a) | Run | Expected result |
|---|---|---|---|---|
| ch01 | `ch01_latency_b300.cu` | `nvcc -O3 -std=c++17 -arch=sm_103a ch01_latency_b300.cu -o ch01_latency_b300` | `./ch01_latency_b300` | `ALL CHECKS PASSED`; one `REGION` line per repeat (ns and cycles per dependent load) |
| ch01 | `ch01_occupancy_b300.cu` | `nvcc -O3 -std=c++17 -arch=sm_103a ch01_occupancy_b300.cu -o ch01_occupancy_b300` | `./ch01_occupancy_b300` | `ALL CHECKS PASSED`; table of hand estimates (H1, H2, H3) and the runtime API |
| ch01 | `ch01_b300_hw_constants_b300.cu` + `ch01_run_hw_constants_b300.sh` | `nvcc -O3 -std=c++17 -arch=sm_103a ch01_b300_hw_constants_b300.cu -o ch01_hw_constants -lcuda` | `bash labs/ch01_run_hw_constants_b300.sh` (from book root) | `ALL CHECKS PASSED`; L2/SMEM/PCIe BW, HBM gap, and sustained SM clocks (`ch01_evidence/`) |
| ch02 | `ch02_atomics_b300.cu` | `nvcc -O3 -std=c++17 -arch=sm_103a ch02_atomics_b300.cu -o ch02_atomics_b300` | `./ch02_atomics_b300` | `ALL CHECKS PASSED`; both totals equal 2^26 |
| ch04 | `ch04_tiles_bf16_b300.cu` | `nvcc -O3 -std=c++17 -arch=sm_103a -Xptxas -v ch04_tiles_bf16_b300.cu -o ch04_tiles_bf16_b300` | `./ch04_tiles_bf16_b300 4096` | `ALL CHECKS PASSED`; `-Xptxas -v` prints the register count of each tile |
| ch04 | `ch04_tensor_core_ladder_b300.cu` | `nvcc -O3 -std=c++17 --expt-relaxed-constexpr -DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK -gencode arch=compute_103a,code=sm_103a -I$CUTLASS/include ch04_tensor_core_ladder_b300.cu -o ch04_tc_ladder -lcublas -lcublasLt -lcuda` | `./ch04_tc_ladder` | `ALL CHECKS PASSED`; BF16 Tensor Core ladder (`mma.sync` -> `tcgen05` -> `cuBLASLt`, `ch04_evidence/`) |
| ch10 | `ch10_compile_timing_b300.py` | none (Python, torch) | `python3 labs/ch10_compile_timing_b300.py` (from the book root) | `ALL CHECKS PASSED` |
| ch05 | `ch05_cute_layout_b300.cu` | `nvcc -std=c++17 -arch=sm_103a --expt-relaxed-constexpr -I$CUTLASS/include ch05_cute_layout_b300.cu -o ch05_cute_b300` | `./ch05_cute_b300` | `ALL CHECKS PASSED`, exit 0 |
| ch06 | `ch06_swizzle_b300.cu` | `nvcc -O3 -std=c++17 -arch=sm_103a --expt-relaxed-constexpr -I$CUTLASS/include ch06_swizzle_b300.cu -o ch06_b300` | `./ch06_b300` | table, last line `ALL CHECKS PASSED` |
| ch07 | `ch07_tma_mbarrier_b300.cu` | `nvcc -O3 -std=c++17 -arch=sm_103a ch07_tma_mbarrier_b300.cu -o ch07_b300 -lcuda` | `./ch07_b300 8192` | `ALL CHECKS PASSED` |
| ch07 | `ch07_cluster_barrier_b300.cu` | `nvcc -O2 -std=c++17 -gencode arch=compute_103a,code=sm_103a ch07_cluster_barrier_b300.cu -o ch07_cluster_barrier` | `./ch07_cluster_barrier` | prints `PASS`, exit 0 |
| ch08 | `ch08_quant_gemm_b300.py` | none (Python) | `python ch08_quant_gemm_b300.py` | `ALL CHECKS PASSED` |
| ch08 | `ch08_tcgen05_cute_dsl_b300.py` | none (Python, CUTLASS DSL) | `CUTLASS_DIR=/path/to/cutlass python ch08_tcgen05_cute_dsl_b300.py [M N K]` | exit 0, last line `PASS` |
| ch08 | `ch08_tcgen05_gemm_b300.cu` | `nvcc -O2 -std=c++17 --expt-relaxed-constexpr -DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK -gencode arch=compute_103a,code=sm_103a -I$CUTLASS/include -I$CUTLASS/tools/util/include ch08_tcgen05_gemm_b300.cu -o ch08_tcgen05_gemm -lcuda` | `./ch08_tcgen05_gemm [mode] [M N K]` (mode 0 is the default) | last line `ALL CHECKS PASSED` |
| ch08 | `ch08_lowprec_peak_sweep_b300.py` | none (Python, torch + `nvidia-cutlass-dsl` 4.9.0) | `python3 labs/ch08_lowprec_peak_sweep_b300.py` (from book root; skips GPU sweep cleanly on CPU) | `ALL CHECKS PASSED`; FP64..NVFP4 and SM100 vs SM103 FP4 roofline sweep (`ch08_evidence/`) |
| ch08 | `ch08_tmem512_cluster_mcast_b300.cu` | `nvcc -O3 -std=c++17 --expt-relaxed-constexpr -DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK -gencode arch=compute_103a,code=sm_103a -I$CUTLASS/include ch08_tmem512_cluster_mcast_b300.cu -o ch08_tmem512_mcast -lcuda` | `./ch08_tmem512_mcast` | `ALL CHECKS PASSED`; 512-col TMEM occupancy cliff, DSMEM, and `1x1..4x4` multicast (`ch08_evidence/`) |
| ch09 | `ch09_flash_fwd_chapter_b300.py` | none (Python, Triton) | `python3 labs/ch09_flash_fwd_chapter_b300.py` | `ALL CHECKS PASSED` |
| ch09 | `ch09_sfu_exp2_b300.cu` | `nvcc -O3 -std=c++17 -arch=sm_103a ch09_sfu_exp2_b300.cu -o ch09_sfu_exp2` | `./ch09_sfu_exp2` | `ALL CHECKS PASSED`; SM103 `MUFU.EX2` (32.00/clk/SM) vs `MUFU.LG2` (15.99/clk/SM) and Horner emulation (`ch09_evidence/`) |
| ch09 | `ch09_fa4_fwd_bwd_b300.py` | none (Python, `flash-attn-4` + cuDNN 9.20 + Triton) | `python3 labs/ch09_fa4_fwd_bwd_b300.py` (from book root; `--dry-run` on CPU) | `ALL CHECKS PASSED`; multi-head FA4 1-CTA/2-CTA, cuDNN SDPA, backward & determinism (`ch09_evidence/`) |
| ch10 | `ch10_chapter_blocks_b300.py` | none (Python, Triton, torch) | `python labs/ch10_chapter_blocks_b300.py` | `ALL CHECKS PASSED` |
| ch11 | `ch11_aos_soa_b300.cu` | `nvcc -O3 -lineinfo -arch=sm_103a ch11_aos_soa_b300.cu -o ch11_aos_soa` | `./ch11_aos_soa` | see the file header |
| ch11 | `ch11_determinism_b300.cu` | `nvcc -O3 -lineinfo -arch=sm_103a ch11_determinism_b300.cu -o ch11_determinism` | `./ch11_determinism` | see the file header |
| ch11 | `ch11_sanitizer_cases_b300.cu` | `nvcc -O1 -lineinfo -arch=sm_103a ch11_sanitizer_cases_b300.cu -o ch11_sanitizer_cases` | `./ch11_sanitizer_cases` (run under `compute-sanitizer`; the file header lists the cases) | `0 errors` for the fixed cases |
| ch11 | `ch11_python_blocks_b300.py` | none (Python) | `python labs/ch11_python_blocks_b300.py` | `ALL CHECKS PASSED` |
| ch12 | `ch12_nccl_allreduce_b300.cu` | `nvcc -O2 -arch=sm_103a -I$NCCL/include ch12_nccl_allreduce_b300.cu -o ch12_nccl_allreduce -L$NCCL/lib -l:libnccl.so.2` | `./ch12_nccl_allreduce` | `PASS` (one rank) |
| ch12 | `ch12_nvshmem_ring_b300.cu` | `nvcc -O2 -rdc=true -arch=sm_103a -I$NVSHMEM/include ch12_nvshmem_ring_b300.cu -o ch12_nvshmem_ring -L$NVSHMEM/lib -l:libnvshmem_host.so.3 -lnvshmem_device -lcuda` | `./ch12_nvshmem_ring` | `PASS` (one PE) |
| ch12 | `ch12_ddp_fsdp_b300.py` | none (Python, torch) | `torchrun --standalone --nproc_per_node=4 labs/ch12_ddp_fsdp_b300.py [ddp\|fsdp\|allreduce]` | `ALL CHECKS PASSED` |
| ch12 | `ch12_desync_b300.py` | none (Python, torch) | `torchrun --standalone --nproc_per_node=4 labs/ch12_desync_b300.py [bug\|fixed]` | `fixed` passes; `bug` was not demonstrated on the B300 host |
| ch12 | `ch12_inference_and_overlap_b300.py` | none (Python, torch + FlashInfer + Triton) | `python3 labs/ch12_inference_and_overlap_b300.py` (from book root; skips GPU bench cleanly on CPU) | `ALL CHECKS PASSED`; B300 CUDA Graphs and Llama-3-70B PagedAttention / FP8 KV (`ch12_evidence/`) |
| ch12 | `ch12_sm_contention_b300.cu` | `nvcc -O3 -std=c++17 -arch=sm_103a ch12_sm_contention_b300.cu -o ch12_sm_contention -lcublas` | `./ch12_sm_contention` | `ALL CHECKS PASSED`; 0-SM Copy Engine DMA vs `K=8..32` SM-stealing contention (`ch12_evidence/`) |
| ch15 | `ch15/exp1_nvfp4_sm103_vs_sm100_grouped_b300.py` .. `exp5_e2e_moe_shared_overlap_cudagraph_b300.py` | see "ch15 B300 & figure environment setup" below (`torch==2.13.0+cu130`, `triton==3.7.1`, `nvidia-cutlass-dsl==4.9.0`, `flashinfer-python==0.7.6.post1`, `cuda-tile==1.7.0`) | `PYTHON=$HOME/.local/envs/carbon-b300/bin/python bash labs/ch15/run_ch15_exp.sh <1..5> [--with-ncu]` (or `run_ch15_b300_part_{a,b}.sh` from book root; individual scripts skip GPU sweep cleanly on CPU) | `ALL CHECKS PASSED`; SM103 `K=96` vs SM100 `K=64` grouped GEMM + `ncu`, router/padding, Swap-AB decode vs prefill, fused SwiGLU+NVFP4 + `ncu`, and dual-stream CUDA Graph MoE (`labs/ch15/logs/`) |

The `-arch=sm_103a` flag does not work for the blocks that use `tcgen05` in the ch08 HTML examples. The file `ch08_tcgen05_gemm_b300.cu` uses `-gencode arch=compute_103a,code=sm_103a` for that reason. The CUTLASS C++ Blackwell tutorials refuse compute capability 10.3 in their own check, so the B300 runs used copies with only that check changed.

Labs for the Hopper examples (for example the `wgmma` kernels of ch07 and ch08) fail to launch on the B300. Their `sm_90a` builds only prove that the code compiles.

### ch15 B300 & figure environment setup

`labs/ch15/run_ch15_exp.sh` (and `run_ch15_b300_part_{a,b}.sh`) uses `$PYTHON` if set, defaulting to `$HOME/.local/envs/carbon-b300/bin/python`. To create that self-contained Python 3.13 environment from scratch without root privileges (matching `labs/ch15/logs/env_ch15.log`; all multi-run and reviewer reproduction logs for `exp3`/`exp4` are archived in `labs/ch15/logs/runs/`):

```bash
uv venv --python 3.13 "$HOME/.local/envs/carbon-b300"
uv pip install -p "$HOME/.local/envs/carbon-b300/bin/python" \
  --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cu130 \
  torch==2.13.0 triton==3.7.1 numpy==2.4.6 ninja==1.13.2 \
  nvidia-cuda-nvcc==13.4.92 nvidia-cuda-crt==13.4.92 \
  nvidia-nvvm==13.4.92 nvidia-nvjitlink==13.4.92 \
  nvidia-cuda-cccl==13.3.4.3.1 nvidia-cuda-runtime==13.0.96 \
  nvidia-cublas==13.1.1.3 nvidia-cudnn-cu13==9.20.0.48 \
  nvidia-cuda-nvdisasm==13.5.37 nvidia-cuda-cuobjdump==13.5.37 \
  nvidia-cutlass-dsl==4.9.0 nvidia-cutlass-dsl-libs-cu13==4.9.0 \
  flashinfer-python==0.7.6.post1 \
  cuda-tile==1.7.0 nvidia-cuda-tileiras==13.4.92 \
  cuda-core==1.3.1 cuda-bindings==13.5.1
```

To regenerate `figures/ch15-fig01..06.{pdf,png}`, `web/ch15-fig02.gif`, and `web/ch15-fig06.html` via `labs/ch15/make_ch15_figures.py` (which automatically overlays `labs/ch15/logs/exp3_decode_prefill.log` onto `ch15-fig05` unless `--analytical-only` is passed), install `cairosvg`, `matplotlib`, `pillow`, and `numpy` (either in the active Python environment or a separate venv passed via `FIG_PYTHON`):

```bash
uv venv --python 3.13 "$HOME/.local/envs/ch15-figs"
uv pip install -p "$HOME/.local/envs/ch15-figs/bin/python" cairosvg matplotlib pillow numpy
FIG_PYTHON="$HOME/.local/envs/ch15-figs/bin/python" python3 labs/ch15/make_ch15_figures.py
```

### Pass D1 Nsight Compute (`ncu`) reproduction commands

From the book root (after building `./ch01_hw_constants`, `./ch04_tc_ladder`, `./ch08_tmem512_mcast`, and `./ch09_sfu_exp2` with the table commands above), the `labs/ch{01,04,08,09}_evidence/ncu/*.txt` hardware-counter logs are reproduced on one B300 GPU with:

```bash
# ch01 L2 sector hit rate (64 MiB) & shared-memory LDS.128 wavefronts
ncu --clock-control none --cache-control none --metrics lts__t_bytes.sum,lts__t_sector_hit_rate.pct,dram__bytes_read.sum,l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum,sm__cycles_active.avg -k regex:stream_read -s 1 -c 1 ./ch01_hw_constants --only l2_64m
ncu --clock-control none --metrics lts__t_bytes.sum,lts__t_sector_hit_rate.pct,dram__bytes_read.sum,l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum,sm__cycles_active.avg -k regex:smem_lds128 -c 1 ./ch01_hw_constants --only smem_bw

# ch04 8192^3 BF16 tcgen05 DRAM & L2 swizzle / multicast bytes
for m in swizzle1 swizzle8 2sm_mcast; do
  ncu --clock-control none --metrics dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum,lts__t_sector_hit_rate.pct,sm__throughput.avg.pct_of_peak_sustained_elapsed -k regex:rung9c -c 1 ./ch04_tc_ladder --only "$m"
done

# ch08 8192^3 BF16 cluster multicast sweep (1x1..4x4)
for m in mcast_1x1 mcast_2x1_2sm mcast_2x2_1sm mcast_2x2_2sm mcast_4x2_2sm mcast_4x4_2sm; do
  ncu --clock-control none --metrics dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum,lts__t_sector_hit_rate.pct,sm__throughput.avg.pct_of_peak_sustained_elapsed -k regex:cluster_mcast -c 1 ./ch08_tmem512_mcast --only "$m"
done

# ch09 SM103 SFU XU/FMA pipe utilization & FA4 vs Triton DRAM/L2 bytes
for m in mufu_ex2 mufu_lg2 fa4_emu2 hybrid_4_2 mixed_1_4; do
  ncu --clock-control none --metrics smsp__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active,smsp__inst_executed_pipe_xu.avg.per_cycle_active,smsp__inst_executed_pipe_fma.avg.pct_of_peak_sustained_active,smsp__inst_executed_pipe_fma.avg.per_cycle_active,sm__cycles_active.avg -c 1 ./ch09_sfu_exp2 --only "$m"
done
for c in single_head_8k multi_head_8k; do
  ncu --profile-from-start off --clock-control none --cache-control none --metrics dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum,lts__t_sector_hit_rate.pct,sm__throughput.avg.pct_of_peak_sustained_elapsed python3 labs/ch09_fa4_fwd_bwd_b300.py --ncu-case "$c" --ncu-backend both
done
```

## Environment notes

- **CPU labs (Python)**: Python 3.10 to 3.13 with NumPy 2.x. ch07 uses only the standard library. Without a GPU, torch, or Triton, the GPU parts are skipped and print "skipped".
- **CUDA labs (ch02 to ch04, and the `*_b300.cu` files)**: `nvcc` from CUDA Toolkit 13.x. On B300, use `-arch=sm_103a` (or `-gencode arch=compute_103a,code=sm_103a`). On H100 (sm_90), use `-arch=sm_90`. On B200, use `-arch=sm_100a`. ch04 needs `-lcublas`.
  - ch02 needs sm_80 or newer. The `cp.async` part of ch03 needs sm_80+, and the `mbarrier`, `cp.async.bulk`, and `fence.proxy.async` parts need sm_90+. If the GPU is below sm_90, `main` prints `SKIP` for that part (the `__CUDA_ARCH__` guard).
  - The ch02 to ch04 labs use only sm_90 features. On Blackwell, change only the target architecture flag.
- **Profiling (ch11)**: Nsight Compute (`ncu`), Nsight Systems (`nsys`), and `compute-sanitizer`. The script is **dry-run by default**. Pass `--run` to run it for real. For line-level kernel analysis, build with `nvcc -lineinfo`.
- **Versions used for the B300 results**: driver 580.178.04, CUDA 13.4 `nvcc`, Python 3.13, torch 2.13.0 with CUDA 13.0, Triton 3.7.1, NumPy 2.4.6, Nsight Compute 2025.3.1.

## Verification scope

| File | What was checked | Scope |
|------|------------------|-------|
| `ch02/ch03/ch04 .cu` | Built with `nvcc -arch=sm_103a` on B300, run, `ALL CHECKS PASSED`. The PTX and SASS dumps of ch02 and ch03 were checked on B300. | The performance numbers are B300 measurements. |
| `ch05`–`ch08`, `ch12` `*_b300.*` | Built and run on B300. The HTML code blocks of ch05 to ch08 were built with a harness (the block text is unchanged unless the block name says it was fixed). | Some blocks compile for sm_103a but only compile (empty `main`). The results below say which. |
| `ch01 .py` | CPU path `ALL CHECKS PASSED`. On B300, the torch measured path ran 5 times. | The evidence covers B300 only. |
| `ch05`–`ch08`, `ch12`, `ch13`, `ch14 .py` | CPU path runs and prints `ALL CHECKS PASSED`. | The GPU paths print `skipped` on a CPU host. |
| `ch09`, `ch10 .py` | CPU path `ALL CHECKS PASSED`. On B300, the Triton path ran, printed `ALL CHECKS PASSED`, and timings were measured. | The evidence covers B300 only. |
| `ch11 .sh` | `bash -n`, every subcommand dry-run, and `determinism --run` tested with a stand-in command. On B300, every subcommand was run with `--run`. | Check every metric name and flag in this script with `ncu --query-metrics` before you use it on another GPU. |
| `ch14_evidence/` | Copies of the B300 evidence of chapter 14: kernels, PTX, SASS, ncu reports, maps, `results.md`, and run logs. The line numbers that chapter 14 cites match these files. | Evidence only, and no file in this folder is a lab. Binary dumps and the raw compiler dumps are left out. See `ch14_evidence/README.md`. |

## B300 measured results

The numbers below come from the B300 measurement runs of each chapter. Each block gives the command, the result, and the run count where it matters. A result marked "compile only" shows that the code builds for sm_103a and has no GPU run.

The B300 runs used one B300 GPU for each job, except the multi-rank tests of ch12. Each CUDA lab process prints one average per kernel. So the median, minimum, and maximum are over **process runs** (5 or 3 runs) where a range is shown.

### Environment

| Item | Value |
|---|---|
| GPU | NVIDIA B300 SXM6 PC, 275040 MiB (268.6 GiB), compute capability 10.3 (sm_103), 148 SMs, max SM clock 2032 MHz, memory clock 3996 MHz, power limit 1100 W |
| driver | 580.178.04 (CUDA 13.0 in nvidia-smi) |
| nvcc | CUDA 13.4.92 (pip `nvidia/cu13` package), `-arch=sm_103a` |
| Python / torch / triton / numpy | 3.13.5 / 2.13.0+cu130 (cuDNN 9.20) / 3.7.1 / 2.4.6 |
| OS / CPU | Ubuntu 22.04.5, Linux 7.0.14 / 2 x Intel Xeon 6747P, 192 CPUs |
| ncu and nsys | Nsight Compute 2025.3.1.0 and Nsight Systems 2026.6.1 (both through the ch11 playbook with `--run`) |

Before the measurements, the GPU was idle (0 % utilization, 0 MiB memory, no processes).

### ch01 Roofline (`python3 ch01_roofline_bench.py`, BF16, 5 runs)

| Value | median | minimum | maximum |
|---|---|---|---|
| Peak compute measured by the lab | 1770.6 TFLOP/s | 1713.9 TFLOP/s | 1776.6 TFLOP/s |
| Peak HBM bandwidth measured by the lab | 6728.7 GB/s | 6720.7 GB/s | 6735.1 GB/s |
| Vector Copy (2 x 256 MiB) bandwidth | 6221.7 GB/s | 6219.3 GB/s | 6225.4 GB/s |
| GEMV M=1, K=N=8192 bandwidth | 5487.1 GB/s | 5472.5 GB/s | 5497.6 GB/s |
| GEMM M=K=N=8192 compute | 1770.62 TFLOP/s | 1713.9 TFLOP/s | 1776.64 TFLOP/s |

The ch01 spec table lists the vendor values for B300: 8 TB/s HBM and 2250 TFLOP/s dense BF16. The measured medians were 84 % (6728.7 of 8000 GB/s) and 79 % (1770.6 of 2250 TFLOP/s) of those vendor values. The lab uses the measured values for its roofs on the B300 path.

### ch02 CUDA core patterns (`nvcc -O3 -arch=sm_103a`, fp32 N=67108864 = 256 MiB, all 5 runs `ALL CHECKS PASSED`)

| Pattern | median | minimum | maximum |
|---|---|---|---|
| copy scalar | 3854.3 GB/s | 3846.3 GB/s | 3854.7 GB/s |
| copy float4 | 5834.9 GB/s | 5812.1 GB/s | 5841.1 GB/s |
| read stride=1 | 1952.7 GB/s | 1938.2 GB/s | 1978.4 GB/s |
| read stride=32 | 196.0 GB/s | 194.5 GB/s | 197.4 GB/s |
| reduce SMEM tree | 1897.4 GB/s | 1896.2 GB/s | 1898.7 GB/s |
| reduce shuffle | 2521.2 GB/s | 2519.2 GB/s | 2521.9 GB/s |

The GB/s of the strided read is effective bandwidth based only on useful bytes. It is not HBM bandwidth. At stride=32 the value is about 90 % lower than at stride=1 (196.0 GB/s vs 1952.7 GB/s). The spread of the 5 runs ((maximum − minimum) ÷ median) was 1.2 % for stride 2, 4.0 % for stride 4, and 1.1 % for stride 8. The cause is the footprint of each stride. The lab (current source) uses 262144 threads, 8 loads per thread, and `footprint = threads x 8 x stride x 4 B`. That gives 8, 16, 32, and 64 MiB for strides 1, 2, 4, and 8, which fit in the 126 MiB L2, so L2 serves those reads. Stride 32 gives 256 MiB, which does not fit, so its reads go to HBM. The thread count changed after the logs above were recorded, so the footprint values come from the source formula, not from those logs.

### ch03 inline PTX and fence (2 runs, `ALL CHECKS PASSED`)

`[A] ld.global.nc`, `[B] cp.async 2-stage`, and `[C/D] bulk+mbarrier` all show `max|err|=0`. The PTX keeps `cp.async.bulk…mbarrier::complete_tx::bytes`, `mbarrier.try_wait.parity`, and `fence.proxy.async.shared::cta` as written. In the sm_103 SASS they appear as `UBLKCP.S.G`, `SYNCS.PHASECHK.TRANS64.TRYWAIT`, and `FENCE.VIEW.ASYNC.S`.

### ch04 GEMM ladder (FP32 SGEMM, M=N=K, `nvcc -O3 -arch=sm_103a`)

Every step shows `max|err|=0` and `ALL CHECKS PASSED`. Unit GFLOP/s, median [minimum, maximum]:

| Step | N=2048 (5 runs) | N=4096 (3 runs) |
|---|---|---|
| cuBLAS sgemm | 57549.2 [57474.7, 57611.0] | 65603.2 [65576.2, 65610.3] |
| 1 naive | 570.4 [570.4, 570.8] | 576.0 [576.0, 576.0] |
| 2 coalesced | 6962.5 [6959.9, 6964.1] | 7194.2 [7193.6, 7197.2] |
| 3 smem tiling | 11025.8 [11025.3, 11028.6] | 10762.4 [10754.2, 10765.0] |
| 4 1D blocktile | 22013.6 [22009.4, 22017.8] | 19698.6 [19683.7, 19703.8] |
| 5 2D blocktile | 34640.6 [34635.0, 34659.9] | 36079.3 [36076.6, 36145.3] |
| 6 2D blocktile+float4 | 38104.9 [38100.8, 38119.7] | 37694.9 [37684.5, 37731.4] |

The fastest hand-written kernel (step 6) reaches 66 % of cuBLAS at N=2048 and 57 % at N=4096.

### ch05 CuTe layout algebra (`ch05_cute_layout_b300.cu`, real CuTe C++, CUTLASS v4.6.1)

Result: **PASS**. The CPU oracle `ch05_cute_layout_cpu.py` also runs. The GPU kernels `eval_layout` (0 mismatches) and `tile_copy` (max|err| = 0, 64x96 fp32) match. The owner table of the thread-value layout matches the oracle, `cosize(logical_product(thr,val)) = 312`, and the output ends with `ALL CHECKS PASSED`.

### ch06 swizzle and bank conflicts (`ch06_swizzle_b300.cu`)

Result: **PASS**, `ALL CHECKS PASSED`. The 32x32 fp32 transpose and the column-read test give the same output for every layout.

| Test | Layout | median time |
|---|---|---|
| ldmatrix 128x64 half tile, 65536 loads per warp | none | 8.2738 ms |
| ldmatrix 128x64 half tile, 65536 loads per warp | swz333 | 1.1244 ms |

The time ratio is 7.36. The fragment mismatches are 0 of 128 words for both layouts. The CuTe `Swizzle<3,4,3>` and `Swizzle<3,3,3>` checks match the chapter values (378, 756).

### ch07 TMA and mbarrier pipeline (`ch07_tma_mbarrier_b300.cu`, 8192 x 8192 bf16)

Result: **PASS**. Every STAGES value is bit-exact (0 mismatching elements of 67108864).

| STAGES | smem per CTA | median | GB/s (read+write, median) |
|---|---|---|---|
| 1 | 9.0 KiB | 0.1348 ms | 1992.1 |
| 2 | 17.0 KiB | 0.0788 ms | 3404.5 |
| 4 | 33.1 KiB | 0.0562 ms | 4779.8 |
| 8 | 65.1 KiB | 0.0477 ms | 5626.2 |

The STAGES=4 run is 2.40 times faster than STAGES=1. A `cudaMemcpy` D2D copy of the same bytes gives 5737.8 GB/s.

The cluster barrier lab (`ch07_cluster_barrier_b300.cu`) prints `PASS` and exits 0.

### ch08 NVFP4, MXFP8, and tcgen05

- `ch08_quant_gemm_b300.py`: **PASS**. The GPU quantizers match the NumPy oracle (the largest difference is 4.44e-16 for NVFP4). The hardware FP8 E4M3 conversion has 0 mismatches of 1048584 values.
  - MXFP8 `scaled_mm`, M=N=2048, K=4096: 1112.7 TFLOP/s (median, whole GPU).
  - NVFP4 `scaled_mm`, same shape: 891.1 TFLOP/s (median, whole GPU).
- `ch08_tcgen05_gemm_b300.cu` (own tcgen05 kernel): **PASS**, 469.5 TFLOP/s at 2048 x 2048 x 4096, max abs error 0.
- The official CUTLASS C++ Blackwell tutorials (01 to 05, tcgen05, TMEM, TMA, and 2-SM) print `Relative error: 0.000000e+00` and `Execution is successful.`
- The official CuTe DSL examples (tutorial GEMMs, NVFP4 and MXFP8 blockscaled GEMMs, and the SM103 blockscaled GEMM) exit 0 with `PASS`. These examples print no time in this run.
- The CPU oracle `ch08_blackwell_nvfp4_tcgen05.py` exits 0 with `ALL CHECKS PASSED`.

The HTML code blocks of ch05 to ch08 (30 harnesses) were built and run where the block has a real `main`. Some blocks are compile-only: the blocks for TMA descriptors in ch07 (`ch07_03`, `ch07_07`) and the Hopper `wgmma` block `ch07_06` (sm_90a only). The chapter text says which blocks run on the B300.

### ch09 FlashAttention Triton (`ch09_flash_attention_triton.py` and `ch09_flash_fwd_chapter_b300.py`)

Lab self-check: the maximum absolute error of the Triton path against float64 is 1.47e-04 for causal=False and 5.07e-04 for causal=True, and `ALL CHECKS PASSED`. The timings come from a separate harness that calls the lab kernels as they are: fp16, 1 head, d=64, BLOCK 64×64, 10 warmup runs, 11 trials × 20 repeats, CUDA events. Medians (µs):

| N | causal | Lab Triton | torch SDPA | naive PyTorch |
|---|---|---|---|---|
| 1024 | no | 16.18 (16.59 TFLOP/s) | 16.34 | 39.75 |
| 4096 | no | 49.96 (85.98 TFLOP/s) | 40.55 | 128.48 |
| 8192 | no | 93.06 (184.61 TFLOP/s) | 75.11 | 564.27 |
| 8192 | yes | 103.67 (82.86 TFLOP/s) | 68.37 | 842.67 |

The lab kernel is 2.46 to 8.13 times faster than naive, but it runs at 0.66 to 1.01 times the speed of torch SDPA.

### ch10 fused add and RMSNorm Triton (`ch10_fused_rmsnorm_triton.py` and `ch10_chapter_blocks_b300.py`)

Lab self-check: the forward maximum absolute error is 3.12e-02 (bf16, tolerance 5e-2), the gradient finite-difference error is at most 3.69e-09, and `ALL CHECKS PASSED`. The chapter blocks B0 to B13 print `ALL CHECKS PASSED` after the tolerance for bf16 outputs was set to 1.5e-1. Timings (bf16, eps 1e-6), medians (µs):

| Shape | Lab fused | unfused eager | add + F.rms_norm | fused effective bandwidth |
|---|---|---|---|---|
| M=4096, D=4096 | 30.48 | 265.44 | 34.74 | 4403.8 GB/s |
| M=8192, D=8192 | 85.41 | 987.72 | 117.44 | 6286.2 GB/s |

The fused kernel is 8.71 to 11.56 times faster than eager, and 1.14 to 1.37 times faster than `F.rms_norm`. The effective bandwidth at M=D=8192 is 79 % of the 8 TB/s vendor value (6286.2 of 8000 GB/s). The "byte ratio 2.00" in the lab table is a model value, not a measurement.

### ch11 profiling, sanitizer, and determinism

- `ch11_ncu_profile_playbook.sh`: every subcommand runs with `--run` (ncu-quick, memory, stall, occupancy, source, full, nsys, sanitize, determinism).
- `ch11_determinism_b300.cu`: an atomic-add sum gives 20 distinct bit patterns over repeated runs. The tree reduction gives 1.
- `ch11_aos_soa_b300.cu`: AoS 217.4 µs and SoA 183.5 µs.
- `ch11_sanitizer_cases_b300.cu`: 6 cases with 4 sanitizer tools. The fixed versions report 0 errors.
- `ch11_python_blocks_b300.py`: `ALL CHECKS PASSED`.

ncu notes: under ncu the SM clock was about 1.0 to 1.1 GHz (the maximum is 2032 MHz), because ncu locks clocks and replays each kernel. So the ncu Duration is longer than the normal speed. For example, the ch04 `sgemm_2d_vec4<128,128,8,8,8>` kernel at N=2048 had Duration 837.50 µs, DRAM 0.52 %, 127 registers per thread, theoretical occupancy 25 %, and achieved occupancy 21.44 %.

### ch12 parallelism and distributed tests

Four ranks cannot share one GPU for the NCCL and NVSHMEM tests. The runtimes refuse it ("Duplicate GPU detected" for NCCL). So the one-GPU tests use one rank or PE.

| Test | Setup | Result |
|---|---|---|
| NCCL all-reduce C program | 1 rank | PASS |
| NCCL all-reduce C program | 4 ranks on 1 GPU | refused by NCCL |
| NVSHMEM ring | 1 PE | PASS |
| NVSHMEM ring | 4 PEs on 1 GPU | refused by NVSHMEM |
| DDP (`ch12_ddp_fsdp_b300.py ddp`) | 4 ranks on 1 GPU (gloo) | PASS, max error 2.445e-07 |
| DDP with NCCL | 1 rank | PASS, max error 0.000e+00 |
| FSDP | 1 rank NCCL | PASS (a trivial 1-way shard) |
| desync (`ch12_desync_b300.py fixed`) | 4 ranks gloo | PASS |

The `bug` mode of the desync lab was not demonstrated on this host, and the multi-GPU sharding is not measured here, because the B300 host had one GPU. A 1-rank all-reduce moves no data, so its time is not a bandwidth result.

### ch13 CuTe DSL (Python, `ch13_cute_dsl_python.py` and the CuTe DSL kernels)

The kernel rows below ran on the B300. Each row shows the median of the repeated runs where more than one run was made.

| Kernel | Source | Result |
|---|---|---|
| K1 elementwise add (fp32 4096x4096) | official Ampere elementwise example | PASS, 5412 GB/s (3 x 64 MiB traffic) |
| K2a dense GEMM, 1 CTA (fp16 4096^3) | official Blackwell dense GEMM | PASS, 1191.4 TFLOP/s (5 runs) |
| K2b dense GEMM, 2 CTA | same file with `--use_2cta_instrs` | PASS, 1458.2 TFLOP/s (5 runs) |
| K3 Hopper dense GEMM (sm_90a) | official Hopper example | compiles for sm_90a. Does not launch on B300 (error 209, no kernel image for the device) |
| K4 persistent dense GEMM | official Blackwell persistent GEMM | PASS, 661.4 TFLOP/s (5 runs) |
| K5b NVFP4 block-scaled GEMM (sm103) | official SM103 example (E2M1 data, E8M0 scale) | PASS, 4183.6 TFLOP/s. That is 31.0 % of the 13500 TFLOP/s vendor value |
| K6 FMHA (4, 1024, 8, 64) fp16 | official Blackwell FMHA | PASS, 127.5 TFLOP/s (5 runs) |
| K7 shared-memory swizzle | written for this book | PASS, 0 vs 224 shared-load bank conflicts |

The GEMM rates are FLOP (2 MNK) divided by time. The K5b vendor percentage uses the NVFP4 dense value of 13500 TFLOP/s from the constants table.

### ch14 Python native CUDA (`ch14_python_native_cuda.py`, GPU translations)

Five GPU translations ran on the B300 (cuda.core, Triton, and cuTile versions of the same kernels).

| Kernel | Result |
|---|---|
| K1 cuda.core copy (coalesced) | 2734 GB/s |
| K2 fused RMSNorm, Triton | 23.749 µs |
| K2 fused RMSNorm, cuTile | 70.603 µs |
| K2 at D=4096, Triton vs cuTile | 24.016 µs vs 72.418 µs (cuTile 3.0 times slower) |

The chooser checks run on the CPU. For sm_103a with TMA, the chooser returns no Ampere path. The last line of the GPU run is `ALL CHECKS PASSED`.

## Links to the chapters

- **ch01 ↔ `ch01_roofline_bench.py`**: the same calculations as sections 3 (Little's law), 5 (occupancy), and 6 (Roofline) of the chapter. It measures on a GPU when one is present. Otherwise it uses the B300, B200, and H100 analytical model. Exercise `ex01`.
- **ch02 ↔ `ch02_cuda_core_patterns.cu`**: float4 vectorization, coalescing (effective bandwidth drops with stride), shuffle vs SMEM reduction, and block scan. Exercise `ex02` computes the same ideas with a CPU model.
- **ch03 ↔ `ch03_ptx_inline_fence.cu`**: `ld.global.nc`, `cp.async` (commit and wait_group), `mbarrier` (init, arrive.expect_tx, try_wait.parity), and `fence.proxy.async`. The PTX and SASS dump method is in the file header. Exercise `ex03`.
- **ch04 ↔ `ch04_gemm_ladder.cu`**: the six-step ladder (naive, coalesced, SMEM tiling, 1D and 2D blocktile, float4), compared with cuBLAS. Exercise `ex04`.
- **ch05 ↔ `ch05_cute_layout_cpu.py` and `ch05_cute_layout_b300.cu`**: sections 2 to 4 (IntTuple, colex, layout function), 7 (composition), and 11 (thread-value layout). The CPU model and the CuTe C++ check agree. Exercise `ex05`.
- **ch06 ↔ `ch06_swizzle_verifier.py` and `ch06_swizzle_b300.cu`**: bank numbers for section 2 (conflict degree), sections 6 and 7 (XOR swizzle, CuTe `Swizzle<B,M,S>`), and section 8 (TMA modes). Exercise `ex06`.
- **ch07 ↔ `ch07_mbarrier_pipeline_sim.py`, `ch07_tma_mbarrier_b300.cu`, and `ch07_cluster_barrier_b300.cu`**: sections 4 to 6 (mbarrier phase, S-stage ring, stage count sizing), and the B300 TMA pipeline. Exercise `ex07`.
- **ch08 ↔ `ch08_blackwell_nvfp4_tcgen05.py`, `ch08_quant_gemm_b300.py`, `ch08_tcgen05_gemm_b300.cu`, and `ch08_tcgen05_cute_dsl_b300.py`**: the CPU oracle for sections 3 (TMEM size) and 7 (FP8, MXFP8, and NVFP4 quantization), and the B300 tcgen05 kernels. Exercise `ex08`.
- **ch09 ↔ `ch09_flash_attention_triton.py` and `ch09_flash_fwd_chapter_b300.py`**: sections 2 (online softmax) and 3 to 4 (FlashAttention 1 and 2 tiling). Exercise `ex09`.
- **ch10 ↔ `ch10_fused_rmsnorm_triton.py` and `ch10_chapter_blocks_b300.py`**: sections 1 (fusion and HBM round trips), 2 (Triton), and 4 (custom op and autograd). Exercise `ex10`.
- **ch11 ↔ `ch11_ncu_profile_playbook.sh` and the `ch11_*_b300` files**: ncu sections, filters, and launch-skip, the nsys timeline, four sanitizer tools, and the determinism audit. Exercise `ex11`.
- **ch12 ↔ `ch12_parallelism_estimator.py` and the `ch12_*_b300` files**: sections 2 (ring all-reduce cost), 4 (16 B of memory per parameter), and 5 (overlap). The Llama-3-70B shape table in the lab is output that appears only in the lab. Section 10 of the chapter explains only why that value (71.3 GB) differs from the section 4.6 estimate (68.125 GB). Exercise `ex12`.
- **ch13 ↔ `ch13_cute_dsl_python.py`**: the CuTe DSL layout, copy, and GEMM kernels and their measured results in the chapter section "B300 measured" (`chapters/ch13_cute_dsl_python.html#b300-measured`).
- **ch14 ↔ `ch14_python_native_cuda.py`**: the cuda.core, Triton, and cuTile translations and the chooser. The measured results are in the chapter section "B300 measured" (`chapters/ch14_python_native_cuda_cutile.html#b300-measured`).
- **ch15 ↔ `ch15/ch15_moe_nvfp4_cpu.py` and `ch15/exp1..exp5_*_b300.py`**: Worked Examples 1–5 on CPU plus SM103 `K=96` vs SM100 `K=64` grouped GEMM, DeepSeek-V3 router + GPU `moe_align_block_size`, Swap-AB decode vs prefill crossover, fused SwiGLU + dynamic NVFP4 quantization, and dual-stream CUDA Graph shared-expert overlap (`labs/ch15/logs/`). Exercise `ex15`.
- **ch16 ↔ `ch16/ch16_scheduler_oracle_cpu.py` and `ch16/exp1..exp5_*_b300.*`**: Worked Examples 1–5 on CPU plus SM103 CLC vs Static/Atomic/Stream-K/CuTe-DSL/Triton schedulers, cross-CTA `.release.gpu`/`.acquire.gpu` litmus & sense-reversing barrier, 640-thread register cliff + `setmaxnreg`, single-layer Transformer megakernel vs Eager/Inductor+CUDA Graph, and L2 eviction hints (`labs/ch16/logs/`). Exercise `ex16`.

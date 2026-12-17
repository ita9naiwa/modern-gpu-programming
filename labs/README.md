# Modern GPU Programming labs

## Start with a lab

Pick a question from the table. Open the Python file and predict the first result before running it. Each file works on its own with Python 3.9 or later and the standard library. Run these commands from the directory containing the file.

```bash
python3 ch02_first.py
python3 ch02_first.py --stride 1
python3 ch02_first.py --pitch 5
```

In the first experiment, find thread 3. Changing the stride moves its third read from slot 13 to slot 14. If you expected the starting slot to stay fixed, work out the six [complement offsets](https://ita9naiwa.github.io/gpu-bible/chapters/ch02.html#ch05:complement). In the second experiment, changing the pitch fixes a [bank conflict](https://ita9naiwa.github.io/gpu-bible/chapters/ch02.html#ch05:tv-banks). Check the address of lane 1 before you try a vector load.

Run each file once with its defaults and once with the option shown. Follow the topic link for the calculation. The programs model the examples on a CPU. To measure a kernel or inspect machine code, follow the lab named at the top of each file.

| Explanation | Python file | Change one input | What to explain |
|---|---|---|---|
| [01 · Roofline](https://ita9naiwa.github.io/gpu-bible/chapters/ch01.html#ch01:roofline) | [`ch01_first.py`](ch01_first.py) | `--time-us 90` | Would 8.95 TB/s fit through an 8 TB/s interface? |
| [02 · Complement and TV layouts](https://ita9naiwa.github.io/gpu-bible/chapters/ch02.html#ch05:complement) | [`ch02_first.py`](ch02_first.py) | `--pitch 5` | Which bank conflict disappears, and why must the wide load stop? |
| [03 · Coalescing](https://ita9naiwa.github.io/gpu-bible/chapters/ch03.html#ch02:transactions) | [`ch03_first.py`](ch03_first.py) | `--offset 1` | Why do ten sector requests touch only nine distinct sectors? |
| [04 · Async copy groups](https://ita9naiwa.github.io/gpu-bible/chapters/ch04.html#ch03:p04) | [`ch04_first.py`](ch04_first.py) | `--skip-empty` | Why does tile 6 lose its completion guarantee? |
| [05 · FP32 atomics](https://ita9naiwa.github.io/gpu-bible/chapters/ch05.html#ch11:determinism) | [`ch05_first.py`](ch05_first.py) | `--ones 1` | How can every order give the same wrong sum? |
| [06 · Bank conflicts](https://ita9naiwa.github.io/gpu-bible/chapters/ch06.html#ch06:vector-phases) | [`ch06_first.py`](ch06_first.py) | `--xor` | Why do 32 vector wavefronts fall to four? |
| [07 · GEMM](https://ita9naiwa.github.io/gpu-bible/chapters/ch07.html#ch04:step1-2) | [`ch07_first.py`](ch07_first.py) | `--pitch 4097` | Why do packed loads of B now need five sectors? |
| [08 · TMA and mbarrier](https://ita9naiwa.github.io/gpu-bible/chapters/ch08.html#ch07:mbarrier) | [`ch08_first.py`](ch08_first.py) | `--expect 8192` | Which of the two tiles is missing when the barrier opens? |
| [09 · Blackwell MMA](https://ita9naiwa.github.io/gpu-bible/chapters/ch09.html#ch08:tcgen05) | [`ch09_first.py`](ch09_first.py) | `--k 64` | Why does the wrong accumulator reset now pass? |
| [10 · Fused RMSNorm](https://ita9naiwa.github.io/gpu-bible/chapters/ch10.html#ch10:triton) | [`ch10_first.py`](ch10_first.py) | `--width 8` | Why does using the tile size as the divisor now work? |
| [11 · Online softmax](https://ita9naiwa.github.io/gpu-bible/chapters/ch11.html#ch09:by-hand-two-tiles) | [`ch11_first.py`](ch11_first.py) | `--tile 4` | How does one large tile hide a missing rescaling step? |
| [12 · CuTe swizzles](https://ita9naiwa.github.io/gpu-bible/chapters/ch12.html#ch13:swizzle) | [`ch12_first.py`](ch12_first.py) | `--shift 6` | Why does the store move from byte 648 to byte 660? |
| [13 · Warp reductions](https://ita9naiwa.github.io/gpu-bible/chapters/ch13.html#ch14:map) | [`ch13_first.py`](ch13_first.py) | `--layout contiguous` | Which two values now share a warp? |
| [14 · Ring all-reduce](https://ita9naiwa.github.io/gpu-bible/chapters/ch14.html#ch12:collectives) | [`ch14_first.py`](ch14_first.py) | `--ranks 8` | Why does each rank send 3.5 GB for a 2 GB input? |
| [15 · Expert routing](https://ita9naiwa.github.io/gpu-bible/chapters/ch15.html#ch15:histogram-scan) | [`ch15_first.py`](ch15_first.py) | `--tile 1` | Which padding slots hid an assignment for token 3? |
| [16 · Stream-K](https://ita9naiwa.github.io/gpu-bible/chapters/ch16.html#ch16:stream-k) | [`ch16_first.py`](ch16_first.py) | `--tiles 148` | What happened to the work in the last partial wave? |
| [17 · Compiler vectorization](https://ita9naiwa.github.io/gpu-bible/chapters/ch17.html#ch17:tt-divisibility) | [`ch17_first.py`](ch17_first.py) | `--div 1` | Which thread owns element 9, and how many loads does it issue? |

## Run the longer experiments

Run the commands from the **repository root**, the directory containing `labs/` and `exercises/`. On Linux or macOS, start with Python 3.10–3.13. The longer CPU labs use NumPy. The exercise checks use pytest.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install 'numpy>=2,<3' pytest
python labs/ch01_roofline_bench.py
```

Find the BF16 placement table. A matrix–vector product reads nearly every weight for one multiply and one add. At two bytes per weight, that gives about **one FLOP per byte**. The table marks it `MB` for memory-bound. Now find the square matrix product. Reusing the same weights across many rows moves it into the compute-bound region (`CB`).

On a CPU the script prints `[GPU path skipped]`, uses a model with recorded B300 reference values and ends with `ALL CHECKS PASSED`. This checks the arithmetic. To measure your own hardware, run it again in a CUDA-enabled PyTorch environment and check which device it reports.

Try [Exercise 01](../exercises/problems/ex01_roofline_occupancy.md) before opening the [reference solution](../exercises/solutions/ex01_roofline_occupancy.py). These tests check the supplied solution and the worked practice problems respectively.

```bash
python -m pytest -q exercises/test_part1.py -k ex01
python -m pytest -q exercises/test_practice_ch01.py
```

## Continue with the chapter labs and exercises

For Chapter 7, look for `ch07` in the lab names and `ex07` in the exercises. The same convention applies to all 17 chapters. Archived logs preserve the labels printed by earlier versions. Use the directory name and the kernel name to match an old run to the current chapter.

Each row gives a follow-up command that works without a GPU. Use the chapter link for the explanation and the exercise link to try a new input. A GPU section marked `SKIP` means that section did not run.

| Chapter | From the repository root | What to check | Exercise |
|---|---|---|---|
| [01 · Hardware](../chapters/ch01.md) | `python labs/ch01_roofline_bench.py` | Compare GEMV and GEMM in the placement table. | [ex01](../exercises/problems/ex01_roofline_occupancy.md) |
| [02 · CuTe layout algebra](../chapters/ch02.md) | `python labs/ch02_cute_layout_cpu.py` | Check that each element has one owner in the thread–value map. | [ex02](../exercises/problems/ex02_cute_layout.md) |
| [03 · Coalescing](../chapters/ch03.md) | `python -m pytest -q exercises/test_part1.py -k ex03` | Count the sectors touched by a warp as the stride grows. | [ex03](../exercises/problems/ex03_coalescing_reduction.md) |
| [04 · PTX](../chapters/ch04.md) | `python -m pytest -q exercises/test_part1.py -k ex04` | Find the missing fence and track the barrier phase. | [ex04](../exercises/problems/ex04_ptx_proxy.md) |
| [05 · Profiling](../chapters/ch05.md) | `bash labs/ch05_ncu_profile_playbook.sh ncu-quick -- ./ch07 2048` | Read the printed Nsight command. The binary is only needed for `--run`. | [ex05](../exercises/problems/ex05_ncu_triage.md) |
| [06 · Swizzles](../chapters/ch06.md) | `python labs/ch06_swizzle_verifier.py` | Compare bank conflicts before and after the XOR. | [ex06](../exercises/problems/ex06_swizzle_banks.md) |
| [07 · GEMM](../chapters/ch07.md) | `python -m pytest -q exercises/test_part2.py -k ex07` | Check tile reuse and the case where a tile extends past the matrix. | [ex07](../exercises/problems/ex07_gemm_tiling.md) |
| [08 · Pipelines](../chapters/ch08.md) | `python labs/ch08_mbarrier_pipeline_sim.py` | Follow a stage through the ring until its phase flips. | [ex08](../exercises/problems/ex08_mbarrier_pipeline.md) |
| [09 · Blackwell](../chapters/ch09.md) | `python labs/ch09_blackwell_nvfp4_tcgen05.py` | Check quantization error and the TMEM budget. | [ex09](../exercises/problems/ex09_nvfp4_tmem.md) |
| [10 · Fusion](../chapters/ch10.md) | `python labs/ch10_fused_rmsnorm_triton.py` | Compare residual traffic and the numerical gradients. | [ex10](../exercises/problems/ex10_fusion_traffic.md) |
| [11 · FlashAttention](../chapters/ch11.md) | `python labs/ch11_flash_attention_triton.py` | Compare the online and full softmax results. | [ex11](../exercises/problems/ex11_online_softmax.md) |
| [12 · CuTe Python](../chapters/ch12.md) | `python labs/ch12_cute_dsl_python.py` | Check layouts and match the excerpt to the archived kernel. | [ex12](../exercises/problems/ex12_cute_dsl_python.md) |
| [13 · GPU programming models](../chapters/ch13.md) | `python labs/ch13_python_native_cuda.py` | Check backend choices. A CPU run can report `0 / 6` translations. | [ex13](../exercises/problems/ex13_python_native_cuda.md) |
| [14 · Distributed execution](../chapters/ch14.md) | `python labs/ch14_parallelism_estimator.py` | Follow the four-rank ring. Each rank sends 360 elements for 240 inputs. | [ex14](../exercises/problems/ex14_parallelism_sizing.md) |
| [15 · Mixture of experts](../chapters/ch15.md) | `python labs/ch15/ch15_moe_nvfp4_cpu.py` | Find the 292 live TMEM columns and the 512-column allocation. | [ex15](../exercises/problems/ex15_moe_nvfp4_grouped_gemm.md) |
| [16 · Megakernels](../chapters/ch16.md) | `python labs/ch16/ch16_scheduler_oracle_cpu.py` | The last example fits 61,440 registers where a uniform allocation needs 66,560. | [ex16](../exercises/problems/ex16_megakernels_persistent_scheduling.md) |
| [17 · Compiler internals](../chapters/ch17.md) | `python labs/ch17/ch17_inspect_all.py` | Decode a 128-bit instruction and check the scoreboard fields. | [ex17](../exercises/problems/ex17_gpu_compiler_internals.md) |

For Chapters 1–6 use `test_part1.py` with `-k exNN`. Chapters 7–12 use `test_part2.py` with the same filter. For Chapters 13–17, `test_practice_chNN.py` checks both the exercise and the practice problems. The [exercise guide](../exercises/README.md) also lists the extra problems.

For example, to work through Chapter 7, predict how many times a tile of A can be reused, then run both sets of tests.

```bash
python -m pytest -q exercises/test_part2.py -k ex07
python -m pytest -q exercises/test_practice_ch07.py
```

### Check the full CPU path

In the CPU environment above, this Bash loop runs the 17 opening experiments and the 13 longer Python labs and prints the profiler command for Chapter 5. The two exercise suites cover the calculations behind the CUDA-only examples in Chapters 3, 4 and 7. Chapter 8 needs only the Python standard library.

```bash
(
  set -e
  for lab in labs/ch??_first.py; do python "$lab"; done
  for lab in \
    ch01_roofline_bench ch02_cute_layout_cpu ch06_swizzle_verifier \
    ch08_mbarrier_pipeline_sim ch09_blackwell_nvfp4_tcgen05 \
    ch10_fused_rmsnorm_triton ch11_flash_attention_triton \
    ch12_cute_dsl_python ch13_python_native_cuda ch14_parallelism_estimator \
    ch15/ch15_moe_nvfp4_cpu ch16/ch16_scheduler_oracle_cpu ch17/ch17_inspect_all
  do
    python "labs/$lab.py"
  done
  bash labs/ch05_ncu_profile_playbook.sh ncu-quick -- ./ch07 2048
  python -m pytest -q exercises/test_part1.py exercises/test_part2.py
)
```

## Use Google Colab

Notebook numbers group related experiments. The chapter numbers in the second column follow the book. Check the runtime GPU before attempting an architecture-specific kernel.

| Notebook | Chapters | Experiments |
|---|---|---|
| [Open 01](https://colab.research.google.com/github/sizigi/modern-gpu-programming/blob/main/colab/01_foundations_cuda_gemm.ipynb) | 1, 3, 4, 7 | Roofline, coalescing, PTX and GEMM |
| [Open 02](https://colab.research.google.com/github/sizigi/modern-gpu-programming/blob/main/colab/02_cute_layout_swizzle.ipynb) | 2, 6 | CuTe layouts and swizzles |
| [Open 03](https://colab.research.google.com/github/sizigi/modern-gpu-programming/blob/main/colab/03_hopper_blackwell_async.ipynb) | 8, 9 | Asynchronous pipelines and Blackwell |
| [Open 04](https://colab.research.google.com/github/sizigi/modern-gpu-programming/blob/main/colab/04_flash_attention_triton.ipynb) | 10, 11 | Fusion and online softmax |
| [Open 05](https://colab.research.google.com/github/sizigi/modern-gpu-programming/blob/main/colab/05_profiling_distributed.ipynb) | 5, 14 | Profiling and distributed execution |
| [Open 06](https://colab.research.google.com/github/sizigi/modern-gpu-programming/blob/main/colab/06_python_native_cute_dsl_cutile.ipynb) | 12, 13 | CuTe Python, cuTile and cuda.core |

## Run a kernel and profile it

On a B300 with CUDA Toolkit 13.4 and cuBLAS, build the Chapter 7 FP32 ladder with line information. The input size must be a multiple of 128.

```bash
nvcc -O3 -std=c++17 -lineinfo -arch=sm_103a labs/ch07_gemm_ladder.cu -o ch07 -lcublas
./ch07 2048
```

Compare each of the six kernels with cuBLAS. Look for `max|err|` and `ALL CHECKS PASSED` before comparing GFLOP/s. The first two kernels change which matrix elements neighboring threads read. The next four introduce shared memory, register tiles and vector loads. Try `./ch07 4096` to see how the gap to cuBLAS changes.

The Chapter 5 playbook prints its commands by default. Run the first line to inspect the profiler settings and the second to collect a report with Nsight Compute.

```bash
bash labs/ch05_ncu_profile_playbook.sh ncu-quick -- ./ch07 2048
bash labs/ch05_ncu_profile_playbook.sh ncu-quick --run -- ./ch07 2048
```

Run `bash labs/ch05_ncu_profile_playbook.sh help` to see the Nsight Systems, Compute Sanitizer and determinism commands. On another GPU, check the counter names with `ncu --query-metrics`. Profiled kernels may run at different clocks and undergo multiple replays. Use an ordinary run for timing.

### Build targets and dependencies

- For the Chapter 3 and 4 examples and the FP32 ladder, use `-arch=sm_90` on H100 or `-arch=sm_100a` on B200. Chapter 3 and the `cp.async` example require SM80 or newer. The bulk copy and barrier path in Chapter 4 needs SM90 or newer. Check the output for skipped cases.
- The Blackwell builds below use the architecture-specific flags from the B300 runs. Keep `-gencode arch=compute_103a,code=sm_103a` for the `tcgen05` examples that needed that spelling. Some upstream CUTLASS C++ tutorials rejected compute capability 10.3. The recorded runs of those tutorials used copies with only that device check changed. Hopper `wgmma` code built for `sm_90a` cannot run on B300.
- Set `CUTLASS` to a CUTLASS source checkout for commands that include its headers. The Chapter 9 CuTe Python wrapper can use `CUTLASS_DIR` pointing to [the recorded checkout](https://github.com/NVIDIA/cutlass/tree/fec108a57c92430cf2802ca970302ba12fe01e5d). For Python GPU labs, use an environment with the dependencies in the file header. The [B300 environment](#b300-python-environment) gives the versions for the later experiments.

### CUDA and Python companions

Build the C++ binaries in the repository root so the profiler commands below can find them. A successful check may print `PASS` or `ALL CHECKS PASSED`. If a script skips a backend, check its dependencies before comparing results. For Chapter 1, `bash labs/ch01_run_hw_constants_b300.sh` also builds a temporary binary and records clocks, PCIe, L2 and shared-memory behavior.

| Chapter | Build or run | Check |
|---|---|---|
| 01 | `nvcc -O3 -std=c++17 -arch=sm_103a labs/ch01_latency_b300.cu -o ch01_latency_b300 && ./ch01_latency_b300` | `ALL CHECKS PASSED`. One `REGION` line per repeat (ns and cycles per dependent load) |
| 01 | `nvcc -O3 -std=c++17 -arch=sm_103a labs/ch01_occupancy_b300.cu -o ch01_occupancy_b300 && ./ch01_occupancy_b300` | `ALL CHECKS PASSED`. Compare H1, H2 and H3 with the runtime API. |
| 01 | `nvcc -O3 -std=c++17 -arch=sm_103a labs/ch01_b300_hw_constants_b300.cu -o ch01_hw_constants -lcuda && ./ch01_hw_constants` | L2, shared memory and PCIe rates |
| 01 | `python labs/ch01_cute_basics_b300.py` | Basic CuTe kernels |
| 02 | `nvcc -std=c++17 -arch=sm_103a --expt-relaxed-constexpr -I"$CUTLASS/include" labs/ch02_cute_layout_b300.cu -o ch02_cute_b300 && ./ch02_cute_b300` | CuTe and CPU layout agreement |
| 02 | `python labs/ch02_cute_layout_dsl_b300.py` | Layout checks in Python |
| 03 | `nvcc -O3 -std=c++17 -arch=sm_103a labs/ch03_atomics_b300.cu -o ch03_atomics_b300 && ./ch03_atomics_b300` | `ALL CHECKS PASSED`. Both totals equal 2^26 |
| 03 | `nvcc -O3 -std=c++17 -arch=sm_103a labs/ch03_cuda_core_patterns.cu -o ch03 && ./ch03` | Compare useful bandwidth at strides 1 and 32. |
| 03 | `python labs/ch03_cute_dsl_b300.py` | Copies, reductions and scans |
| 04 | `nvcc -O3 -std=c++17 -arch=sm_103a labs/ch04_ptx_inline_fence.cu -o ch04 && ./ch04` | Check all copy paths. The source header shows how to inspect PTX and SASS. |
| 04 | `python labs/ch04_vec_add_cute_b300.py` | Vector addition |
| 05 | `nvcc -O3 -lineinfo -arch=sm_103a labs/ch05_aos_soa_b300.cu -o ch05_aos_soa && ./ch05_aos_soa` | Compare AoS and SoA time. |
| 05 | `nvcc -O3 -lineinfo -arch=sm_103a labs/ch05_determinism_b300.cu -o ch05_determinism && ./ch05_determinism` | Compare the number of distinct sums. |
| 05 | `nvcc -O1 -lineinfo -arch=sm_103a labs/ch05_sanitizer_cases_b300.cu -o ch05_sanitizer_cases && compute-sanitizer --tool memcheck ./ch05_sanitizer_cases scale_fixed` | Expect zero errors. See the header for the deliberately faulty cases. |
| 05 | `python labs/ch05_python_blocks_b300.py` | PyTorch and Triton checks |
| 05 | `python labs/ch05_cute_python_b300.py` | Profiling cases in CuTe Python |
| 06 | `nvcc -O3 -std=c++17 -arch=sm_103a --expt-relaxed-constexpr -I"$CUTLASS/include" labs/ch06_swizzle_b300.cu -o ch06_b300 && ./ch06_b300` | Check the transpose for every layout. |
| 06 | `python labs/ch06_swizzle_cute_b300.py` | Bank conflicts |
| 07 | `nvcc -O3 -std=c++17 -arch=sm_103a -Xptxas -v labs/ch07_tiles_bf16_b300.cu -o ch07_tiles_bf16_b300 && ./ch07_tiles_bf16_b300 4096` | `ALL CHECKS PASSED`. `-Xptxas -v` prints the register count of each tile |
| 07 | `nvcc -O3 -std=c++17 --expt-relaxed-constexpr -DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK -gencode arch=compute_103a,code=sm_103a -I"$CUTLASS/include" labs/ch07_tensor_core_ladder_b300.cu -o ch07_tc_ladder -lcublas -lcublasLt -lcuda && ./ch07_tc_ladder` | `ALL CHECKS PASSED`. BF16 Tensor Core ladder (`mma.sync` -> `tcgen05` -> `cuBLASLt`, `ch07_evidence/`) |
| 07 | `python labs/ch07_gemm_ladder_dsl_b300.py` | FP32 and BF16 GEMM in CuTe Python |
| 08 | `nvcc -O3 -std=c++17 -arch=sm_103a labs/ch08_tma_mbarrier_b300.cu -o ch08_b300 -lcuda && ./ch08_b300 8192` | `ALL CHECKS PASSED` |
| 08 | `nvcc -O2 -std=c++17 -gencode arch=compute_103a,code=sm_103a labs/ch08_cluster_barrier_b300.cu -o ch08_cluster_barrier && ./ch08_cluster_barrier` | prints `PASS`, exit 0 |
| 08 | `python labs/ch08_tma_pipeline_cute_b300.py` | TMA pipeline |
| 09 | `python labs/ch09_quant_gemm_b300.py` | FP8 and NVFP4 quantization checks |
| 09 | `python labs/ch09_tcgen05_cute_dsl_b300.py` | `PASS` for a one-CTA GEMM |
| 09 | `nvcc -O2 -std=c++17 --expt-relaxed-constexpr -DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK -gencode arch=compute_103a,code=sm_103a -I"$CUTLASS/include" -I"$CUTLASS/tools/util/include" labs/ch09_tcgen05_gemm_b300.cu -o ch09_tcgen05_gemm -lcuda && ./ch09_tcgen05_gemm` | `ALL CHECKS PASSED` for mode 0 |
| 09 | `python labs/ch09_lowprec_peak_sweep_b300.py` | Compare precision ceilings using PyTorch and CuTe DSL. |
| 09 | `nvcc -O3 -std=c++17 --expt-relaxed-constexpr -DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK -gencode arch=compute_103a,code=sm_103a -I"$CUTLASS/include" labs/ch09_tmem512_cluster_mcast_b300.cu -o ch09_tmem512_mcast -lcuda && ./ch09_tmem512_mcast` | 512-column TMEM limit, DSMEM and cluster multicast |
| 09 | `python labs/ch09_tmem_lifecycle_cute_b300.py` | Tensor memory allocation and release |
| 10 | `python labs/ch10_compile_timing_b300.py` | Compare compiled and eager RMSNorm. |
| 10 | `python labs/ch10_chapter_blocks_b300.py` | Triton and PyTorch chapter examples |
| 10 | `python labs/ch10_cute_fusion_b300.py` | CuTe forward and autograd checks |
| 11 | `python labs/ch11_flash_fwd_chapter_b300.py` | Triton forward pass |
| 11 | `nvcc -O3 -std=c++17 -arch=sm_103a labs/ch11_sfu_exp2_b300.cu -o ch11_sfu_exp2 && ./ch11_sfu_exp2` | Compare `MUFU.EX2` with `MUFU.LG2` and polynomial emulation. |
| 11 | `python labs/ch11_fa4_fwd_bwd_b300.py` | FA4, cuDNN SDPA and Triton. Use `--dry-configs` to inspect shapes with dependencies installed. |
| 11 | `python labs/ch11_flash_fwd_cute_b300.py` | Attention forward pass |
| 12 | `python labs/ch12_advanced_patterns_b300.py` | Advanced CuTe patterns |
| 13 | `python labs/ch13_cute_twins_b300.py` | Compare implementations in CuTe Python |
| 14 | `python labs/ch14_inference_and_overlap_b300.py` | Graph replay and paged KV cache checks with FlashInfer and Triton |
| 14 | `nvcc -O3 -std=c++17 -arch=sm_103a labs/ch14_sm_contention_b300.cu -o ch14_sm_contention -lcublas && ./ch14_sm_contention` | Compare copy engines and competing CTAs. |
| 14 | `python labs/ch14_sm_contention_cute_b300.py` | Persistent CTAs running alongside a GEMM |

### Chapter 14 on one node

Use one process per visible GPU for NCCL and NVSHMEM. Four ranks sharing one GPU cannot reproduce the four-device experiment. With one GPU, set `--nproc_per_node=1` for the first three commands. A one-rank sum checks the API but sends no data to a peer. The last example needs rank 3 to trigger the bad batch.

```bash
torchrun --standalone --nproc_per_node=4 labs/ch14_ddp_fsdp_b300.py ddp
torchrun --standalone --nproc_per_node=4 labs/ch14_ddp_fsdp_b300.py fsdp
torchrun --standalone --nproc_per_node=4 labs/ch14_symm_mem_and_graph_cute_b300.py
torchrun --standalone --nproc_per_node=4 labs/ch14_desync_b300.py fixed
```

Look for `PASS` on each training rank and compare the final weights with the single-GPU reference. Use `allreduce` in place of `ddp` to check that four ranks filled with 1, 2, 3 and 4 all get 10. In the fixed desynchronization test, all four ranks skip the same step and finish four gradient sums. The separate `bug` mode deliberately breaks collective order and can hang until a timeout.

For the C++ checks set `NCCL` and `NVSHMEM` to the installation directories containing `include/` and `lib/`. The following Bash commands match the single-node bootstrap settings in the [four-GPU log](ch14_evidence/raw/four_gpu_check.log). Each program takes a rank, a rank count and a fresh shared filename. Rank 0 creates the file.

```bash
nvcc -O2 -arch=sm_103a -I"$NCCL/include" labs/ch14_nccl_allreduce_b300.cu \
  -o ch14_nccl_allreduce -L"$NCCL/lib" -l:libnccl.so.2
nvcc -O2 -rdc=true -arch=sm_103a -I"$NVSHMEM/include" labs/ch14_nvshmem_ring_b300.cu \
  -o ch14_nvshmem_ring -L"$NVSHMEM/lib" -l:libnvshmem_host.so.3 -lnvshmem_device -lcuda

export LD_LIBRARY_PATH="$NCCL/lib:$NVSHMEM/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export NCCL_IB_DISABLE=1 NCCL_SOCKET_IFNAME=lo
export NVSHMEM_BOOTSTRAP=UID NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME=lo
run_ring_check() (
  set -e
  uid_dir=$(mktemp -d)
  pids=()
  for rank in 0 1 2 3; do
    "$1" "$rank" 4 "$uid_dir/uid" &
    pids+=("$!")
  done
  status=0
  for pid in "${pids[@]}"; do
    wait "$pid" || status=1
  done
  exit "$status"
)
run_ring_check ./ch14_nccl_allreduce
run_ring_check ./ch14_nvshmem_ring
```

Expect zero maximum error on every rank. In the NVSHMEM ring, rank 0 receives from rank 3. In the NCCL graph the kernel adds one before the reduction, so the four initial values now sum to 14.

## B300 Python environment

For Chapters 15–17 the following `uv` commands install the Linux packages in the [Chapter 15 log](ch15/logs/env_ch15.log). Use a separate environment from the CPU examples. Point `PYTHON` to the interpreter you want the experiment runners to use. Other chapters may need additional backends, including `flash-attn-4` for the Chapter 11 FA4 comparison.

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

### Run one experiment in Chapters 15–17

The runners write to the chapter’s `logs/` directory, replacing earlier results with the same name. Use a separate checkout to keep the recorded logs intact. Each runner takes an experiment number from 1 to 5. Append `--with-ncu` for experiments that collect optional Nsight Compute counters.

```bash
export PYTHON="$HOME/.local/envs/carbon-b300/bin/python"
bash labs/ch15/run_ch15_exp.sh 1
bash labs/ch16/run_ch16_exp.sh 3
bash labs/ch17/run_ch17_exp.sh 3
```

- [Chapter 15](ch15/) starts with grouped NVFP4 GEMM. Compare the same routing distribution and matrix dimensions before comparing K tiles. Experiments 2–5 cover routing and padding, decode versus prefill, fused SwiGLU quantization and shared-expert overlap. [Repeated runs](ch15/logs/runs/) are available for experiments 3 and 4.
- [Chapter 16](ch16/) experiment 3 changes the register allocation of a 640-thread block. Look for `EXP3_CUDA_SUCCESS`. Experiment 1 needs `CUTLASS_DIR` set to a full checkout including the dynamic persistent GEMM Python example. Experiments 2, 4 and 5 cover cross-block synchronization, a Transformer layer and L2 eviction hints.
- [Chapter 17](ch17/) experiment 3 follows an input through `mlir-opt`, `mlir-translate`, `opt`, `llc` and `ptxas` to a runnable kernel. Set `LLVM23_PREFIX` to the LLVM/MLIR installation containing `bin/` if needed. The [reference toolchain](ch17/logs/env_ch17.log) used LLVM 23.1.7. Experiments 1, 2, 4 and 5 compare compiler output, layout conversions, address spaces and register spills. Check for `ALL CHECKS PASSED` in Chapters 15 and 17.

Each directory also has `run_chNN_b300_part_a.sh` and `run_chNN_b300_part_b.sh` for grouped runs. To regenerate the Chapter 15 figures, use a separate Python environment with CairoSVG, Matplotlib, Pillow and NumPy. The generator overlays [experiment 3](ch15/logs/exp3_decode_prefill.log) on Figure 5 unless you pass `--analytical-only`.

```bash
uv venv --python 3.13 "$HOME/.local/envs/ch15-figs"
uv pip install -p "$HOME/.local/envs/ch15-figs/bin/python" cairosvg matplotlib pillow numpy
FIG_PYTHON="$HOME/.local/envs/ch15-figs/bin/python" python3 labs/ch15/make_ch15_figures.py
```

## Reproduce hardware counters

Build `ch01_hw_constants`, `ch07_tc_ladder`, `ch09_tmem512_mcast` and `ch11_sfu_exp2` with the commands above. Compare the output below with the recorded [cache](ch01_evidence/ncu/), [GEMM](ch07_evidence/ncu/), [multicast](ch09_evidence/ncu/) and [attention](ch11_evidence/ncu/) counters. The last two launches require the Chapter 11 Python dependencies.

```bash
# ch01 L2 sector hit rate (64 MiB) & shared-memory LDS.128 wavefronts
ncu --clock-control none --cache-control none --metrics lts__t_bytes.sum,lts__t_sector_hit_rate.pct,dram__bytes_read.sum,l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum,sm__cycles_active.avg -k regex:stream_read -s 1 -c 1 ./ch01_hw_constants --only l2_64m
ncu --clock-control none --metrics lts__t_bytes.sum,lts__t_sector_hit_rate.pct,dram__bytes_read.sum,l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum,sm__cycles_active.avg -k regex:smem_lds128 -c 1 ./ch01_hw_constants --only smem_bw

# ch07 8192^3 BF16 tcgen05 DRAM & L2 swizzle / multicast bytes
for m in swizzle1 swizzle8 2sm_mcast; do
  ncu --clock-control none --metrics dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum,lts__t_sector_hit_rate.pct,sm__throughput.avg.pct_of_peak_sustained_elapsed -k regex:rung9c -c 1 ./ch07_tc_ladder --only "$m"
done

# ch09 8192^3 BF16 cluster multicast sweep (1x1..4x4)
for m in mcast_1x1 mcast_2x1_2sm mcast_2x2_1sm mcast_2x2_2sm mcast_4x2_2sm mcast_4x4_2sm; do
  ncu --clock-control none --metrics dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum,lts__t_sector_hit_rate.pct,sm__throughput.avg.pct_of_peak_sustained_elapsed -k regex:cluster_mcast -c 1 ./ch09_tmem512_mcast --only "$m"
done

# ch11 SM103 SFU XU/FMA pipe utilization & FA4 vs Triton DRAM/L2 bytes
for m in mufu_ex2 mufu_lg2 fa4_emu2 hybrid_4_2 mixed_1_4; do
  ncu --clock-control none --metrics smsp__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active,smsp__inst_executed_pipe_xu.avg.per_cycle_active,smsp__inst_executed_pipe_fma.avg.pct_of_peak_sustained_active,smsp__inst_executed_pipe_fma.avg.per_cycle_active,sm__cycles_active.avg -c 1 ./ch11_sfu_exp2 --only "$m"
done
for c in single_head_8k multi_head_8k; do
  ncu --profile-from-start off --clock-control none --cache-control none --metrics dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum,lts__t_sector_hit_rate.pct,sm__throughput.avg.pct_of_peak_sustained_elapsed python3 labs/ch11_fa4_fwd_bwd_b300.py --ncu-case "$c" --ncu-backend both
done
```

## B300 measured results

These are recorded results. A skipped GPU path on a CPU host does not reproduce a measurement. Archived logs may retain the filenames used when the experiment ran. Use the current paths above to repeat it.

Most runs used one idle B300. The distributed tests distinguish single-rank checks from four-device runs. Where a CUDA program printed one average per kernel per process, the tables report the median and range across process runs. Separate timing harnesses specify their own trial counts.

### Environment

| Item | Value |
|---|---|
| GPU | NVIDIA B300 SXM6 PC, 275040 MiB (268.6 GiB), compute capability 10.3 (sm_103), 148 SMs, max SM clock 2032 MHz, memory clock 3996 MHz, power limit 1100 W |
| driver | 580.178.04 (CUDA 13.0 in nvidia-smi) |
| nvcc | CUDA 13.4.92 (pip `nvidia/cu13` package), `-arch=sm_103a` |
| Python / torch / triton / numpy | 3.13.5 / 2.13.0+cu130 (cuDNN 9.20) / 3.7.1 / 2.4.6 |
| OS / CPU | Ubuntu 22.04.5, Linux 7.0.14 / 2 x Intel Xeon 6747P, 192 CPUs |
| ncu and nsys | Nsight Compute 2025.3.1.0 and Nsight Systems 2026.6.1 (both through the ch05 playbook with `--run`) |

Before the measurements, the GPU was idle (0 % utilization, 0 MiB memory, no processes).

### ch01 Roofline (`python labs/ch01_roofline_bench.py`, BF16, 5 runs)

| Value | median | minimum | maximum |
|---|---|---|---|
| Peak compute measured by the lab | 1770.6 TFLOP/s | 1713.9 TFLOP/s | 1776.6 TFLOP/s |
| Peak HBM bandwidth measured by the lab | 6728.7 GB/s | 6720.7 GB/s | 6735.1 GB/s |
| Vector Copy (2 x 256 MiB) bandwidth | 6221.7 GB/s | 6219.3 GB/s | 6225.4 GB/s |
| GEMV M=1, K=N=8192 bandwidth | 5487.1 GB/s | 5472.5 GB/s | 5497.6 GB/s |
| GEMM M=K=N=8192 compute | 1770.62 TFLOP/s | 1713.9 TFLOP/s | 1776.64 TFLOP/s |

The five-run medians reach 84% of the published 8 TB/s HBM bandwidth and 79% of the published 2,250 TFLOP/s dense BF16 throughput. The CPU model uses the first run’s 6,720.7 GB/s for its B300 bandwidth ceiling. Dividing 1,770.6 TFLOP/s by 6.7207 TB/s gives the model’s crossover at 263.5 FLOP per byte.

### ch02 CuTe layout algebra (`ch02_cute_layout_b300.cu`, real CuTe C++, CUTLASS v4.6.1)

**PASS**. The CPU oracle `ch02_cute_layout_cpu.py` also runs. The GPU kernels `eval_layout` (0 mismatches) and `tile_copy` (max|err| = 0, 64x96 fp32) match. The owner table of the thread-value layout matches the oracle, `cosize(logical_product(thr,val)) = 312`, and the output ends with `ALL CHECKS PASSED`.

### ch03 CUDA core patterns (`nvcc -O3 -arch=sm_103a`, fp32 N=67108864 = 256 MiB, all 5 runs `ALL CHECKS PASSED`)

| Pattern | median | minimum | maximum |
|---|---|---|---|
| copy scalar | 3854.3 GB/s | 3846.3 GB/s | 3854.7 GB/s |
| copy float4 | 5834.9 GB/s | 5812.1 GB/s | 5841.1 GB/s |
| read stride=1 | 1952.7 GB/s | 1938.2 GB/s | 1978.4 GB/s |
| read stride=32 | 196.0 GB/s | 194.5 GB/s | 197.4 GB/s |
| reduce SMEM tree | 1897.4 GB/s | 1896.2 GB/s | 1898.7 GB/s |
| reduce shuffle | 2521.2 GB/s | 2519.2 GB/s | 2521.9 GB/s |

The GB/s of the strided read is effective bandwidth based only on useful bytes. It is not HBM bandwidth. At stride=32 the value is about 90 % lower than at stride=1 (196.0 GB/s vs 1952.7 GB/s). The spread of the 5 runs ((maximum − minimum) ÷ median) was 1.2 % for stride 2, 4.0 % for stride 4, and 1.1 % for stride 8. One factor to check is the footprint at each stride. The lab (current source) uses 262144 threads, 8 loads per thread, and `footprint = threads x 8 x stride x 4 B`. That gives 8, 16, 32, and 64 MiB for strides 1, 2, 4, and 8, which fit in the 126 MiB L2. Stride 32 gives 256 MiB, which exceeds L2 capacity. The thread count changed after the logs above were recorded, so the footprint values come from the source formula, not from those logs.

### ch04 inline PTX and fence (2 runs, `ALL CHECKS PASSED`)

`[A] ld.global.nc`, `[B] cp.async 2-stage`, and `[C/D] bulk+mbarrier` all show `max|err|=0`. The PTX keeps `cp.async.bulk…mbarrier::complete_tx::bytes`, `mbarrier.try_wait.parity`, and `fence.proxy.async.shared::cta` as written. In the sm_103 SASS they appear as `UBLKCP.S.G`, `SYNCS.PHASECHK.TRANS64.TRYWAIT`, and `FENCE.VIEW.ASYNC.S`.

### ch05 profiling, sanitizer, and determinism

The B300 run exercised every analysis command in `ch05_ncu_profile_playbook.sh` with `--run`. The sanitizer lab covered six cases with four tools. All fixed versions reported zero errors. The Python checks in `ch05_python_blocks_b300.py` also passed.

In `ch05_determinism_b300.cu`, repeated atomic additions produced 20 distinct bit patterns for the same sum. The tree reduction produced one. In `ch05_aos_soa_b300.cu` the array of structures took 217.4 µs and the structure of arrays took 183.5 µs.

In this `ncu` run the SM clock was about 1.0 to 1.1 GHz against a maximum of 2,032 MHz. Clock control and replay can change the reported duration. For example, the ch07 `sgemm_2d_vec4<128,128,8,8,8>` kernel at N=2048 had Duration 837.50 µs, DRAM 0.52 %, 127 registers per thread, theoretical occupancy 25 %, and achieved occupancy 21.44 %.

### ch06 swizzle and bank conflicts (`ch06_swizzle_b300.cu`)

**PASS**, `ALL CHECKS PASSED`. The 32x32 fp32 transpose and the column-read test give the same output for every layout.

| Test | Layout | median time |
|---|---|---|
| ldmatrix 128x64 half tile, 65536 loads per warp | none | 8.2738 ms |
| ldmatrix 128x64 half tile, 65536 loads per warp | swz333 | 1.1244 ms |

The time ratio is 7.36. The fragment mismatches are 0 of 128 words for both layouts. The CuTe `Swizzle<3,4,3>` and `Swizzle<3,3,3>` checks match the chapter values (378, 756).

### ch07 GEMM ladder (FP32 SGEMM, M=N=K, `nvcc -O3 -arch=sm_103a`)

Every step shows `max|err|=0` and `ALL CHECKS PASSED`. Rates are in GFLOP/s, with the minimum and maximum in brackets after the median.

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

### ch08 TMA and mbarrier pipeline (`ch08_tma_mbarrier_b300.cu`, 8192 x 8192 bf16)

**PASS**. Every STAGES value is bit-exact (0 mismatching elements of 67108864).

| STAGES | smem per CTA | median | GB/s (read+write, median) |
|---|---|---|---|
| 1 | 9.0 KiB | 0.1348 ms | 1992.1 |
| 2 | 17.0 KiB | 0.0788 ms | 3404.5 |
| 4 | 33.1 KiB | 0.0562 ms | 4779.8 |
| 8 | 65.1 KiB | 0.0477 ms | 5626.2 |

The STAGES=4 run is 2.40 times faster than STAGES=1. A `cudaMemcpy` D2D copy of the same bytes gives 5737.8 GB/s.

The cluster barrier lab (`ch08_cluster_barrier_b300.cu`) prints `PASS` and exits 0.

### ch09 NVFP4, MXFP8, and tcgen05

The quantizers in `ch09_quant_gemm_b300.py` matched the NumPy reference to within 4.44e-16 for NVFP4. All 1,048,584 hardware FP8 E4M3 conversions matched. For M=N=2048 and K=4096, `scaled_mm` reached a median of 1,112.7 TFLOP/s for MXFP8 and 891.1 TFLOP/s for NVFP4 across the GPU. At the same shape the book’s `ch09_tcgen05_gemm_b300.cu` kernel reached 469.5 TFLOP/s with zero maximum absolute error.

- The official CUTLASS C++ Blackwell tutorials (01 to 05, tcgen05, TMEM, TMA, and 2-SM) print `Relative error: 0.000000e+00` and `Execution is successful.`
- The official CuTe DSL examples (tutorial GEMMs, NVFP4 and MXFP8 blockscaled GEMMs, and the SM103 blockscaled GEMM) exit 0 with `PASS`. These examples print no time in this run.
- The CPU oracle `ch09_blackwell_nvfp4_tcgen05.py` exits 0 with `ALL CHECKS PASSED`.

The original 30 example harnesses for layouts, swizzles, pipelines and Blackwell included compile-only checks. The TMA descriptor snippets in Chapter 8 had no executable test, and the Hopper `wgmma` example compiled only for `sm_90a`.

### ch10 fused add and RMSNorm Triton (`ch10_fused_rmsnorm_triton.py` and `ch10_chapter_blocks_b300.py`)

The lab passed with a BF16 forward error of 3.12e-02 (maximum absolute error, tolerance 5e-2). The finite-difference gradient error was at most 3.69e-09. The chapter blocks B0 to B13 print `ALL CHECKS PASSED` after the tolerance for bf16 outputs was set to 1.5e-1. The timings are medians in µs for BF16 with `eps=1e-6`.

| Shape | Lab fused | unfused eager | add + F.rms_norm | fused effective bandwidth |
|---|---|---|---|---|
| M=4096, D=4096 | 30.48 | 265.44 | 34.74 | 4403.8 GB/s |
| M=8192, D=8192 | 85.41 | 987.72 | 117.44 | 6286.2 GB/s |

The fused kernel is 8.71 to 11.56 times faster than eager, and 1.14 to 1.37 times faster than `F.rms_norm`. The effective bandwidth at M=D=8192 is 79 % of the 8 TB/s vendor value (6286.2 of 8000 GB/s). The "byte ratio 2.00" in the lab table is a model value, not a measurement.

### ch11 FlashAttention Triton (`ch11_flash_attention_triton.py` and `ch11_flash_fwd_chapter_b300.py`)

The Triton lab passed with maximum absolute errors against FP64 of 1.47e-04 for `causal=False` and 5.07e-04 for `causal=True`. These square-input timings come from a separate FP16 harness with one head, d=64 and 64×64 blocks. It used 10 warm-ups and 11 trials of 20 repeats with CUDA events. The table gives medians in µs. The rectangular extension needs a separate GPU check.

| N | causal | Lab Triton | torch SDPA | naive PyTorch |
|---|---|---|---|---|
| 1024 | no | 16.18 (16.59 TFLOP/s) | 16.34 | 39.75 |
| 4096 | no | 49.96 (85.98 TFLOP/s) | 40.55 | 128.48 |
| 8192 | no | 93.06 (184.61 TFLOP/s) | 75.11 | 564.27 |
| 8192 | yes | 103.67 (82.86 TFLOP/s) | 68.37 | 842.67 |

The lab kernel is 2.46 to 8.13 times faster than naive, but it runs at 0.66 to 1.01 times the speed of torch SDPA.

### ch12 CuTe DSL (Python, `ch12_cute_dsl_python.py` and the CuTe DSL kernels)

The B300 runs below include a compile-only Hopper example. Each row shows the median of the repeated runs where more than one run was made.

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

See the [kernel measurements](ch12_evidence/results.md) for the associated code and compiler output.

### ch13 Python native CUDA (`ch13_python_native_cuda.py`, GPU translations)

The table shows selected B300 runs. The current lab tries six backends and reports how many ran. Missing GPU libraries can leave the CPU checks as the only completed work.

| Kernel | Result |
|---|---|
| K1 cuda.core copy (coalesced) | 2734 GB/s |
| K2 fused RMSNorm, Triton | 23.749 µs |
| K2 fused RMSNorm, cuTile | 70.603 µs |
| K2 at D=4096, Triton vs cuTile | 24.016 µs vs 72.418 µs (cuTile 3.0 times slower) |

The chooser checks run on the CPU. For sm_103a with TMA, the chooser returns no Ampere path. The last line of the GPU run is `ALL CHECKS PASSED`.

The early copy and RMSNorm runs lack independent package logs. See the [run environments](ch13_evidence/results.md) before comparing them with the later paired D=4096 measurements. The [evidence directory](ch13_evidence/README.md) holds captured code, PTX, SASS, Nsight reports, source maps and logs. Use the lab script above to run the experiment.

### ch14 parallelism and distributed tests

Four ranks cannot share one GPU for the NCCL and NVSHMEM tests. The runtimes refuse it ("Duplicate GPU detected" for NCCL). The one-GPU NCCL and NVSHMEM checks used one rank or PE. The table separates them from Gloo tests.

| Test | Setup | Result |
|---|---|---|
| NCCL all-reduce C program | 1 rank | PASS |
| NCCL all-reduce C program | 4 ranks on 1 GPU | refused by NCCL |
| NVSHMEM ring | 1 PE | PASS |
| NVSHMEM ring | 4 PEs on 1 GPU | refused by NVSHMEM |
| DDP (`ch14_ddp_fsdp_b300.py ddp`) | 4 ranks on 1 GPU (gloo) | PASS, max error 2.445e-07 |
| DDP with NCCL | 1 rank | PASS, max error 0.000e+00 |
| FSDP | 1 rank NCCL | PASS (a trivial 1-way shard) |
| desync (`ch14_desync_b300.py fixed`) | 4 ranks gloo | PASS |

In the Gloo desynchronization test the intentionally broken version timed out. A separate [four-device run](ch14_evidence/raw/four_gpu_check.log) used NCCL 2.29.7 and NVSHMEM 3.4.5 on one node. DDP and FSDP2 differed from the single-GPU AdamW reference by at most 1.123e-06 and 2.445e-07 respectively after five steps on global batches of 64. NCCL sums, graph replay and the NVSHMEM ring all gave zero maximum error. The archived checks omit timings.

### ch15 Grouped NVFP4 GEMM

In [experiment 1](ch15/logs/exp1_sm103_grouped.log), the Zipf case with 64 groups, 24,576 rows and dimensions 4096×7168 took 363.1 µs for the SM100 two-CTA kernel and 498.2 µs for the padded SM103 two-CTA kernel. Both ran on the same B300. The 4096×6912 row changes the problem size as well as the padding.

### ch16 Register allocation

In [experiment 3](ch16/logs/exp3_register_cliff.log), 148 blocks of 640 threads ran 100 decode steps at batch one. The spilling variant took 3,273.98 µs and the `setmaxnreg` variant took 2,983.17 µs for the full 100 steps.

### ch17 Compiler pipeline

In [experiment 3](ch17/logs/exp3_cli_pipeline.log), the two compiled kernels each read 256 MiB and wrote 256 MiB. The O0 median was 114.50 µs and the O3 median was 91.07 µs. Both reported maximum absolute error 9.5e-07.

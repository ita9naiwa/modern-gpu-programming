# References & Reading Order {#app:references}

::: chapterlead
Change a 5 to −5 in the second token. The two outputs change from `[3.13049, 2.68328]` to `[3.13049, 0.44721]`. Why is the first number unchanged? [Follow the three kernels](#kernel-guide) inside the attention head. Use the [chapter list](#app:reading-order) to find a starting point for a topic. To look up an instruction, kernel or paper, search this appendix by name. Each [chapter lab](https://github.com/ita9naiwa/modern-gpu-programming/tree/main/labs) pairs a Python model with CuTe Python code for the GPU. The [exercises](#app:exercises) give you calculations to check against both.
:::

## Reading by kernel {#kernel-guide .unnumbered}

Two rows go into the [Chapter 1](#ch01) attention head and one number comes back for each row. Here is the whole call, using the small Python implementation from the book.

``` {.python}
from labs.ch01.one_head import one_head

x = [[3, 0, 0, 0, 4], [0, 0, 0, 0, 5]]
print([round(y, 5) for y in one_head(x)])
```

The first row becomes `[1.34164, 0, 0, 0, 1.78885]` to five places. The projection adds its first and last entries to make the first value, 3.13049. The first query can see only that value. Change `x[1][4]` to −5 and the first result must still be 3.13049. The last entry of the second row normalizes to −2.23607, which is also its new value after projection. The second query is zero, so it gives equal weight to both values. Its new result is about $(3.13049-2.23607)/2=0.44721$.

For a complete implementation, choose [RMSNorm](#kernel-rmsnorm), [Matmul](#kernel-matmul) or [FlashAttention-4](#kernel-fa4). The last one starts with a causal forward pass in a single CuTe file. The links below locate supporting material in the 17 reference chapters. Use the [lab guides](https://github.com/ita9naiwa/modern-gpu-programming/tree/main/labs) for the corresponding commands from the repository root.

**RMSNorm.** Start with one row in the CPU model. The fused calculation adds `x = [3,0,0,0,0]` and `r = [0,0,0,0,4]`, rounds the sum to BF16 and saves it for the next layer. With unit weights, the first normalized value before output rounding is $3/\sqrt{25/5+10^{-6}}$. Expect **1.34375** after rounding. On the GPU, the [one-pass kernel](https://github.com/ita9naiwa/modern-gpu-programming/blob/main/labs/ch10/cute.py) uses the same rule on wider rows. Each thread keeps its rounded sums in registers while eight warps combine their sums of squares.

Start with [five numbers in Chapter 1](#rmsnorm-start). Change the last input and predict the first output. Follow [one warp](#rmsnorm-layout), [eight warps](#rmsnorm-reduce) and [vector loads](#rmsnorm-vector). Check [SASS](#rmsnorm-sass) and [the timings](#rmsnorm-measure). Then [fuse residual addition](#rmsnorm-fused). The [RMSNorm lab](https://github.com/ita9naiwa/modern-gpu-programming/tree/main/labs/ch10) compares the six kernels. The [optional audit](#rmsnorm-audit) changes the columns to expose an error.

**GEMM.** For `C = A @ B`, take two $512\times512$ matrices. Zero all entries except for the pairs $(6,5)$ and $(2,7)$ in row 17 of A and column 2 of B at $k=3$ and 67. The final kernel has two blocks cooperate on an output tile. It keeps **30** in tensor memory, adds **14** and holds **44** through six more input tiles. Only `C[17,2]` should be nonzero.

In [the Chapter 7 lab](https://github.com/ita9naiwa/modern-gpu-programming/tree/main/labs/ch07) predict [one dot product](#gemm-start). Change [the thread assignment](#ch04:step1-2), reuse inputs in [shared memory](#ch04:step3) and [registers](#ch04:step4-5), then compare [vector loads](#ch04:step6), [warp tiling](#ch04:step7) and [double buffering](#ch04:step8). Follow the inputs through [the swizzle](#gemm-swizzle), [matrix loads](#gemm-mma) and [warp MMA](#gemm-tiled-mma). Check [buffer lifetimes](#gemm-pipeline), the [Blackwell epilogue](#gemm-blackwell) and [B300 medians](#gemm-results).

**FlashAttention-4.** Query 129 sees keys 0 through 129. Give keys 0, 1, 128 and 129 scores `[2,5,1,3]` and values `[4,0.5,2,-1]`. Give the other visible keys score −64 and value zero. Mask key 130 even though it scores 32. The softmax-weighted average is about **0.498941** in the CPU trace. The optimized forward pass keeps two sums on chip, then divides and saves a logsumexp. Backward uses it to recover probabilities a tile at a time.

In [the Chapter 11 lab](https://github.com/ita9naiwa/modern-gpu-programming/tree/main/labs/ch11) trace [the causal mask](#fa4-start), [two running sums](#fa4-forward) and [three gradients](#fa4-backward). The [single-stage Blackwell forward pass](#kf-simple) in `fa4_simple.py` uses Tensor Cores for both products. The FP16 weights in TMEM give 0.499056 on B300. The earlier `cute.py` example is noncausal. For the full forward and backward passes, [run the upstream CuTe kernel](#fa4-run) through `fa4.py` and compare with the explicit reference. With a unit gradient on this one output, key 130 must have zero key and value gradients.

The [CPU checks](#kernel-exercises) give you a short experiment for each kernel. For the rest of the book, continue by [chapter](#app:reading-order).

::: callout
Matching a source to the code you ran

A URL containing `/latest/`, `/main/` or `/stable/` can change. For questions about a particular compiler or GPU, use the dated specification or the commit that matches the run.

Several CUTLASS examples below link to specific commits. Use the source at the linked commit when checking a line number.
:::

**Which source answers which question?** Suppose the 6 in the [first GEMM tile](#gemm-start) reaches an unexpected register. Check the [shared address](#gemm-swizzle) in the copy code, then the [matrix load](#ch06:ldmatrix) in the PTX instruction specification. The lanes supplying row addresses and the lanes receiving pairs have different jobs. To decide whether the compiler emitted that instruction sequence for your build, [inspect the generated code](#ch17:ptxas-sass). To find out how many extra passes it cost, use the [wavefront count](#ch06:vector-phases) for that instruction and input.

## Sources by topic {#app:ref-library}

### GPU Architecture, Hardware Specifications & Roofline {#gpu-architecture-hardware-specifications-roofline}

::::: refcards
::: refentry
[**Aleksa Gordić’s blog (index)**](https://www.aleksagordic.com/blog) (Aleksa Gordić)

Index of Gordić’s posts on GPU kernels and related systems work.
:::

::: refentry
[**GPU Glossary**](https://modal.com/gpu-glossary) (Modal)

Definitions of SM, warp and the levels of the memory hierarchy.
:::

::: refentry
[**GPU Glossary: Bank Conflict**](https://modal.com/gpu-glossary/perf/bank-conflict) (Modal)

Traces the 32-way conflict when a warp reads 32-bit words at `data[tid * 32]`. The first two lanes request different words at bytes 0 and 128, both in bank 0.
:::

::: refentry
[**GPU Glossary: Issue Efficiency**](https://modal.com/gpu-glossary/perf/issue-efficiency) (Modal)

Shows what happens to the instruction issue rate when a scheduler has resident warps but none is ready to issue.
:::

::: refentry
[**GPU Glossary: Latency Hiding**](https://modal.com/gpu-glossary/perf/latency-hiding) (Modal)

Works out why the example needs 13 active warps per subpartition to cover a 416-cycle wait (208 ns at 2 GHz).
:::

::: refentry
[**GPU Glossary: Little’s Law**](https://modal.com/gpu-glossary/perf/littles-law) (Modal)

Relates the number of requests in flight to latency and throughput.
:::

::: refentry
[**GPU Glossary: Memory Coalescing**](https://modal.com/gpu-glossary/perf/memory-coalescing) (Modal)

Compares T4 bandwidth across memory strides.
:::

::: refentry
[**GPU Glossary: Occupancy**](https://modal.com/gpu-glossary/perf/occupancy) (Modal)

Calculates H100 occupancy by hand.
:::

::: refentry
[**GPU Glossary: Roofline Model**](https://modal.com/gpu-glossary/perf/roofline-model) (Modal)

Locates the ridge point where the bandwidth and compute limits meet.
:::

::: refentry
[**GPU Glossary: Scoreboard Stall**](https://modal.com/gpu-glossary/perf/scoreboard-stall) (Modal)

Uses SASS examples to distinguish short and long scoreboard stalls.
:::

::: refentry
[**GPU Glossary: Streaming ASSembler**](https://modal.com/gpu-glossary/device-software/streaming-assembler) (Modal)

Explains why SASS is specific to a GPU architecture.
:::

::: refentry
[**GPU Glossary: Streaming Multiprocessor**](https://modal.com/gpu-glossary/device-hardware/streaming-multiprocessor) (Modal)

Lists H100 resources per SM and compares an SM with a CPU core.
:::

::: refentry
[**GPU Glossary: Warp**](https://modal.com/gpu-glossary/device-software/warp) (Modal)

Defines warp, SIMT execution and divergence.
:::

::: refentry
[**GPU Glossary: Warp Execution State**](https://modal.com/gpu-glossary/perf/warp-execution-state) (Modal)

Distinguishes a resident warp from one ready to issue and one selected by the scheduler.
:::

::: refentry
[**GPU Glossary: Warp Scheduler**](https://modal.com/gpu-glossary/device-hardware/warp-scheduler) (Modal)

Explains how a scheduler can select a different resident warp without saving and restoring registers.
:::

::: refentry
[**Making Deep Learning Go Brrrr From First Principles**](https://horace.io/brrr_intro.html) (Horace He)

Estimates compute time and memory time for common deep learning operations.
:::

::: refentry
[**NVIDIA A100 Tensor Core GPU**](https://www.nvidia.com/en-us/data-center/a100/) (NVIDIA)

For the 80 GB model, check the form factor before using the HBM bandwidth in [Chapter 1](#ch01).
:::

::: refentry
[**NVIDIA Blackwell Architecture**](https://www.nvidia.com/en-us/data-center/technologies/blackwell-architecture/) (NVIDIA)

Covers Blackwell's two-die design and FP4 support.
:::

::: refentry
[**NVIDIA ConnectX InfiniBand adapters**](https://www.nvidia.com/en-us/networking/infiniband-adapters/) (NVIDIA)

A 400 Gb/s adapter can carry up to 50 GB/s before protocol overhead. Divide the listed bit rate by eight when comparing it with memory bandwidth.
:::

::: refentry
[**NVIDIA GB300 NVL72**](https://www.nvidia.com/en-us/data-center/gb300-nvl72/) (NVIDIA)

Gives rack totals for a GB300 NVL72.
:::

::: refentry
[**NVIDIA H100 Tensor Core GPU**](https://www.nvidia.com/en-us/data-center/h100/) (NVIDIA)

Compare the SXM and NVL rows before using the 3.35 TB/s SXM bandwidth.
:::

::: refentry
[**NVIDIA HGX Platform**](https://www.nvidia.com/en-us/data-center/hgx/) (NVIDIA)

The HGX B300 table lists sparse BF16 throughput for eight GPUs. Divide 36 PFLOP/s by eight for one GPU and by two for dense operations. That gives 2,250 TFLOP/s per GPU.
:::

::: refentry
[**NVIDIA NVLink and NVLink Switch**](https://www.nvidia.com/en-us/data-center/nvlink/) (NVIDIA)

Distinguishes per-GPU NVLink bandwidth from rack totals.
:::

::: refentry
[**NVIDIA cuda-samples**](https://github.com/NVIDIA/cuda-samples) (NVIDIA)

The shuffle and reduction samples give runnable counterparts to the Chapter 3 exercises.
:::

::: refentry
[**Programming Massively Parallel Processors, 4th ed. (Elsevier)**](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0) (Hwu, Kirk, El Hajj (Morgan Kaufmann))

Covers the memory hierarchy and arithmetic intensity in the context of complete parallel algorithms.
:::

::: refentry
[**Tri Dao — blog index**](https://tridao.me/blog/) (Tri Dao)

Collects the author's FlashAttention articles by release.
:::

::: refentry
[**cuDNN documentation**](https://docs.nvidia.com/cudnn/overview) (NVIDIA)

Links to the API reference, backend guides and release notes.
:::

::: refentry
[**torch.testing (2.15)**](https://docs.pytorch.org/docs/2.15/testing.html) (PyTorch)

Lists the default `rtol` and `atol` for each dtype in `torch.testing.assert_close`.
:::

::: refentry
[**Ampere GPU Tuning Guide**](https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html) (NVIDIA)

Gives A100 resource limits for the comparison with Hopper and Blackwell.
:::

::: refentry
[**Blackwell Tuning Guide**](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html) (NVIDIA)

Check the per-SM limits here when working through the [occupancy calculation](#ch01:occupancy).
:::

::: refentry
[**Boost GPU Memory Performance with No Code Changes Using NVIDIA CUDA MPS**](https://developer.nvidia.com/blog/boost-gpu-memory-performance-with-no-code-changes-using-nvidia-cuda-mps/) (NVIDIA)

The partitioning example distinguishes a full GPU with 148 active SMs from a configuration exposing two devices with 70 SMs each.
:::

::: refentry
[**CUDA Memory Fence**](https://leimao.github.io/blog/CUDA-Memory-Fence/) (Lei Mao)

Compares the scopes of `__threadfence_block`, `__threadfence` and `__threadfence_system`.
:::

::: refentry
[**CUDA Pro Tip: Increase Performance with Vectorized Memory Access**](https://developer.nvidia.com/blog/cuda-pro-tip-increase-performance-with-vectorized-memory-access/) (NVIDIA)

Connects the alignment of `int2` and `int4` to the load width in SASS.
:::

::: refentry
[**CUDA Pro Tip: Optimized Filtering with Warp-Aggregated Atomics**](https://developer.nvidia.com/blog/cuda-pro-tip-optimized-filtering-warp-aggregated-atomics/) (NVIDIA (Andy Adinets))

Shows how a warp can combine updates before its leader issues one atomic operation. Also discusses when the compiler does this automatically.
:::

::: refentry
[**CUDA Programming Guide**](https://docs.nvidia.com/cuda/cuda-programming-guide/index.html) (NVIDIA)

Defines SIMT execution, the memory hierarchy and synchronization.
:::

::: refentry
[**CUDA Programming Guide: Pipelines**](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/pipelines.html) (NVIDIA)

Follow a stage as the producer acquires and commits it, then watch the consumer wait for the data and release the stage.
:::

::: refentry
[**CUDA Programming Guide: Programming Model**](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html) (NVIDIA)

Defines threads, warps, blocks and clusters.
:::

::: refentry
[**CUDA Programming Guide: Writing CUDA Kernels**](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html) (NVIDIA)

Includes a worked occupancy calculation and examples of sector coalescing, bank conflicts and atomics.
:::

::: refentry
[**CUDA-GDB**](https://docs.nvidia.com/cuda/cuda-gdb/index.html) (NVIDIA)

Explains how to select the kernel, block and thread to inspect in the debugger.
:::

::: refentry
[**Faster Parallel Reductions on Kepler**](https://developer.nvidia.com/blog/faster-parallel-reductions-kepler/) (NVIDIA (Justin Luitjens))

Compares shuffle reductions within a warp and a block with a version that uses atomics.
:::

::: refentry
[**GPU Gems 3 Ch.39: Parallel Prefix Sum (Scan) with CUDA**](https://developer.nvidia.com/gpugems/gpugems3/part-vi-gpu-computing/chapter-39-parallel-prefix-sum-scan-cuda) (Harris, Sengupta, Owens (NVIDIA))

Compares the work in Hillis–Steele and Blelloch scans. The padding examples assume G80 hardware.
:::

::: refentry
[**GPU MODE (YouTube channel)**](https://www.youtube.com/@GPUMODE) (GPU MODE)

Recorded lectures on GPU programming. The next entry links to the accompanying code.
:::

::: refentry
[**GPU MODE lectures (repository)**](https://github.com/gpu-mode/lectures) (GPU MODE)

Slides and programs from the lecture series.
:::

::: refentry
[**How to Scale Your Model**](https://jax-ml.github.io/scaling-book/) (JAX team (Google DeepMind))

Develops the arithmetic intensity and bandwidth estimates used throughout the series.
:::

::: refentry
[**How to Scale Your Model: Applied Training**](https://jax-ml.github.io/scaling-book/applied-training/) (Google DeepMind (Austin et al.))

Works through compute, memory and sharding for Llama 3 70B training.
:::

::: refentry
[**How to Scale Your Model: Inference**](https://jax-ml.github.io/scaling-book/inference/) (Google DeepMind (Austin et al.))

Derives KV cache size and a lower bound on decode latency.
:::

::: refentry
[**How to Scale Your Model: Roofline**](https://jax-ml.github.io/scaling-book/roofline/) (Google DeepMind (Austin et al.))

Compares computation and communication time for a matrix product.
:::

::: refentry
[**How to Scale Your Model: Sharding**](https://jax-ml.github.io/scaling-book/sharding/) (Google DeepMind (Austin et al.))

Models the traffic in all-gather, reduce-scatter, all-reduce and all-to-all.
:::

::: refentry
[**How to Scale Your Model: Transformers**](https://jax-ml.github.io/scaling-book/transformers/) (Google DeepMind (Austin et al.))

Derives transformer FLOP per parameter and bytes per KV cache entry.
:::

::: refentry
[**Inside NVIDIA Blackwell Ultra**](https://developer.nvidia.com/blog/inside-nvidia-blackwell-ultra-the-chip-powering-the-ai-factory-era/) (NVIDIA (Kyle Aubrey, Nick Stam))

The full design has up to 160 SMs. The [Chapter 1 model](#ch01:device-limits) assumes 148 on B300. Use the SM count reported by your GPU when sizing a persistent grid.
:::

::: refentry
[**Inside NVIDIA GPUs: Anatomy of High Performance Matmul Kernels (Chinese translation)**](https://yuanlehome.github.io/blog/inside-nvidia-gpus-anatomy-of-high-performance-matmul-kernels/) (Yuanle Liu (translator))

Chinese translation of Gordić's article. Check the benchmark shapes and precisions in the original when comparing rates.
:::

::: refentry
[**NERSC Roofline Performance Model documentation**](https://docs.nersc.gov/tools/performance/roofline/) (NERSC)

Shows how to plot a kernel using measured bandwidth and compute ceilings.
:::

::: refentry
[**Optimizing Parallel Reduction in CUDA (Mark Harris)**](https://developer.download.nvidia.com/assets/cuda/files/reduction.pdf) (NVIDIA)

Changes the reduction tree one step at a time and measures how each change affects bandwidth.
:::

::: refentry
[**Using CUDA Warp-Level Primitives**](https://developer.nvidia.com/blog/using-cuda-warp-level-primitives/) (NVIDIA (Yuan Lin, Vinod Grover))

Explains which lanes a mask names and when to use `__activemask` and `__syncwarp`.
:::

::: refentry
[**cuBLAS documentation**](https://docs.nvidia.com/cuda/cublas/index.html) (NVIDIA)

Describes cuBLASLt GEMM and the available compute types, including fast and pedantic modes.
:::

::: refentry
[**cuDNN 9.14.0 release notes**](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.14.0/release-notes.html) (NVIDIA)

Lists SDPA features and limitations for cuDNN 9.14.0. Check the release before comparing with [Chapter 11](#ch09).
:::

::: refentry
[**Benchmarking and Dissecting the Nvidia Hopper GPU Architecture**](https://arxiv.org/abs/2402.13499) (Weile Luo, Ruibo Fan, Zeyu Li, Dayou Du, Qiang Wang, Xiaowen Chu)

Reports Hopper microbenchmarks for comparison with the Volta study below.
:::

::: refentry
[**CUDA Programming Guide 4.11 Asynchronous Barriers**](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-barriers.html) (NVIDIA)

Traces barrier phases, arrival tokens and parity-based waits.
:::

::: refentry
[**CUDA Programming Guide: Advanced Kernel Programming**](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/advanced-kernel-programming.html) (NVIDIA)

Explains independent thread scheduling, warp splitting, and the scope of atomic operations.
:::

::: refentry
[**CUDA Programming Guide: C++ Language Extensions**](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html) (NVIDIA)

Check the signatures and constraints of shuffle intrinsics, `__launch_bounds__` and atomic operations.
:::

::: refentry
[**Dissecting the NVIDIA Volta GPU Architecture via Microbenchmarking**](https://arxiv.org/abs/1804.06826) (Jia, Maggioni, Staiger, Scarpazza)

Measures latency, cache behavior and instruction throughput on Volta.
:::
:::::

### PTX, SASS, Memory Model, Profilers & Sanitizer {#ptx-sass-memory-model-profilers-sanitizer}

::::: refcards
::: refentry
[**Compiler Explorer (Godbolt)**](https://godbolt.org/) (Matt Godbolt)

Displays a CUDA function alongside its PTX. Use public examples on the hosted service.
:::

::: refentry
[**Compute Sanitizer documentation**](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html) (NVIDIA)

Describes the errors each sanitizer can detect and the information in its reports.
:::

::: refentry
[**GPU Glossary: Parallel Thread eXecution**](https://modal.com/gpu-glossary/device-software/parallel-thread-execution) (Modal)

Explains how a driver can compile PTX for the installed GPU at load time.
:::

::: refentry
[**NVIDIA Tensor Cores**](https://www.nvidia.com/en-us/data-center/tensor-cores/) (NVIDIA)

Compares supported precisions by generation. The PTX entry for each instruction gives the permitted operand combinations.
:::

::: refentry
[**Nsight Compute CLI**](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html) (NVIDIA)

Describes kernel selection and the sections available in a kernel report.
:::

::: refentry
[**Nsight Systems User Guide**](https://docs.nvidia.com/nsight-systems/UserGuide/index.html) (NVIDIA)

Use the timeline to separate kernel execution, transfers and gaps between launches.
:::

::: refentry
[**Nsight Systems documentation index**](https://docs.nvidia.com/nsight-systems/index.html) (NVIDIA)

Links to the user guide and release notes by version.
:::

::: refentry
[**CUDA Binary Utilities (cuobjdump, nvdisasm)**](https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html) (NVIDIA)

Shows how to extract a cubin and inspect the machine instructions in it.
:::

::: refentry
[**CUDA Compiler Driver NVCC**](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html) (NVIDIA)

Traces PTX, cubin and fatbin generation and explains how the compiler selects targets.
:::

::: refentry
[**CUDA Programming Guide 2.7 NVCC**](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/nvcc.html) (NVIDIA)

Distinguishes virtual targets (`compute_XY`) from real ones (`sm_XY`).
:::

::: refentry
[**CuTe DSL Debugging**](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/guides/debugging.html) (NVIDIA)

Explains how to retain the IR, PTX and SASS generated by CuTe. Debug settings can change the generated code.
:::

::: refentry
[**Inline PTX Assembly in CUDA (CUDA 13.4)**](https://docs.nvidia.com/cuda/archive/13.4.2/inline-ptx-assembly/index.html) (NVIDIA)

Lists operand numbering and register constraints for inline PTX in CUDA 13.4.
:::

::: refentry
[**Nsight Compute Documentation**](https://docs.nvidia.com/nsight-compute/NsightCompute/index.html) (NVIDIA)

Relates occupancy, throughput and warp stalls to the profiler's kernel reports.
:::

::: refentry
[**Nsight Compute Profiling Guide**](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) (NVIDIA)

Defines stall reasons and the counters used in [Chapter 5](#ch11).
:::

::: refentry
[**Nsight Compute Profiling Guide: Clock Control**](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#clock-control) (NVIDIA)

Check the clock policy before comparing a profiled duration with CUDA event timings.
:::

::: refentry
[**Nsight Compute Release Notes**](https://docs.nvidia.com/nsight-compute/ReleaseNotes/index.html) (NVIDIA)

Tracks changes to metric names and availability across releases.
:::

::: refentry
[**Nsight Systems Analysis Guide**](https://docs.nvidia.com/nsight-systems/AnalysisGuide/index.html) (NVIDIA)

Describes how the kernel summary groups GPU execution time by kernel name.
:::

::: refentry
[**Nsight Systems Release Notes**](https://docs.nvidia.com/nsight-systems/ReleaseNotes/index.html) (NVIDIA)

Tracks additions and removals in the command-line interface.
:::

::: refentry
[**PyTorch CUDA semantics notes**](https://docs.pytorch.org/docs/stable/notes/cuda.html) (PyTorch)

Covers stream dependencies and the synchronization needed when a tensor crosses streams.
:::

::: refentry
[**PyTorch Reproducibility notes**](https://docs.pytorch.org/docs/stable/notes/randomness.html) (PyTorch)

Lists sources of nondeterminism and the limits of repeatability across devices and releases.
:::

::: refentry
[**Roofline: An Insightful Visual Performance Model for Floating-Point Programs and Multicore Architectures**](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.html) (Samuel Williams, Andrew Waterman, David Patterson (UC Berkeley))

Introduces the bandwidth and compute ceilings used in [Chapter 1](#ch01:roofline).
:::

::: refentry
[**Shared memory bank conflicts and nsight metric**](https://forums.developer.nvidia.com/t/shared-memory-bank-conflicts-and-nsight-metric/115731) (NVIDIA Developer Forums)

Discusses why a raw conflict counter can be ambiguous and when to inspect excess shared-memory wavefronts.
:::

::: refentry
[**CUDA Programming Guide 4.13 Asynchronous Data Copies**](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html) (NVIDIA)

Covers asynchronous copies, TMA and a worked `cuda::ptx::fence_proxy_async` example.
:::

::: refentry
[**CUDA Programming Guide 5.8 CUDA C++ Memory Model**](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cuda-cpp-memory-model.html) (NVIDIA)

Defines the scope and ordering terms of the CUDA C++ memory model.
:::

::: refentry
[**CUDA Shared Memory Bank Conflict-Free Vectorized Access**](https://leimao.github.io/blog/CUDA-Shared-Memory-Bank-Conflict-Free-Vectorized-Access/) (Lei Mao)

Uses an RTX 5080 to show how a warp's `LDS.128` request splits into wavefronts.
:::

::: refentry
[**CUDA Tile IR specification (latest)**](https://docs.nvidia.com/cuda/tile-ir/latest/index.html) (NVIDIA)

Defines the operations and types in Tile IR.
:::

::: refentry
[**CUTLASS arch/barrier.h**](https://raw.githubusercontent.com/NVIDIA/cutlass/main/include/cutlass/arch/barrier.h) (NVIDIA CUTLASS)

Compare the PTX for barrier initialization, parity waits and expected transaction bytes. This link follows the main branch.
:::

::: refentry
[**CUTLASS cluster_sm90.hpp (barrier.cluster, elect.sync, mapa)**](https://raw.githubusercontent.com/NVIDIA/cutlass/main/include/cute/arch/cluster_sm90.hpp) (NVIDIA CUTLASS)

Inline PTX for cluster barriers, thread election, shared-address mapping and asynchronous stores.
:::

::: refentry
[**CUTLASS copy_sm80.hpp (cp.async inline PTX)**](https://raw.githubusercontent.com/NVIDIA/cutlass/main/include/cute/arch/copy_sm80.hpp) (NVIDIA CUTLASS)

Inspect the input constraints and memory clobbers in the `cp.async` wrappers.
:::

::: refentry
[**CUTLASS include/cute/arch/copy_sm90_tma.hpp at commit fec108a**](https://github.com/NVIDIA/cutlass/blob/fec108a57c92430cf2802ca970302ba12fe01e5d/include/cute/arch/copy_sm90_tma.hpp) (NVIDIA)

The `SM90_TMA_LOAD` structures show how the operands of `cp.async.bulk.tensor` fit together.
:::

::: refentry
[**CUTLASS mma_sm80.hpp (mma.sync inline PTX)**](https://raw.githubusercontent.com/NVIDIA/cutlass/main/include/cute/arch/mma_sm80.hpp) (NVIDIA CUTLASS)

Shows the register constraints on the fragments passed to `mma.sync.aligned.m16n8k16`.
:::

::: refentry
[**CuAssembler**](https://github.com/cloudcores/CuAssembler) (cloudcores)

An unofficial SASS assembler for experimenting with control fields. Check target support before using it.
:::

::: refentry
[**GPU Memory Consistency Model**](https://yang-yifan.github.io/blogs/memory_model/memory_model.html) (Yifan Yang)

Summarizes fence ordering between generic and async proxies. Use the PTX specification for the precise scope.
:::

::: refentry
[**Inside NVIDIA GPUs: Anatomy of high performance matmul kernels**](https://www.aleksagordic.com/blog/matmul) (Aleksa Gordić)

Follows a matrix product from the source through PTX and SASS. Connects [Chapter 4](#ch03) with the [GEMM ladder](#ch04).
:::

::: refentry
[**PTX ISA: matrix multiply-accumulate instructions (mma)**](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma) (NVIDIA)

Lists the fragment layouts and type combinations supported by `mma.sync`.
:::

::: refentry
[**PTX ISA: membar / fence (fence.proxy.async)**](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-membar) (NVIDIA)

Defines which accesses a proxy fence orders.
:::

::: refentry
[**PTX ISA: warp-level matrix load instruction ldmatrix**](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-ldmatrix) (NVIDIA)

For each `ldmatrix` shape, check which lanes supply row addresses and which registers receive the values. In the [GEMM example](#gemm-mma), find the 6 and the 5 separately before looking for the lane that receives 30.
:::

::: refentry
[**Parallel Thread Execution (PTX) ISA reference**](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html) (NVIDIA)

Defines state spaces, instruction syntax and the PTX memory consistency model.
:::

::: refentry
[**Race conditions in persistent kernels**](https://dev-discuss.pytorch.org/t/race-conditions-in-persistent-kernels/3355) (lcw (PyTorch dev-discuss))

Reconstructs a persistent-kernel race in which each writer needed a proxy fence before the CTA barrier.
:::

::: refentry
[**cuDNN Determinism support**](https://docs.nvidia.com/cudnn/latest/operations/determinism.md) (NVIDIA)

Lists bitwise determinism and batch invariance by API, dtype and GPU. Record the library version when applying the table.
:::

::: refentry
[**include/cute/arch/copy_sm75.hpp (raw)**](https://raw.githubusercontent.com/NVIDIA/cutlass/main/include/cute/arch/copy_sm75.hpp) (NVIDIA CUTLASS)

Contains the `ldmatrix` wrappers for one, two or four matrices, including the transposed forms.
:::

::: refentry
[**maxas (Maxwell assembler)**](https://github.com/NervanaSystems/maxas) (NervanaSystems / Intel)

Scott Gray's archived Maxwell assembler shows how scheduling fields were tuned by hand.
:::
:::::

### CuTe Python DSL, Layout Algebra & CUTLASS {#cute-python-dsl-layout-algebra-cutlass}

::::: refcards
::: refentry
[**A Primer to Understanding Layouts in NVIDIA CuTe**](https://jino-rohit.github.io/blogs/02_layout_primer.html) (Jino-Rohit (blog author))

Worked examples of how shape and stride determine an offset.
:::

::: refentry
[**CUTLASS releases**](https://github.com/NVIDIA/cutlass/releases) (NVIDIA)

Release tags and changes by version. Match the tag to the headers used in your build.
:::

::: refentry
[**CuTe docs: 00_quickstart**](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/cute/00_quickstart.md) (NVIDIA)

Introduces the objects used in [Chapter 2](#ch05) through a first CuTe program.
:::

::: refentry
[**CuTe docs: 01_layout**](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/cute/01_layout.md) (NVIDIA)

Shows how CuTe maps coordinates to offsets. When you pass a scalar index, CuTe decodes the first mode first (colexicographic order).
:::

::: refentry
[**CuTe DSL Introduction**](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/cute_dsl_general/dsl_introduction.html) (NVIDIA)

Distinguishes `@cute.jit` and `@cute.kernel` and describes the cluster launch arguments.
:::

::: refentry
[**CuTe DSL Quick Start**](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/quick_start.html) (NVIDIA)

Installation instructions and the Python, CUDA and platform compatibility table.
:::

::: refentry
[**CUTLASS CHANGELOG**](https://github.com/NVIDIA/cutlass/blob/main/CHANGELOG.md) (NVIDIA (GitHub))

Tracks architecture support and CuTe DSL changes by release.
:::

::: refentry
[**CUTLASS CUTE 1 Layout Algebra**](https://declk.github.io/blog/CUDA/CUTLASS%20CUTE%201%20Layout%20Algebra.html) (DeclK)

A Chinese explanation of complement in terms of repeated modes. Some printed results differ from CuTe's. Check them with the Chapter 2 practice code.
:::

::: refentry
[**CUTLASS examples — CuTe tutorial**](https://github.com/NVIDIA/cutlass/tree/main/examples/cute/tutorial) (NVIDIA)

Shows how threads partition an SGEMM tile. Compare their tile coordinates with the [pipeline](#ch07) in Chapter 8.
:::

::: refentry
[**CUTLASS: Fast Linear Algebra in CUDA C++**](https://developer.nvidia.com/blog/cutlass-linear-algebra-cuda/) (NVIDIA)

Breaks a GEMM down into CTA, warp and instruction tiles.
:::

::: refentry
[**CuTe docs: 02_layout_algebra**](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/cute/02_layout_algebra.md) (NVIDIA)

Defines composition, complement, logical division and logical product. Try [six threads copying 24 floats](#how-to-work-through-a-set). If the first thread takes offsets 0, 2, 4 and 6, which copies fill the gaps?
:::

::: refentry
[**CuTe docs: 03_tensor**](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/cute/03_tensor.md) (NVIDIA)

Shows how a tensor pairs a layout with a storage engine and how partitioning changes the view.
:::

::: refentry
[**CuTe 0t_mma_atom (raw)**](https://raw.githubusercontent.com/NVIDIA/cutlass/main/media/docs/cpp/cute/0t_mma_atom.md) (NVIDIA CUTLASS)

Traces an MMA operation through its traits, atom and tiled form to the thread and value layouts.
:::

::: refentry
[**CuTe docs: 0x_gemm_tutorial**](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/cute/0x_gemm_tutorial.md) (NVIDIA)

Builds the tiled matrix product in [Chapter 7](#ch04) using CuTe notation.
:::

::: refentry
[**CuTe DSL End-to-End Code Generation**](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/cute_dsl_general/dsl_code_generation.html) (NVIDIA)

Follow the AST rewrite and tracing steps to see why `print` and `cute.printf` run at different times.
:::

::: refentry
[**CuTe DSL Framework Integration (DLPack, PyTorch)**](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/guides/framework_integration.html) (NVIDIA)

Explains how to reuse DLPack conversions when repeatedly calling the same kernel.
:::

::: refentry
[**CuTe DSL Limitations**](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/limitations.html) (NVIDIA)

Lists restrictions on copies and other DSL operations. Cross-check platform and preferred-cluster support against the changelog for your release.
:::

::: refentry
[**CuTe DSL Static vs Dynamic Layouts**](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/cute_dsl_general/dsl_dynamic_layout.html) (NVIDIA)

Shows when a new shape needs another specialization and how `(?,?):(?,1)` keeps the unit stride static.
:::

::: refentry
[**CuTe Layout Algebra**](https://leimao.github.io/article/CuTe-Layout-Algebra/) (Lei Mao)

Derives composition and complement and works through the offsets by hand.
:::

::: refentry
[**CuTe Layout Algebra (CUTLASS 4.5.2 docs)**](https://docs.nvidia.com/cutlass/4.5.2/media/docs/cpp/cute/02_layout_algebra.html) (NVIDIA CUTLASS)

Versioned HTML examples of composition and complement.
:::

::: refentry
[**CuTe Tilers**](https://leimao.github.io/blog/CuTe-Tilers/) (Lei Mao)

Builds a tiler using the logical product.
:::

::: refentry
[**CuTe layout and tensor notes (Yifan Yang)**](https://yang-yifan.github.io/blogs/cute_layout/cute_layout.html) (Yifan Yang)

Diagrams the steps from a tensor coordinate to a storage offset.
:::

::: refentry
[**NVIDIA/cutlass**](https://github.com/NVIDIA/cutlass) (NVIDIA)

The `include/cute` directory contains the underlying definitions of layout operations and swizzles.
:::

::: refentry
[**A note on the algebra of CuTe Layouts**](https://research.colfax-intl.com/a-note-on-the-algebra-of-cute-layouts/) (Colfax Research)

A short math note on composition, complement, and logical division.
:::

::: refentry
[**CUTLASS C++: Blackwell SM100 GEMMs**](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/blackwell_functionality.html) (NVIDIA)

Describes SM100 block scaling and the 1-SM and 2-SM MMA policies. For SM103, see the separate block-scaled example below.
:::

::: refentry
[**CUTLASS CuTe DSL fmha.py (Blackwell) at commit fec108a**](https://github.com/NVIDIA/cutlass/blob/fec108a57c92430cf2802ca970302ba12fe01e5d/examples/python/CuTeDSL/cute/blackwell/kernel/attention/fmha/fmha.py) (NVIDIA)

A Blackwell implementation of fused multi-head attention. Trace the path from a query tile to its output.
:::

::: refentry
[**CUTLASS CuTe DSL sm103 block-scaled GEMM at commit fec108a**](https://github.com/NVIDIA/cutlass/blob/fec108a57c92430cf2802ca970302ba12fe01e5d/examples/python/CuTeDSL/cute/blackwell/kernel/blockscaled_gemm/sm103_dense_blockscaled_gemm_persistent.py) (NVIDIA)

Shows how an SM103 persistent kernel supplies block scales to the matrix product.
:::

::: refentry
[**CUTLASS Tutorial: GEMM with Thread Block Clusters on Blackwell (Part 2)**](https://research.colfax-intl.com/cutlass-tutorial-gemm-with-thread-block-clusters-on-nvidia-blackwell-gpus/) (Colfax Research)

Traces a CTA-pair MMA and constructs multicast masks such as `0x1111`.
:::

::: refentry
[**CUTLASS Tutorial: Hardware-supported Block-scaling on Blackwell (Part 4)**](https://research.colfax-intl.com/cutlass-tutorial-hardware-supported-block-scaling-with-nvidia-blackwell-gpus/) (Colfax Research)

Describes the `block_scale` syntax and the UE8M0 and UE4M3 scale formats.
:::

::: refentry
[**CUTLASS blackwell_functionality.md (raw)**](https://raw.githubusercontent.com/NVIDIA/cutlass/main/media/docs/cpp/blackwell_functionality.md) (NVIDIA CUTLASS)

Lists the scale formats and number of values per scale for MX and NVFP4.
:::

::: refentry
[**CUTLASS include/cute/int_tuple.hpp at commit fec108a**](https://github.com/NVIDIA/cutlass/blob/fec108a57c92430cf2802ca970302ba12fe01e5d/include/cute/int_tuple.hpp) (NVIDIA)

Follow `idx2crd` and `crd2idx` to check the order in which CuTe visits modes.
:::

::: refentry
[**CUTLASS include/cute/layout.hpp at commit fec108a**](https://github.com/NVIDIA/cutlass/blob/fec108a57c92430cf2802ca970302ba12fe01e5d/include/cute/layout.hpp) (NVIDIA)

Check the preconditions in `coalesce`, `composition_impl`, `complement` and `logical_divide` when a small example fails.
:::

::: refentry
[**CUTLASS python/CuTeDSL source directory**](https://github.com/NVIDIA/cutlass/tree/main/python/CuTeDSL) (NVIDIA)

The Python implementation of CuTe DSL. Use the pinned examples above for complete kernels.
:::

::: refentry
[**CuTe DSL API: cute.runtime (from_dlpack, make_fake_compact_tensor, sym_int32/sym_int64)**](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/cute_dsl_api/cute_runtime.html) (NVIDIA)

Check how to import a tensor through DLPack or describe a tensor with symbolic dimensions for compilation.
:::

::: refentry
[**CuTe DSL TVM FFI Compilation**](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/guides/tvm_ffi_compilation.html) (NVIDIA)

Shows how to precompile with fake tensors and call the result positionally through TVM FFI.
:::

::: refentry
[**CuTe Inverse Layout**](https://leimao.github.io/blog/CuTe-Inverse-Layout/) (Lei Mao)

Derives a right inverse and checks it against CuTe.
:::

::: refentry
[**CuTe Layout Representation and Algebra (arXiv abstract)**](https://arxiv.org/abs/2603.02298) (Cris Cecka (NVIDIA))

See the PDF of version 2 for the tables on composition, complement, inverses, products and division. The HTML rendering checked for this book ended at Section 2.4.4.
:::

::: refentry
[**CuTe Thread-Value Layout**](https://leimao.github.io/blog/CuTe-Thread-Value-Layout/) (Lei Mao)

Maps a thread ID and a value index to a position in a tile.
:::

::: refentry
[**On CuTe layouts (work in progress)**](https://hyhieu.github.io/blog/on_cute_layouts) (Hyhieu Pham (blog author))

An introduction to the algebra behind layout operations. Use the versioned CuTe reference for the exact definitions.
:::
:::::

### Shared Memory Swizzling, GEMM, TMA & Blackwell `tcgen05` / `NVFP4` {#shared-memory-swizzling-gemm-tma-blackwell-tcgen05-nvfp4}

::::: refcards
::: refentry
[**An Efficient Matrix Transpose in CUDA C/C++**](https://developer.nvidia.com/blog/efficient-matrix-transpose-cuda-cc/) (Mark Harris (NVIDIA))

Tests `TILE_DIM + 1` padding on the M2050 and K20c.
:::

::: refentry
[**CUDA C++ Best Practices Guide**](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html) (NVIDIA)

Worked examples of coalescing, occupancy and shared-memory bank conflicts.
:::

::: refentry
[**CUDA Matrix Multiplication**](https://leimao.github.io/blog/CUDA-Matrix-Multiplication/) (Lei Mao)

Derives the change from $1/4$ to $d/4$ FLOP/B when a square FP32 tile of width $d$ reuses both inputs. Includes RTX 3090 timings.
:::

::: refentry
[**CUDA Shared Memory Bank**](https://leimao.github.io/blog/CUDA-Shared-Memory-Bank/) (Lei Mao)

Shows why a pitch of 33 words distributes a column read across the banks.
:::

::: refentry
[**GPU Glossary: Shared Memory**](https://modal.com/gpu-glossary/device-software/shared-memory) (Modal)

Describes the relationship between shared memory and the SM's L1 cache.
:::

::: refentry
[**GPU Glossary: Tensor Memory Accelerator**](https://modal.com/gpu-glossary/device-hardware/tensor-memory-accelerator) (Modal)

Explains how one thread can launch a bulk transfer without staging the payload in registers.
:::

::: refentry
[**NVIDIA Hopper Architecture In-Depth**](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/) (NVIDIA)

Hopper SM diagrams, TMA and thread block clusters.
:::

::: refentry
[**Using Shared Memory in CUDA C/C++**](https://developer.nvidia.com/blog/using-shared-memory-cuda-cc/) (NVIDIA)

Introduces shared storage, tiling and bank conflicts with a small CUDA C++ kernel.
:::

::: refentry
[**CUDA Programming Guide: Compute Capabilities**](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html) (NVIDIA)

Lists cache capacity, shared-memory budgets and block limits by compute capability.
:::

::: refentry
[**CUDA Shared Memory Swizzling**](https://leimao.github.io/blog/CUDA-Shared-Memory-Swizzling/) (Lei Mao)

Compares padded and XOR-swizzled matrix transposes on an RTX 3090.
:::

::: refentry
[**CUTLASS CuTe C++ documentation**](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/index.html) (NVIDIA)

Defines the layout terminology used for TMEM in [Chapter 9](#ch08).
:::

::: refentry
[**CUTLASS Python DSL (CuTe DSL) overview**](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/overview.html) (NVIDIA)

Introduces the API layers used in the Python `tcgen05` examples.
:::

::: refentry
[**CuTe Swizzle**](https://leimao.github.io/blog/CuTe-Swizzle/) (Lei Mao)

Works through the bit fields of `Swizzle<B,M,S>`.
:::

::: refentry
[**Hopper Tuning Guide**](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html) (NVIDIA)

Gives Hopper resource limits for the architecture comparison.
:::

::: refentry
[**How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance**](https://siboehm.com/articles/22/CUDA-MMM) (Simon Boehm)

Measures each change from a naive matrix product to a kernel approaching cuBLAS throughput. The sequence inspired the [GEMM ladder](#ch04).
:::

::: refentry
[**Kernel Design for Hopper, lesson 8**](https://cudacourseh100.github.io/pages/lesson-8.html) (Prateek Shukla)

Compares the FP16 Tensor Core ridge with the FP32 CUDA core ridge on Hopper.
:::

::: refentry
[**NVIDIA Technical Blog — Introducing NVFP4**](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/) (NVIDIA)

Describes the FP8 scale shared by 16 NVFP4 values. [Chapter 9](#ch08) uses this block size in its quantization example.
:::

::: refentry
[**Programming Tensor Cores in CUDA 9**](https://developer.nvidia.com/blog/programming-tensor-cores-cuda-9/) (NVIDIA)

Introduces the WMMA interface for programming Tensor Cores.
:::

::: refentry
[**siboehm/SGEMM_CUDA**](https://github.com/siboehm/SGEMM_CUDA) (Simon Boehm)

CUDA source for each step in Boehm's matrix multiplication article.
:::

::: refentry
[**CUDA Driver API: Tensor Map Object Management**](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__TENSOR__MEMORY.html) (NVIDIA)

Defines `CUtensorMapSwizzle` and the constraints on the innermost box dimension. The [CUDA header](https://docs.nvidia.com/cuda/archive/13.5.0/cuda-driver-api/cuda_driver_api/cuda_8h_source.html) gives the size of `CUtensorMap`.
:::

::: refentry
[**CUTLASS CuTe DSL dense_gemm.py (Blackwell) at commit fec108a**](https://github.com/NVIDIA/cutlass/blob/fec108a57c92430cf2802ca970302ba12fe01e5d/examples/python/CuTeDSL/cute/blackwell/kernel/dense_gemm/dense_gemm.py) (NVIDIA)

Compare the one-CTA and two-CTA paths for the same dense matrix product.
:::

::: refentry
[**CUTLASS CuTe DSL dense_gemm.py (Hopper) at commit fec108a**](https://github.com/NVIDIA/cutlass/blob/fec108a57c92430cf2802ca970302ba12fe01e5d/examples/python/CuTeDSL/cute/hopper/kernel/dense_gemm/dense_gemm.py) (NVIDIA)

Pairs WGMMA with TMA on Hopper’s SM90a target.
:::

::: refentry
[**CUTLASS CuTe DSL dense_gemm_persistent.py (Blackwell) at commit fec108a**](https://github.com/NVIDIA/cutlass/blob/fec108a57c92430cf2802ca970302ba12fe01e5d/examples/python/CuTeDSL/cute/blackwell/kernel/dense_gemm/dense_gemm_persistent.py) (NVIDIA)

Shows the persistent scheduler and the calculation of how many pipeline stages fit in shared memory.
:::

::: refentry
[**CUTLASS Tutorial: Efficient GEMM kernel designs with Pipelining**](https://research.colfax-intl.com/cutlass-tutorial-design-of-a-gemm-kernel/) (Colfax Research)

Measures how increasing stage count changes shared-memory use and throughput on H100.
:::

::: refentry
[**CUTLASS Tutorial: Mastering the NVIDIA Tensor Memory Accelerator (TMA)**](https://research.colfax-intl.com/tutorial-hopper-tma/) (Colfax Research)

CuTe implementations of TMA load, store and multicast. Compare the address patterns with the [swizzles](#ch06) in Chapter 6.
:::

::: refentry
[**CUTLASS Tutorial: Sub-byte GEMM on Blackwell (Part 3)**](https://research.colfax-intl.com/cutlass-tutorial-sub-byte-gemm-on-nvidia-blackwell-gpus/) (Colfax Research)

Covers low-precision operands from E5M2 through E2M1 and the TMA types for packed elements.
:::

::: refentry
[**CUTLASS Tutorial: Writing GEMM Kernels Using Tensor Memory (Part 1)**](https://research.colfax-intl.com/cutlass-tutorial-writing-gemm-kernels-using-tensor-memory-for-nvidia-blackwell-gpus/) (Colfax Research)

Explains `tcgen05.mma`, TMEM addressing and allocation in columns.
:::

::: refentry
[**CUTLASS examples/70_blackwell_gemm**](https://github.com/NVIDIA/cutlass/tree/main/examples/70_blackwell_gemm) (NVIDIA)

Follow TMEM allocation and the order of pipeline operations in a two-CTA SM100 GEMM. Compare the shared-memory budget with the CuTe Python calculation in `dense_gemm_persistent.py`.
:::

::: refentry
[**CUTLASS include/cute/arch/mma_sm100_umma.hpp at commit fec108a**](https://github.com/NVIDIA/cutlass/blob/fec108a57c92430cf2802ca970302ba12fe01e5d/include/cute/arch/mma_sm100_umma.hpp) (NVIDIA)

The `SM100_MMA_*` wrappers identify which operands come from shared memory and which come from TMEM.
:::

::: refentry
[**CUTLASS include/cute/arch/mma_sm90_gmma.hpp at commit fec108a**](https://github.com/NVIDIA/cutlass/blob/fec108a57c92430cf2802ca970302ba12fe01e5d/include/cute/arch/mma_sm90_gmma.hpp) (NVIDIA)

Compare the `m64nNk16` variants as the output width changes.
:::

::: refentry
[**CUTLASS include/cute/arch/tmem_allocator_sm100.hpp at commit fec108a**](https://github.com/NVIDIA/cutlass/blob/fec108a57c92430cf2802ca970302ba12fe01e5d/include/cute/arch/tmem_allocator_sm100.hpp) (NVIDIA)

This allocator checks that the requested column count is a power of two and at least 32.
:::

::: refentry
[**CUTLASS include/cute/atom/copy_traits_sm90_tma_swizzle.hpp at commit fec108a**](https://github.com/NVIDIA/cutlass/blob/fec108a57c92430cf2802ca970302ba12fe01e5d/include/cute/atom/copy_traits_sm90_tma_swizzle.hpp) (NVIDIA)

Maps CuTe swizzles to TMA hardware modes.
:::

::: refentry
[**CUTLASS include/cute/swizzle.hpp at commit fec108a**](https://github.com/NVIDIA/cutlass/blob/fec108a57c92430cf2802ca970302ba12fe01e5d/include/cute/swizzle.hpp) (NVIDIA)

The `yyy_msk` and `zzz_msk` masks define the XOR used in the Chapter 6 checker. For 64 FP16 elements per row, compare element 64 moving to 72 with the corresponding change from byte 128 to byte 144.
:::

::: refentry
[**CUTLASS include/cute/swizzle_layout.hpp at commit fec108a**](https://github.com/NVIDIA/cutlass/blob/fec108a57c92430cf2802ca970302ba12fe01e5d/include/cute/swizzle_layout.hpp) (NVIDIA)

Shows how a swizzle composes with the underlying layout.
:::

::: refentry
[**CUTLASS include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized.hpp at commit fec108a**](https://github.com/NVIDIA/cutlass/blob/fec108a57c92430cf2802ca970302ba12fe01e5d/include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized.hpp) (NVIDIA)

Compare `load()` and `mma()` to see where the producer hands a stage to the consumer.
:::

::: refentry
[**CUTLASS include/cutlass/pipeline/sm100_pipeline.hpp at commit fec108a**](https://github.com/NVIDIA/cutlass/blob/fec108a57c92430cf2802ca970302ba12fe01e5d/include/cutlass/pipeline/sm100_pipeline.hpp) (NVIDIA)

The Blackwell pipeline implementation shows how the CTA pair coordinates across a cluster.
:::

::: refentry
[**CUTLASS include/cutlass/pipeline/sm90_pipeline.hpp at commit fec108a**](https://github.com/NVIDIA/cutlass/blob/fec108a57c92430cf2802ca970302ba12fe01e5d/include/cutlass/pipeline/sm90_pipeline.hpp) (NVIDIA)

Trace one slot in `PipelineTmaAsync` from the producer’s `empty` wait through TMA completion to the consumer’s release.
:::

::: refentry
[**CUTLASS sm90_gemm_tma_warpspecialized_pingpong.hpp**](https://raw.githubusercontent.com/NVIDIA/cutlass/main/include/cutlass/gemm/kernel/sm90_gemm_tma_warpspecialized_pingpong.hpp) (NVIDIA CUTLASS)

Shows how a 384-thread CTA divides registers between producer and consumer warpgroups.
:::

::: refentry
[**CUTLASS tutorial: NVFP4 blockscaled GEMM on SM12x**](https://research.colfax-intl.com/cutlass-tutorial-nvfp4-blockscaled-gemm-on-nvidia-rtx-pro-blackwell-gpus-sm12x/) (Colfax Research)

Compares SM10x and SM12x implementations of block-scaled GEMM.
:::

::: refentry
[**Colfax Research — CUTLASS WGMMA on Hopper**](https://research.colfax-intl.com/cutlass-tutorial-wgmma-hopper/) (Colfax Research)

Maps WGMMA operands in registers and shared memory to the participating warpgroup.
:::

::: refentry
[**CuTe DSL API: cute.nvgpu.cpasync (make_tiled_tma_atom)**](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/cute_dsl_api/cute_nvgpu_cpasync.html) (NVIDIA)

Check the signatures of `make_tiled_tma_atom` and `tma_partition` and the barrier argument passed to `cute.copy`.
:::

::: refentry
[**CuTe DSL API: cute.nvgpu.tcgen05**](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/cute_dsl_api/cute_nvgpu_tcgen05.html) (NVIDIA)

Lists target and tile-shape restrictions by `CtaGroup`.
:::

::: refentry
[**CuTe DSL API: utils sm100**](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/cute_dsl_api/utils_sm100.html) (NVIDIA)

Documents `make_trivial_tiled_mma` and the TMEM helpers.
:::

::: refentry
[**CuTe DSL Warpgroup MMA (WGMMA) Programming Guide**](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/guides/mma/wgmma_programming.html) (NVIDIA)

Shows the order of fences, group commits and waits in a Hopper WGMMA loop.
:::

::: refentry
[**CuTe Python DSL: Primitives (CUTLASS 4.8.0)**](https://docs.nvidia.com/cutlass/4.8.0/media/docs/pythonDSL/primitives.html) (NVIDIA CUTLASS)

Compares the encodings of `WgmmaSwizzle` and `Tcgen05SmemSwizzle`.
:::

::: refentry
[**FA3 worklog**](https://monishver11.github.io/blog/2026/fa3-worklog/) (Monishver Chandrasekaran)

Reports how warp specialization and `setmaxnreg` affected an FA3 implementation on one H100.
:::

::: refentry
[**Microscaling Data Formats for Deep Learning (arXiv:2310.10537)**](https://arxiv.org/abs/2310.10537) (Rouhani et al. (OCP MX — Microsoft, AMD, Arm, Meta, Intel, NVIDIA, Qualcomm))

Each block of 32 MX values shares one E8M0 scale. Compare that with the 16 values per scale in the NVFP4 article above.
:::

::: refentry
[**Outperforming cuBLAS on H100: a Worklog**](https://cudaforfun.substack.com/p/outperforming-cublas-on-h100-a-worklog) (Pranjal Shankhdhar)

Records each change to an H100 GEMM and compares its throughput with cuBLAS on the tested shapes.
:::

::: refentry
[**WGMMADescriptor (Modular MAX)**](https://max.modular.com/api/mojo/max/gpu/compute/mma/WGMMADescriptor/) (Modular)

An independent implementation of the WGMMA descriptor's two-bit swizzle field.
:::

::: refentry
[**include/cute/arch/mma_sm90_desc.hpp (raw)**](https://raw.githubusercontent.com/NVIDIA/cutlass/main/include/cute/arch/mma_sm90_desc.hpp) (NVIDIA CUTLASS)

The header diagram locates the swizzle mode in bits 62–63 and identifies the leading and stride byte offsets.
:::

::: refentry
[**include/cute/atom/mma_traits_sm90_gmma.hpp (raw)**](https://raw.githubusercontent.com/NVIDIA/cutlass/main/include/cute/atom/mma_traits_sm90_gmma.hpp) (NVIDIA CUTLASS)

Shows how `Layout_K_SW128_Atom` combines a layout with `Swizzle<3,4,3>`.
:::

::: refentry
[**tcgen05 MMA Programming Guide (CuTe Python DSL)**](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/guides/mma/tcgen05_programming.html) (NVIDIA CUTLASS)

Compares Hopper WGMMA with Blackwell's single-thread issue and TMEM accumulator.
:::

::: refentry
[**CUTLASS & CuTe Python DSL Documentation**](https://docs.nvidia.com/cutlass/latest/index.html) (NVIDIA CUTLASS)

Guides for block-scaled `tcgen05` GEMMs, `Sm1xxBlockScaledBasicChunk`, and `Sm103GroupedBlockScaledGemmKernel`.
:::
:::::

### Kernel Fusion, Triton, `torch.compile` & Tile Compilers {#kernel-fusion-triton-torch.compile-tile-compilers}

::::: refcards
::: refentry
[**PyTorch blog index**](https://pytorch.org/blog/) (PyTorch)

Search the index for Helion, TorchTLX and other kernel DSLs.
:::

::: refentry
[**Triton 01 Vector Addition**](https://triton-lang.org/main/getting-started/tutorials/01-vector-add.html) (Triton)

Follows `program_id` through offset calculation, tail masking and launch grid setup.
:::

::: refentry
[**Triton 02 Fused Softmax**](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html) (Triton)

The unfused example reads $5MN+2M$ elements and writes $3MN+2M$. If each row fits on chip, the fused kernel reads and writes each of the $MN$ elements just once.
:::

::: refentry
[**Triton API — triton.jit**](https://triton-lang.org/main/python-api/generated/triton.jit.html) (OpenAI / Triton community)

Describes the arguments of `@triton.jit` and the specialization of compile-time values.
:::

::: refentry
[**Triton documentation**](https://triton-lang.org/main/index.html) (OpenAI / Triton community)

The programming model, language reference and runtime APIs.
:::

::: refentry
[**Triton tutorials (getting started)**](https://triton-lang.org/main/getting-started/tutorials/index.html) (OpenAI / Triton community)

Examples of how a tile program expresses softmax, matrix multiplication and attention.
:::

::: refentry
[**cuTile Python Quickstart**](https://docs.nvidia.com/cuda/cutile-python/quickstart.html) (NVIDIA)

Lists platform requirements and illustrates tile indexing with vector addition.
:::

::: refentry
[**pytorch/helion examples/add.py**](https://raw.githubusercontent.com/pytorch/helion/main/examples/add.py) (PyTorch (Meta))

A minimal `@helion.kernel` with an `hl.tile` loop.
:::

::: refentry
[**tl.load**](https://triton-lang.org/main/python-api/generated/triton.language.load.html) (Triton)

A masked load without `other` leaves the result undefined. If the next operation is a reduction, supply its identity, such as zero for a sum or negative infinity for a floating-point maximum.
:::

::: refentry
[**tl.store**](https://triton-lang.org/main/python-api/generated/triton.language.store.html) (Triton)

Specifies how `tl.store` broadcasts values and applies a mask.
:::

::: refentry
[**torch.compile documentation**](https://docs.pytorch.org/docs/stable/generated/torch.compile.html) (PyTorch)

Defines `mode`, `fullgraph` and `dynamic` in the graph compilation interface.
:::

::: refentry
[**torch.compile tutorial**](https://docs.pytorch.org/tutorials/intermediate/torch_compile_tutorial.html) (PyTorch)

Separates the cost of first-call compilation from subsequent execution.
:::

::: refentry
[**triton.language API index**](https://triton-lang.org/main/python-api/triton.language.html) (Triton)

Groups language operations by function.
:::

::: refentry
[**CUTLASS and CuTe DSL: writing GPU kernels in Python (2026)**](https://www.spheron.network/blog/cutlass-cute-dsl-writing-gpu-kernels-in-python-2026/) (Mitrasish (Spheron))

Compares how Triton and the CuTe DSL express tiled workloads.
:::

::: refentry
[**Helion documentation**](https://helionlang.com/) (PyTorch (Meta))

Lists support status by backend.
:::

::: refentry
[**PyTorch 2.15 release blog**](https://pytorch.org/blog/pytorch-2-15-release-blog/) (PyTorch)

Summarizes kernel DSL support in the PyTorch 2.15 release.
:::

::: refentry
[**PyTorch tutorial — Python custom operators**](https://docs.pytorch.org/tutorials/advanced/python_custom_ops.html) (PyTorch)

Shows how to register the metadata and gradient computations for a custom operation.
:::

::: refentry
[**TileLang documentation**](https://tilelang.com/) (tile-ai)

Installation, supported targets and examples of tile scheduling.
:::

::: refentry
[**TorchDynamo / TorchInductor overview**](https://docs.pytorch.org/docs/stable/torch.compiler.html) (PyTorch)

Separates Dynamo's graph capture from Inductor's code generation.
:::

::: refentry
[**Triton (triton-lang/triton, GitHub)**](https://github.com/triton-lang/triton) (OpenAI / Triton community)

The compiler source for tracing the lowering passes in [Chapter 17](#ch17).
:::

::: refentry
[**Triton Matrix Multiplication tutorial**](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html) (Philippe Tillet / Triton)

In the tutorial’s example, grouping output tiles cuts the number of input blocks needed for the first nine output tiles from 90 to 54.
:::

::: refentry
[**Triton releases**](https://github.com/triton-lang/triton/releases) (triton-lang)

Check compiler and backend changes against the installed Triton version.
:::

::: refentry
[**Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations**](https://www.eecs.harvard.edu/~htk/publication/2019-mapl-tillet-kung-cox.pdf) (Tillet, Kung, Cox (Harvard))

Presents Triton's original tile-based intermediate representation.
:::

::: refentry
[**cuda.bindings documentation (latest)**](https://nvidia.github.io/cuda-python/cuda-bindings/latest/) (NVIDIA)

Covers bindings for the driver, runtime, NVRTC and nvJitLink. Match the reference to your installed wheel.
:::

::: refentry
[**cuda.core documentation (latest)**](https://nvidia.github.io/cuda-python/cuda-core/latest/) (NVIDIA)

Lists installation requirements and the interfaces for devices, programs, linkers, streams and buffers.
:::

::: refentry
[**cuda.core samples: vectorAdd.py**](https://raw.githubusercontent.com/NVIDIA/cuda-python/main/samples/cuda_core/vectorAdd/vectorAdd.py) (NVIDIA)

Compiles a CUDA C++ template with `Program.compile` and launches the resulting kernel.
:::

::: refentry
[**pytorch/ao (GitHub)**](https://github.com/pytorch/ao) (PyTorch)

Examples of FP8 conversion kernels and their integration with `torch.compile`.
:::

::: refentry
[**pytorch/helion README**](https://github.com/pytorch/helion) (PyTorch (Meta))

Lists the available backends and demonstrates autotuning.
:::

::: refentry
[**tile-ai/tilelang README**](https://github.com/tile-ai/tilelang) (tile-ai)

Lists targets and shows a GEMM written with `@tilelang.jit`.
:::

::: refentry
[**torch.compiler FAQ**](https://docs.pytorch.org/docs/stable/torch.compiler_faq.html) (PyTorch)

Explains how graph breaks interrupt optimization across operations.
:::

::: refentry
[**torch.compile troubleshooting (main)**](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/torch.compiler_troubleshooting.html) (PyTorch)

Set `TORCH_LOGS` to inspect graph breaks, recompilations or generated code. This link follows the development branch.
:::

::: refentry
[**torch.library (custom ops) documentation**](https://docs.pytorch.org/docs/stable/library.html) (PyTorch)

Defines `torch.library.custom_op` and the rules for registering autograd support.
:::

::: refentry
[**triton.Config**](https://triton-lang.org/main/python-api/generated/triton.Config.html) (Triton)

Defines `num_warps`, `num_stages` and `num_ctas`.
:::

::: refentry
[**triton.autotune**](https://triton-lang.org/main/python-api/generated/triton.autotune.html) (Triton)

The `key` argument selects which changes in the inputs trigger a new search.
:::

::: refentry
[**Evaluating CUDA Tile for AI Workloads on Hopper and Blackwell GPUs**](https://arxiv.org/abs/2604.23466) (Yadav, Zhao, Kumar)

Compares GEMM implementations with cuBLAS across matrix shapes and GPU generations.
:::

::: refentry
[**PyTorch 2 (ASPLOS 2024 paper PDF)**](https://docs.pytorch.org/assets/pytorch2-2.pdf) (Ansel et al. (Meta and others))

Describes the roles of Dynamo, AOTAutograd and Inductor during inference and training.
:::

::: refentry
[**cuTile Python README (NVIDIA/cutile-python)**](https://github.com/NVIDIA/cutile-python) (NVIDIA)

Lists supported architectures and describes the role of `tileiras` in a tile launch.
:::

::: refentry
[**tl.make_tensor_descriptor**](https://triton-lang.org/main/python-api/generated/triton.language.make_tensor_descriptor.html) (Triton)

Specifies the base alignment and stride restrictions for tensor descriptors.
:::
:::::

### FlashAttention, Distributed Scaling, Serving & MoE {#flashattention-distributed-scaling-serving-moe}

::::: refcards
::: refentry
[**Colfax Research index (page 4)**](https://research.colfax-intl.com/?query-33-page=4) (Colfax Research)

Look for Jay Shah's 2024 talk on CUTLASS and FlashAttention-3.
:::

::: refentry
[**NVIDIA Technical Blog — Getting Started with CUDA Graphs**](https://developer.nvidia.com/blog/cuda-graphs/) (NVIDIA)

Measures the launch overhead saved by replaying a graph.
:::

::: refentry
[**torch.distributed documentation**](https://docs.pytorch.org/docs/stable/distributed.html) (PyTorch)

Covers process groups, backend initialization, all-reduce and all-gather.
:::

::: refentry
[**torch.distributed.fsdp documentation**](https://docs.pytorch.org/docs/stable/fsdp.html) (PyTorch)

Compare the FSDP wrapper's sharding strategies with the state budget in [Chapter 14](#ch12:memory).
:::

::: refentry
[**vLLM documentation**](https://docs.vllm.ai/en/latest/) (vLLM project)

Check inference settings and CUDA Graph options against the version of vLLM you run.
:::

::: refentry
[**Basic idea behind FlashAttention**](https://damek.github.io/random/basic-idea-behind-flash-attention/) (Damek Davis)

Derives the update rule for the original FlashAttention algorithm and bounds the amount of data moved between HBM and on-chip memory.
:::

::: refentry
[**CUDA Programming Guide — 4.2. CUDA Graphs**](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html) (NVIDIA)

Lists stream capture restrictions and the operations that can enter a graph.
:::

::: refentry
[**Colfax Research — FlashAttention-3 (blog version)**](https://research.colfax-intl.com/flashattention-3-fast-and-accurate-attention-with-asynchrony-and-low-precision/) (Colfax Research (Shah, Bikshandi, Dao))

In the ping-pong schedule, one warpgroup executes a GEMM while another computes softmax.
:::

::: refentry
[**Colfax Research — publications index**](https://research.colfax-intl.com/) (Colfax Research)

Collects tutorials on Hopper, Blackwell and FlashAttention-3.
:::

::: refentry
[**Dao-AILab flash-attention (GitHub)**](https://github.com/Dao-AILab/flash-attention) (Dao-AILab)

Follow the backward kernel to see which forward quantities it recomputes.
:::

::: refentry
[**Efficient Memory Management for LLM Serving with PagedAttention (arXiv:2309.06180)**](https://arxiv.org/abs/2309.06180) (UC Berkeley / Stanford et al.)

Explains how paging the KV cache reduces fragmentation and enables sharing.
:::

::: refentry
[**FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning**](https://arxiv.org/abs/2307.08691) (Stanford / Dao)

Describes the revised split of work across warps and query blocks.
:::

::: refentry
[**FlashAttention-4: Algorithm and Kernel Co-Design for Blackwell GPUs**](https://rits.shanghai.nyu.edu/ai/flashattention-4-algorithm-and-kernel-co-design-for-blackwell-gpus/) (Utku Ege Tuluk (NYU Shanghai RITS))

An introduction to TMEM and asynchronous pipelines in FA4. See also the FA4 paper below.
:::

::: refentry
[**FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness**](https://arxiv.org/abs/2205.14135) (Dao, Fu, Ermon, Rudra, Ré)

Derives the HBM traffic bound for tiled exact attention.
:::

::: refentry
[**How to Scale Your Model: All About GPUs**](https://jax-ml.github.io/scaling-book/gpus/) (Google DeepMind (Austin, Patil, Paszke, Pope))

Compares the H100 and B200. For B300, [Chapter 1](#ch01:b300-measured) distinguishes the 8 TB/s hardware peak from an assumed sustained rate.
:::

::: refentry
[**How to Scale Your Model: Training**](https://jax-ml.github.io/scaling-book/training/) (Google DeepMind (Austin et al.))

Compares communication with computation for DP, FSDP and TP and derives a critical batch size.
:::

::: refentry
[**Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism (arXiv:1909.08053)**](https://arxiv.org/abs/1909.08053) (NVIDIA)

Shows where the all-reduce falls when a column-parallel layer feeds a row-parallel layer.
:::

::: refentry
[**NCCL CUDA Graphs usage**](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/cudagraph.html) (NVIDIA)

Lists conditions for capturing and replaying NCCL operations.
:::

::: refentry
[**NCCL Group Calls**](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/groups.html) (NVIDIA)

Shows how to group calls with `ncclGroupStart` and `ncclGroupEnd`. All ranks must still issue collectives in the same order.
:::

::: refentry
[**NCCL Overview**](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/overview.html) (NVIDIA)

Lists collective operations and supported interconnects.
:::

::: refentry
[**NCCL User Guide**](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/index.html) (NVIDIA)

Describes collective semantics and configuration options.
:::

::: refentry
[**NVSHMEM 3.8.0 Release Notes**](https://docs.nvidia.com/nvshmem/release-notes-install-guide/release-notes/release-3800.html) (NVIDIA)

Records tested environments and known limitations for NVSHMEM 3.8.0.
:::

::: refentry
[**Online softmax**](https://pramodith.github.io/posts/online-softmax/) (Pramodith)

Derives the correction factor needed when the running row maximum changes.
:::

::: refentry
[**Online normalizer calculation for softmax**](https://arxiv.org/abs/1805.02867) (Milakov, Gimelshein (NVIDIA))

Derives the running maximum and rescaling used in online softmax. When the maximum rises from 3 to 5, the old weights shrink by $e^{-2}$. Locate that factor in both sums in [the forward pass](#fa4-forward).
:::

::: refentry
[**PyTorch Blog — Training with Float8 and FSDP2**](https://pytorch.org/blog/training-using-float8-fsdp2/) (PyTorch)

Measures the effect of FP8 on distributed training with FSDP2.
:::

::: refentry
[**PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel (arXiv:2304.11277)**](https://arxiv.org/abs/2304.11277) (Zhao et al. (PyTorch team))

Describes the sharding design and measures communication overlap in PyTorch FSDP.
:::

::: refentry
[**The Evolution of FlashAttention**](https://iclr-blogposts.github.io/2026/blog/2026/the-evolution-of-flashattention/) (ICLR 2026 blog track)

Surveys the algorithmic changes across four generations. The individual papers give the benchmark conditions.
:::

::: refentry
[**The Ultra-Scale Playbook (Hugging Face)**](https://huggingface.co/spaces/nanotron/ultrascale-playbook) (Hugging Face)

Compares the memory and communication costs of data, tensor, pipeline and context parallelism.
:::

::: refentry
[**The Ultra-Scale Playbook (full article)**](https://nanotron-ultrascale-playbook.static.hf.space/index.html) (Hugging Face / nanotron)

The full text makes it easy to search for a particular memory or communication formula.
:::

::: refentry
[**Together AI — FlashAttention-4 blog post**](https://www.together.ai/blog/flashattention-4) (Together AI)

Discusses FA4 results on Blackwell. Check the hardware and head dimension when comparing runs.
:::

::: refentry
[**Tri Dao — FlashAttention-3 blog post**](https://tridao.me/blog/2024/flash3/) (Tri Dao)

The author's introduction to overlapping the FA3 pipelines.
:::

::: refentry
[**Tri Dao — FlashAttention-4 blog post**](https://tridao.me/blog/2026/flash4/) (Tri Dao)

Explains how exponential throughput can limit a kernel even as Tensor Core throughput increases.
:::

::: refentry
[**Triton 06 Fused Attention**](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html) (Triton)

Follow the online softmax update through the tile loop and compare throughput at different head dimensions.
:::

::: refentry
[**ZeRO: Memory Optimizations Toward Training Trillion Parameter Models (arXiv:1910.02054)**](https://arxiv.org/abs/1910.02054) (Microsoft)

Separates the savings from sharding optimizer state, gradients and parameters.
:::

::: refentry
[**nccl-tests PERFORMANCE.md**](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md) (NVIDIA (GitHub))

Derives the multiplier from `algbw` to `busbw`. For all-reduce on $n$ ranks it is $2(n-1)/n$.
:::

::: refentry
[**vLLM (GitHub)**](https://github.com/vllm-project/vllm) (vLLM project)

Source for the scheduler and paged attention kernels.
:::

::: refentry
[**vLLM CUDA Graphs design**](https://docs.vllm.ai/en/latest/design/cuda_graphs/) (vLLM project)

Lists graph capture modes and their compatibility with attention backends.
:::

::: refentry
[**vLLM PagedAttention design**](https://docs.vllm.ai/en/latest/design/paged_attention/) (vLLM project)

Describes the original KV block layout. Check the implementation for later changes.
:::

::: refentry
[**Dao-AILab flash-attention — hopper/ directory**](https://github.com/Dao-AILab/flash-attention/tree/main/hopper) (Dao-AILab)

Follow the producer and consumer warpgroups through the FA3 barrier pipeline.
:::

::: refentry
[**DeepSeek-V3 Technical Report (arXiv:2412.19437)**](https://arxiv.org/abs/2412.19437) (DeepSeek-AI)

Separates the bias used for expert selection from the scores used for weighting. Also describes shared experts and the DualPipe schedule.
:::

::: refentry
[**Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM (arXiv:2104.04473)**](https://arxiv.org/abs/2104.04473) (NVIDIA / Stanford / Microsoft)

Derives the idle time saved by interleaving pipeline stages.
:::

::: refentry
[**FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision**](https://arxiv.org/abs/2407.08608) (Shah et al. (Dao-AILab·Colfax·Meta·NVIDIA·Princeton·Together AI))

Shows how FA3 overlaps TMA and WGMMA through warp specialization and evaluates the low-precision path.
:::

::: refentry
[**FlashAttention-4 (CuTeDSL) README**](https://raw.githubusercontent.com/Dao-AILab/flash-attention/main/flash_attn/cute/README.md) (Dao-AILab)

Gives installation and calling conventions for the CuTe DSL implementation of `flash_attn_func`.
:::

::: refentry
[**FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling (arXiv:2603.05451)**](https://arxiv.org/abs/2603.05451) (Zadouri et al. (Princeton / Together AI / Meta / NVIDIA / Colfax Research))

Describes how Blackwell’s attention pipeline uses TMEM and `tcgen05`.
:::

::: refentry
[**NCCL Environment Variables**](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html) (NVIDIA)

Check `NCCL_ALGO`, `NCCL_PROTO` and `NCCL_DEBUG` when reproducing a communication trace.
:::

::: refentry
[**NVIDIA NCCL (GitHub)**](https://github.com/NVIDIA/nccl) (NVIDIA)

Source for the ring and tree selection logic.
:::

::: refentry
[**NVIDIA NVSHMEM (GitHub)**](https://github.com/NVIDIA/nvshmem) (NVIDIA)

Examples of communication initiated inside GPU kernels.
:::

::: refentry
[**NVSHMEM API documentation**](https://docs.nvidia.com/nvshmem/api/index.html) (NVIDIA)

Defines the symmetric heap and the semantics of one-sided puts and gets.
:::

::: refentry
[**Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention (arXiv:2502.11089)**](https://arxiv.org/abs/2502.11089) (DeepSeek-AI / Peking University et al.)

Designs a trainable sparse attention pattern around the blocks that a GPU can execute efficiently.
:::

::: refentry
[**Optimization diaries: FlashAttention-4 backward, head dim 64**](https://research.colfax-intl.com/optimization-diaries-improving-flashattention-4-backward-for-head-dimension-64/) (Colfax Research)

Follows the use of TMEM in the B200 backward kernel for head dimension 64.
:::

::: refentry
[**VSA: Faster Video Diffusion with Trainable Sparse Attention (arXiv:2505.13389)**](https://arxiv.org/abs/2505.13389) (Peiyuan Zhang, Yongqi Chen, Haofeng Huang, Will Lin, Zhengzhong Liu, Ion Stoica, Eric Xing, Hao Zhang)

A video diffusion application of trainable block-sparse attention.
:::

::: refentry
[**sm103_grouped_blockscaled_gemm.py (CuTe Python DSL)**](https://github.com/NVIDIA/cutlass/blob/b2f249acd20392beeb16f5e5a31f4f1a4e38b3bd/examples/python/CuTeDSL/cute/blackwell/kernel/blockscaled_grouped_gemm/sm103_grouped_blockscaled_gemm.py) (NVIDIA CUTLASS)

Shows how the SM103 kernel divides work among seven warps, advances along $K$ in steps of 768 and updates tensor maps in shared memory.
:::

::: refentry
[**include/cutlass/detail/sm103_blockscaled_layout.hpp**](https://github.com/NVIDIA/cutlass/blob/b2f249acd20392beeb16f5e5a31f4f1a4e38b3bd/include/cutlass/detail/sm103_blockscaled_layout.hpp) (NVIDIA CUTLASS)

Trace `Sm103BlockScaledBasicChunk` to check the shared 512-byte scale layout in global memory.
:::

::: refentry
[**FlashInfer Blackwell CuTe-DSL Fused MoE & Swap-AB**](https://github.com/flashinfer-ai/flashinfer) (FlashInfer Team)

Inspect the NVFP4 grouped kernel, the Swap-AB path for small batches and the stream dependencies during graph capture.
:::
:::::

### Megakernels, Persistent Scheduling, Compiler Internals & Courses {#megakernels-persistent-scheduling-compiler-internals-courses}

::::: refcards
::: refentry
[**CUTLASS C++: Blackwell Cluster Launch Control**](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/blackwell_cluster_launch_control.html) (NVIDIA)

Shows how a running cluster uses `clusterlaunchcontrol.try_cancel` to claim work from a cluster that has yet to start.
:::

::: refentry
[**CUTLASS Tutorial: Persistent Kernels and Stream-K**](https://research.colfax-intl.com/cutlass-tutorial-persistent-kernels-and-stream-k/) (Colfax Research)

Works through a partial last wave on a 114-SM H100 PCIe, then compares persistent scheduling with Stream-K.
:::

::: refentry
[**NVIDIA/cuda-tile (CUDA Tile IR)**](https://github.com/NVIDIA/cuda-tile) (NVIDIA)

Source and build instructions for the MLIR-based Tile IR dialect.
:::

::: refentry
[**Machine Learning Systems (mlsyscourse.org)**](https://mlsyscourse.org/schedule) (CMU Machine Learning Systems Course)

Lecture slides and interactive examples of layouts, swizzles, TMA, MoE and megakernels.
:::

::: refentry
[**Machine Learning Systems (mlsysbook.ai)**](https://mlsysbook.ai/vol1/) (Vijay Janapa Reddi et al.)

An open textbook on acceleration, Roofline analysis, benchmarking and distributed training.
:::

::: refentry
[**CUDA Programming Guide §4.14: Cluster Launch Control**](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cluster-launch-control.html) (NVIDIA)

Check when a worker can read a canceled cluster's ID and when it must stop submitting queries.
:::

::: refentry
[**Look Ma, No Bubbles! Designing a Low-Latency Megakernel for Llama-1B**](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles) (Hazy Research (2025))

Describes a 640-thread interpreter with specialized warps and a paged shared-memory allocator.
:::

::: refentry
[**Mirage Persistent Kernel (MPK)**](https://github.com/mirage-project/mirage/tree/mpk) (CMU Catalyst (2025))

Shows how an LLM task graph maps to persistent workers and schedulers.
:::

::: refentry
[**Stream-K: Work-Centric Parallel Decomposition for Dense Matrix-Matrix Multiplication on the GPU (arXiv:2301.03598)**](https://arxiv.org/abs/2301.03598) (Osama et al. (PPoPP 2023))

Splits the reduction dimension to balance work across SMs. The partial outputs still have to be combined. In [Chapter 16](#ch16), check who adds the 14 to the 30 after the two terms go to different workers.
:::

::: refentry
[**MLIR Language Reference**](https://mlir.llvm.org/docs/LangRef/) (LLVM Project)

Defines operations, SSA values, regions and attributes.
:::

::: refentry
[**User Guide for NVPTX Back-End**](https://llvm.org/docs/NVPTXUsage.html) (LLVM Project)

Lists the NVPTX address spaces and the options for lowering LLVM IR with `llc`.
:::

::: refentry
[**CuTe DSL Debugging & IR Inspection**](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/cute_dsl_general/debugging.html) (NVIDIA)

Covers `CUTE_DSL_KEEP`, pass dumps and line information.
:::

::: refentry
[**MLIR: Scaling Compiler Infrastructure for Domain Specific Computation (arXiv:2002.11054)**](https://arxiv.org/abs/2002.11054) (Lattner et al. (CGO 2021))

Describes progressive lowering through multiple dialects.
:::
:::::

## Reading by chapter {#app:reading-order}

If a GEMM gives 14 where you expected 44, start with the [two-tile test](#path-gemm-test). If the answer is right but a buffer stalls on its second use, look at [Chapter 8](#gemm-pipeline). The table suggests sources for each chapter, ordered from left to right. The **Cited** column counts distinct entries in the web reference library linked from each chapter. Select the count in the web edition to see those entries.

::: callout
Sources of the B300 numbers

- **SM count.** The architecture article gives a maximum of 160 SMs. The [B300 examples](#ch01:device-limits) assume 148. Check `multi_processor_count` before sizing your own launch.

- **Compute.** The HGX table lists a sparse BF16 peak of 36 PFLOP/s for eight GPUs. Dense throughput per GPU is $36/(8\times2)=2.25$ PFLOP/s. For FP32, the Best Practices Guide gives 128 results per SM per clock.

- **Residency.** The compute capability 10.3 column lists 2,048 threads and 228 KiB of shared memory per SM. Static shared memory is limited to 48 KiB per block. A block can use up to 227 KiB by opting in to a larger dynamic allocation.
:::

::: {.tablewrap widths="0,27,0,50"}
| **Order** | **Chapter** | **Cited** | **Suggested reading** |
|:-|:---|-:|:---|
| 1 | CH01 · GPU Execution, Occupancy and the Roofline Model | 10 | [Roofline](https://modal.com/gpu-glossary/perf/roofline-model) · [Plot measurements](https://docs.nersc.gov/tools/performance/roofline/) · [Programming guide](https://docs.nvidia.com/cuda/cuda-programming-guide/index.html) · [Optional DSL setup](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/quick_start.html) |
| 2 | CH02 · CuTe Layout Algebra and Tensor Views | 11 | [Quickstart](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/cute/00_quickstart.md) · [Coordinate order](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/cute/01_layout.md) · [Layout algebra](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/cute/02_layout_algebra.md) · [Worked derivations](https://research.colfax-intl.com/a-note-on-the-algebra-of-cute-layouts/) |
| 3 | CH03 · Memory Coalescing, Warp Collectives and Atomics | 10 | [Warps](https://modal.com/gpu-glossary/device-software/warp) · [Coalescing](https://modal.com/gpu-glossary/perf/memory-coalescing) · [Code generation](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/cute_dsl_general/dsl_code_generation.html) · [Reductions](https://developer.download.nvidia.com/assets/cuda/files/reduction.pdf) |
| 4 | CH04 · CuTe Python Compilation and Asynchronous Copies | 9 | [PTX](https://modal.com/gpu-glossary/device-software/parallel-thread-execution) · [ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html) · [SASS](https://modal.com/gpu-glossary/device-software/streaming-assembler) · [Binary tools](https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html) |
| 5 | CH05 · Kernel Profiling, Debugging and Determinism | 8 | [Latency hiding](https://modal.com/gpu-glossary/perf/latency-hiding) · [Sanitizers](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html) · [Timeline](https://docs.nvidia.com/nsight-systems/UserGuide/index.html) · [Warp stalls](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) |
| 6 | CH06 · Shared Memory Banks and XOR Swizzles | 10 | [Bank conflicts](https://modal.com/gpu-glossary/perf/bank-conflict) · [Padding](https://leimao.github.io/blog/CUDA-Shared-Memory-Bank/) · [XOR swizzles](https://leimao.github.io/blog/CuTe-Swizzle/) · [Transpose](https://developer.nvidia.com/blog/efficient-matrix-transpose-cuda-cc/) |
| 7 | CH07 · GEMM Tiling and Tensor Core Optimization | 10 | [Tensor Cores](https://www.nvidia.com/en-us/data-center/tensor-cores/) · [GEMM ladder](https://siboehm.com/articles/22/CUDA-MMM) · [CuTe GEMM](https://github.com/NVIDIA/cutlass/blob/fec108a57c92430cf2802ca970302ba12fe01e5d/examples/python/CuTeDSL/cute/blackwell/kernel/dense_gemm/dense_gemm.py) · [Persistent kernels](https://research.colfax-intl.com/cutlass-tutorial-persistent-kernels-and-stream-k/) |
| 8 | CH08 · Asynchronous Pipelines with TMA and Warp Specialization | 10 | [Barriers](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-barriers.html) · [TMA](https://research.colfax-intl.com/tutorial-hopper-tma/) · [WGMMA](https://research.colfax-intl.com/cutlass-tutorial-wgmma-hopper/) · [FA3 pipeline](https://research.colfax-intl.com/flashattention-3-fast-and-accurate-attention-with-asynchrony-and-low-precision/) |
| 9 | CH09 · Blackwell Tensor Cores, TMEM and tcgen05 | 10 | [NVFP4](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/) · [DSL setup](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/quick_start.html) · [TMEM](https://research.colfax-intl.com/cutlass-tutorial-writing-gemm-kernels-using-tensor-memory-for-nvidia-blackwell-gpus/) · [MMA guide](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/guides/mma/tcgen05_programming.html) |
| 10 | CH10 · Kernel Fusion and RMSNorm in CuTe Python | 7 | [CuTe DSL](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/overview.html) · [PyTorch integration](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/guides/framework_integration.html) · [Graph compilation](https://docs.pytorch.org/tutorials/intermediate/torch_compile_tutorial.html) · [Custom operators](https://docs.pytorch.org/tutorials/advanced/python_custom_ops.html) |
| 11 | CH11 · Online Softmax and FlashAttention | 9 | [Online softmax](https://arxiv.org/abs/1805.02867) · [FA1](https://arxiv.org/abs/2205.14135) · [FA2](https://arxiv.org/abs/2307.08691) · [FA3](https://tridao.me/blog/2024/flash3/) · [FA4](https://arxiv.org/abs/2603.05451) |
| 12 | CH12 · CuTe DSL Compilation and PyTorch Integration | 11 | [Code generation](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/cute_dsl_general/dsl_code_generation.html) · [Runtime](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/cute_dsl_api/cute_runtime.html) · [Blackwell GEMM](https://github.com/NVIDIA/cutlass/blob/fec108a57c92430cf2802ca970302ba12fe01e5d/examples/python/CuTeDSL/cute/blackwell/kernel/dense_gemm/dense_gemm.py) · [Debugging](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/guides/debugging.html) |
| 13 | CH13 · Python GPU Programming with Threads and Tiles | 4 | [Programming model](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html) · [CuTe DSL](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/overview.html) · [Warp reductions](https://developer.nvidia.com/blog/faster-parallel-reductions-kepler/) · [PyTorch integration](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/guides/framework_integration.html) |
| 14 | CH14 · Multi-GPU Parallelism and LLM Serving | 10 | [Scaling](https://jax-ml.github.io/scaling-book/) · [NCCL](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/overview.html) · [FSDP](https://docs.pytorch.org/docs/stable/fsdp.html) · [KV paging](https://arxiv.org/abs/2309.06180) |
| 15 | CH15 · MoE Routing and NVFP4 Grouped GEMM | 6 | [DeepSeek-V3](https://arxiv.org/abs/2412.19437) · [NVFP4](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/) · [Grouped GEMM](https://github.com/NVIDIA/cutlass/blob/b2f249acd20392beeb16f5e5a31f4f1a4e38b3bd/examples/python/CuTeDSL/cute/blackwell/kernel/blockscaled_grouped_gemm/sm103_grouped_blockscaled_gemm.py) · [Swap-AB](https://github.com/flashinfer-ai/flashinfer) |
| 16 | CH16 · Scheduling Persistent Megakernels with CLC and Stream-K | 6 | [Cluster launch control](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cluster-launch-control.html) · [PTX](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html) · [Stream-K](https://arxiv.org/abs/2301.03598) · [Llama](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles) · [Mirage](https://github.com/mirage-project/mirage/tree/mpk) |
| 17 | CH17 · GPU Compiler Lowering from MLIR to SASS | 6 | [MLIR](https://mlir.llvm.org/docs/LangRef/) · [NVPTX](https://llvm.org/docs/NVPTXUsage.html) · [Disassembly](https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html) · [Triton IR](https://www.eecs.harvard.edu/~htk/publication/2019-mapl-tillet-kung-cox.pdf) |
:::

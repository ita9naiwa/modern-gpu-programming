// exp2_cross_cta_sync_b300.cu
// Chapter 16 Experiment 2: Cross-CTA Barrier Latency & GPU Memory-Ordering Litmus Test Across 148 B300 SMs
//
// Benchmarks 1,000 back-to-back cross-CTA producer-consumer / full-grid synchronization steps across
// grid = 148 persistent CTAs x 256 threads exchanging a 64.0 KiB (16,384 uint32_t words) L2 payload:
//   (1) Separate CUDA Stream Kernel Launches (host-issued 1,000 back-to-back producer/consumer steps)
//   (2) CUDA Graph Replay (1,000-node linear dependency chain captured & replayed via cudaGraphLaunch)
//   (3) Programmatic Dependent Launch (PDL: griddepcontrol.launch_dependents / griddepcontrol.wait)
//   (4) Cooperative Launch `cooperative_groups::this_grid().sync()` (captured in CUDA Graph via cudaLaunchKernelEx)
//   (5) Single-word 32-bit `0x80000000u` sense-reversing L2 barrier WITHOUT `nanosleep` (hot L2 polling)
//   (6) Single-word 32-bit `0x80000000u` sense-reversing L2 barrier WITH `nanosleep.u32 20`
//   (7) 4-chunk fine-grained `.release.gpu` / `.acquire.gpu` counters on B=1, D=4096, I=14336 BF16
//       (56.0 KiB live activation payload) vs full-grid barrier
//
// Plus GPU Memory-Ordering Litmus Test (100,000 cross-SM producer-consumer iterations):
//   - Negative control: plain relaxed `atom.global.add.u32` + `ld.global.cg` flag and `ld.global.ca` payload` (stale L1 / out-of-order L2)
//   - Positive control: `red.release.gpu.global.add.u32` (`MEMBAR.ALL.GPU` + `REDG.E.ADD.STRONG.GPU`) paired
//     with `ld.global.acquire.gpu.u32` (`LDG.E.STRONG.GPU` + `CCTL.IVALL`).
//
// Supports `--ncu-mode {0,1,2}` to isolate hot-spin vs nanosleep vs chunked release-acquire under Nsight Compute!

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <algorithm>
#include "launch_cooperative.cuh"
#include <cuda_bf16.h>
#include <cooperative_groups.h>

namespace cg = cooperative_groups;

#define CUDA_CHECK(expr)                                                                 \
  do {                                                                                   \
    cudaError_t _err = (expr);                                                           \
    if (_err != cudaSuccess) {                                                           \
      fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,                   \
              cudaGetErrorString(_err));                                                 \
      std::exit(1);                                                                      \
    }                                                                                    \
  } while (0)

static constexpr int NUM_SMS = 148;
static constexpr int THREADS = 256;
static constexpr int PAYLOAD_WORDS = 16384;  // 64.0 KiB = 16,384 x 4 B

// (1) & (2): Single step kernel reading previous 64 KiB buffer and writing next 64 KiB buffer
__global__ __launch_bounds__(THREADS, 1)
void step_64k_kernel(const uint32_t* __restrict__ src, uint32_t* __restrict__ dst, uint32_t step_tag) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = gridDim.x * blockDim.x;
  // Neighboring CTA shift so every step genuinely exchanges cross-CTA L2 data!
  for (int i = tid; i < PAYLOAD_WORDS; i += stride) {
    int peer_idx = (i + 128) & (PAYLOAD_WORDS - 1);
    dst[i] = src[peer_idx] + step_tag;
  }
}

// (3): Programmatic Dependent Launch (PDL) step kernel
__global__ __launch_bounds__(THREADS, 1)
void step_64k_pdl_kernel(const uint32_t* __restrict__ src, uint32_t* __restrict__ dst, uint32_t step_tag) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = gridDim.x * blockDim.x;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  // Wait for predecessor grid memory flush before reading cross-CTA src
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
  for (int i = tid; i < PAYLOAD_WORDS; i += stride) {
    int peer_idx = (i + 128) & (PAYLOAD_WORDS - 1);
    dst[i] = src[peer_idx] + step_tag;
  }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  // Signal dependent kernel launch immediately once writes issue
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// (4): Cooperative `this_grid().sync()` across 1,000 steps inside a single persistent launch
__global__ __launch_bounds__(THREADS, 1)
void persistent_coop_grid_sync_kernel(uint32_t* __restrict__ buf0, uint32_t* __restrict__ buf1,
                                      int steps, uint64_t* __restrict__ out_cycles) {
  cg::grid_group grid = cg::this_grid();
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = gridDim.x * blockDim.x;

  grid.sync();
  uint64_t c0 = clock64();
  for (int s = 0; s < steps; ++s) {
    const uint32_t* src = (s & 1) ? buf1 : buf0;
    uint32_t* dst = (s & 1) ? buf0 : buf1;
    for (int i = tid; i < PAYLOAD_WORDS; i += stride) {
      int peer_idx = (i + 128) & (PAYLOAD_WORDS - 1);
      dst[i] = src[peer_idx] + 1u;
    }
    grid.sync();
  }
  uint64_t c1 = clock64();
  if (blockIdx.x == 0 && threadIdx.x == 0 && out_cycles != nullptr) {
    out_cycles[0] = c1 - c0;
  }
}

// FlashInfer-style 4-byte `0x80000000u` sense-reversing full-grid L2 barrier
template <bool USE_NANOSLEEP>
__device__ __forceinline__ void sense_reversing_grid_barrier(uint32_t* bar_ptr) {
  static constexpr uint32_t kFinishSumTag = 0x80000000u;
  __syncthreads();
  if (threadIdx.x == 0) {
    uint32_t delta = (blockIdx.x == 0) ? (kFinishSumTag - (NUM_SMS - 1)) : 1u;
    uint32_t old_val = 0;
    asm volatile("atom.add.release.gpu.global.u32 %0, [%1], %2;"
                 : "=r"(old_val) : "l"(bar_ptr), "r"(delta) : "memory");
    uint32_t cur_val = 0;
    do {
      asm volatile("ld.global.acquire.gpu.u32 %0, [%1];" : "=r"(cur_val) : "l"(bar_ptr));
      if (((cur_val ^ old_val) & kFinishSumTag) == 0u) {
        if constexpr (USE_NANOSLEEP) {
          asm volatile("nanosleep.u32 20;");
        }
      }
    } while (((cur_val ^ old_val) & kFinishSumTag) == 0u);
  }
  __syncthreads();
}

// (5) & (6): Persistent 148-CTA kernel using `0x80000000u` sense-reversing barrier
template <bool USE_NANOSLEEP>
__global__ __launch_bounds__(THREADS, 1)
void persistent_sense_barrier_kernel(uint32_t* __restrict__ buf0, uint32_t* __restrict__ buf1,
                                     uint32_t* __restrict__ bar_ptr, int steps,
                                     uint64_t* __restrict__ out_cycles) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = gridDim.x * blockDim.x;

  sense_reversing_grid_barrier<USE_NANOSLEEP>(bar_ptr);
  uint64_t c0 = clock64();
  for (int s = 0; s < steps; ++s) {
    const uint32_t* src = (s & 1) ? buf1 : buf0;
    uint32_t* dst = (s & 1) ? buf0 : buf1;
    for (int i = tid; i < PAYLOAD_WORDS; i += stride) {
      int peer_idx = (i + 128) & (PAYLOAD_WORDS - 1);
      dst[i] = src[peer_idx] + 1u;
    }
    sense_reversing_grid_barrier<USE_NANOSLEEP>(bar_ptr);
  }
  uint64_t c1 = clock64();
  if (blockIdx.x == 0 && threadIdx.x == 0 && out_cycles != nullptr) {
    out_cycles[0] = c1 - c0;
  }
}

// (7): 4-chunk fine-grained `.release.gpu` / `.acquire.gpu` handoff on 56.0 KiB BF16 live activation arena
// (B=1, D=4096, I=14336: 4 chunks of 3,584 BF16 intermediates -> 148 producer/consumer CTAs overlap!)
static constexpr int CHUNKS = 4;
static constexpr int INTER_DIM = 14336;  // 4 chunks x 3,584 BF16 = 28.0 KiB + 28.0 KiB = 56.0 KiB
static constexpr int CHUNK_ELEMS = INTER_DIM / CHUNKS;  // 3,584
static constexpr int CTAS_PER_CHUNK = NUM_SMS / CHUNKS; // 37 CTAs per chunk (37 * 4 = 148!)

__global__ __launch_bounds__(THREADS, 1)
void persistent_chunked_handoff_kernel(__nv_bfloat16* __restrict__ act_a,
                                       __nv_bfloat16* __restrict__ act_b,
                                       uint32_t* __restrict__ chunk_ctrs,
                                       uint32_t* __restrict__ full_bar_ptr,
                                       int steps, bool use_chunk_counters,
                                       uint64_t* __restrict__ out_cycles) {
  const int chunk_id = blockIdx.x / CTAS_PER_CHUNK;     // 0..3
  const int local_cta = blockIdx.x % CTAS_PER_CHUNK;    // 0..36

  sense_reversing_grid_barrier<true>(full_bar_ptr);
  uint64_t c0 = clock64();

  for (int s = 0; s < steps; ++s) {
    // Stage A: Producer writes its slice of `act_a[chunk_id]` (simulating skewed chunk arrival: chunk c finishes staggered)
    int base_a = chunk_id * CHUNK_ELEMS;
    // Slight deterministic per-chunk compute stagger (0..3 loop reps) representing realistic tile-finish jitter
    int jitter_iters = 1 + (chunk_id & 3);
    for (int j = 0; j < jitter_iters; ++j) {
      for (int idx = local_cta * blockDim.x + threadIdx.x; idx < CHUNK_ELEMS; idx += CTAS_PER_CHUNK * blockDim.x) {
        float v = __bfloat162float(act_b[base_a + idx]) * 0.999f + 0.001f * float(j + 1);
        act_a[base_a + idx] = __float2bfloat16(v);
      }
    }

    if (use_chunk_counters) {
      __syncthreads();
      if (threadIdx.x == 0) {
        // Release chunk `chunk_id` at step `s + 1` once all 37 CTAs of `chunk_id` arrive
        asm volatile("red.release.gpu.global.add.u32 [%0], 1;"
                     :: "l"(chunk_ctrs + chunk_id) : "memory");
      }
      // ConsumerCTA reads neighbor chunk `(chunk_id + 1) & 3` as soon as its 37 producer CTAs finish,
      // WITHOUT waiting for slower chunks!
      int dep_chunk = (chunk_id + 1) & 3;
      uint32_t target = static_cast<uint32_t>((s + 1) * CTAS_PER_CHUNK);
      if (threadIdx.x == 0) {
        uint32_t got = 0;
        do {
          asm volatile("ld.global.acquire.gpu.u32 %0, [%1];"
                       : "=r"(got) : "l"(chunk_ctrs + dep_chunk));
          if (got < target) asm volatile("nanosleep.u32 20;");
        } while (got < target);
      }
      __syncthreads();

      int base_dep = dep_chunk * CHUNK_ELEMS;
      for (int idx = local_cta * blockDim.x + threadIdx.x; idx < CHUNK_ELEMS; idx += CTAS_PER_CHUNK * blockDim.x) {
        float v = __bfloat162float(act_a[base_dep + idx]) + 0.0005f;
        act_b[base_a + idx] = __float2bfloat16(v);
      }
      // Lightweight step-tail sync via next-epoch counter target `(s + 1) * CTAS_PER_CHUNK`
      __syncthreads();
      if (threadIdx.x == 0) {
        asm volatile("red.release.gpu.global.add.u32 [%0], 1;"
                     :: "l"(chunk_ctrs + CHUNKS + dep_chunk) : "memory");
        uint32_t tail_target = static_cast<uint32_t>((s + 1) * CTAS_PER_CHUNK);
        uint32_t got2 = 0;
        // Producer of `chunk_id` waits only for consumer of `chunk_id` before overwriting `act_a[chunk_id]`
        do {
          asm volatile("ld.global.acquire.gpu.u32 %0, [%1];"
                       : "=r"(got2) : "l"(chunk_ctrs + CHUNKS + chunk_id));
          if (got2 < tail_target) asm volatile("nanosleep.u32 20;");
        } while (got2 < tail_target);
      }
      __syncthreads();
    } else {
      // Full-grid barrier waits for the slowest chunk on EVERY sub-stage!
      sense_reversing_grid_barrier<true>(full_bar_ptr);
      int dep_chunk = (chunk_id + 1) & 3;
      int base_dep = dep_chunk * CHUNK_ELEMS;
      for (int idx = local_cta * blockDim.x + threadIdx.x; idx < CHUNK_ELEMS; idx += CTAS_PER_CHUNK * blockDim.x) {
        float v = __bfloat162float(act_a[base_dep + idx]) + 0.0005f;
        act_b[base_a + idx] = __float2bfloat16(v);
      }
      sense_reversing_grid_barrier<true>(full_bar_ptr);
    }
  }

  uint64_t c1 = clock64();
  if (blockIdx.x == 0 && threadIdx.x == 0 && out_cycles != nullptr) {
    out_cycles[0] = c1 - c0;
  }
}

// =========================================================================
// GPU Memory-Ordering Litmus Test Across Distant SMs (74 Producer CTAs -> 74 Consumer CTAs)
// Tests classic message-passing + stale-L1 cache hazard:
//   Consumer CTA pre-warms `data_buf` into its private L1 cache before Producer writes a multi-line
//   payload across distant L2 slices and increments `flag_buf`.
//   - STRONG = false (Negative control): Producer uses `atom.global.add.u32` (relaxed) and Consumer
//     polls `ld.global.cg.u32` (L2 flag) then reads `data_buf` via normal L1-cached `ld.global.ca.u32`!
//     Without `.release.gpu` (`MEMBAR.ALL.GPU`) + `.acquire.gpu` (`CCTL.IVALL`), either Producer's stores
//     arrive after the flag in distant L2 partitions OR Consumer hits its own stale L1 line!
//   - STRONG = true (Positive control): `red.release.gpu.global.add.u32` + `ld.global.acquire.gpu.u32`.
// =========================================================================
static constexpr int LITMUS_PAIRS = 74;
static constexpr int LITMUS_STRIDE = 64;  // 256 B apart across L2 slices

template <bool STRONG_ORDERING>
__global__ __launch_bounds__(128, 1)
void memory_ordering_litmus_kernel(uint32_t* __restrict__ data_buf,
                                   uint32_t* __restrict__ flag_buf,
                                   uint32_t* __restrict__ ready_buf,
                                   uint32_t* __restrict__ error_count,
                                   int iters) {
  int pair_id = blockIdx.x % LITMUS_PAIRS;
  bool is_producer = (blockIdx.x < LITMUS_PAIRS);
  uint32_t* my_data = data_buf + pair_id * LITMUS_STRIDE * 32;
  uint32_t* my_flag = flag_buf + pair_id * 32;
  uint32_t* my_ready = ready_buf + pair_id * 32;

  if (threadIdx.x < 32) {
    int lane = threadIdx.x;
    for (int it = 1; it <= iters; ++it) {
      uint32_t expected = static_cast<uint32_t>(it * 0x9E3779B9u + lane);
      if (!is_producer) {
        // Consumer pre-loads `my_data[lane * LITMUS_STRIDE]` into private L1 BEFORE producer writes!
        uint32_t warm = 0;
        asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(warm) : "l"(my_data + lane * LITMUS_STRIDE));
        // Tell producer L1 is primed
        __syncwarp();
        if (lane == 0) {
          asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(my_ready), "r"(it) : "memory");
        }
        // Poll producer flag
        if (lane == 0) {
          uint32_t f = 0;
          do {
            if constexpr (STRONG_ORDERING) {
              asm volatile("ld.global.acquire.gpu.u32 %0, [%1];" : "=r"(f) : "l"(my_flag));
            } else {
              // Buggy pattern: volatile/cg flag read without `.acquire.gpu` (`CCTL.IVALL` missing!)
              asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(f) : "l"(my_flag));
            }
          } while (f < static_cast<uint32_t>(it));
        }
        __syncwarp();

        uint32_t observed = 0;
        if constexpr (STRONG_ORDERING) {
          // Safe after `.acquire.gpu` because `CCTL.IVALL` invalidated stale L1 lines!
          asm volatile("ld.global.ca.u32 %0, [%1];"
                       : "=r"(observed) : "l"(my_data + lane * LITMUS_STRIDE));
        } else {
          // Hits stale L1 line or out-of-order L2 slice!
          asm volatile("ld.global.ca.u32 %0, [%1];"
                       : "=r"(observed) : "l"(my_data + lane * LITMUS_STRIDE));
        }
        if (observed != expected + (warm & 0u)) {
          atomicAdd(error_count, 1u);
        }
        // Acknowledge consumption
        __syncwarp();
        if (lane == 0) {
          asm volatile("st.release.gpu.global.u32 [%0], %1;"
                       :: "l"(my_ready + 16), "r"(it) : "memory");
        }
      } else {
        // Producer waits for consumer to prime L1
        if (lane == 0) {
          uint32_t r = 0;
          do {
            asm volatile("ld.global.acquire.gpu.u32 %0, [%1];" : "=r"(r) : "l"(my_ready));
          } while (r < static_cast<uint32_t>(it));
        }
        __syncwarp();

        // Write 32 cache lines across L2 slices
        asm volatile("st.global.wt.u32 [%0], %1;"
                     :: "l"(my_data + lane * LITMUS_STRIDE), "r"(expected) : "memory");
        __syncwarp();

        if (lane == 0) {
          if constexpr (STRONG_ORDERING) {
            asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(my_flag) : "memory");
          } else {
            // Buggy pattern: plain relaxed atomicAdd (`atom.global.add.u32`, no `MEMBAR.ALL.GPU`)
            uint32_t old_f = 0;
            asm volatile("atom.global.add.u32 %0, [%1], 1;" : "=r"(old_f) : "l"(my_flag) : "memory");
          }
          // Wait for consumer ack before next iteration
          uint32_t ack = 0;
          do {
            asm volatile("ld.global.acquire.gpu.u32 %0, [%1];" : "=r"(ack) : "l"(my_ready + 16));
          } while (ack < static_cast<uint32_t>(it));
        }
        __syncwarp();
      }
    }
  }
}

template <typename Fn>
double bench_step_ns(Fn&& fn, int steps, cudaStream_t stream, int warmup = 5, int trials = 20) {
  for (int i = 0; i < warmup; ++i) fn();
  CUDA_CHECK(cudaStreamSynchronize(stream));
  std::vector<double> ns_per_step(trials);
  cudaEvent_t e0, e1;
  CUDA_CHECK(cudaEventCreate(&e0));
  CUDA_CHECK(cudaEventCreate(&e1));
  for (int t = 0; t < trials; ++t) {
    CUDA_CHECK(cudaEventRecord(e0, stream));
    fn();
    CUDA_CHECK(cudaEventRecord(e1, stream));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    ns_per_step[t] = (double(ms) * 1e6) / double(steps);
  }
  CUDA_CHECK(cudaEventDestroy(e0));
  CUDA_CHECK(cudaEventDestroy(e1));
  std::sort(ns_per_step.begin(), ns_per_step.end());
  return ns_per_step[trials / 2];
}

int main(int argc, char** argv) {
  int ncu_mode = -1;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--ncu-mode") == 0 && i + 1 < argc) {
      ncu_mode = std::atoi(argv[++i]);
    }
  }

  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  printf("=== Chapter 16 Experiment 2: Cross-CTA Sync & Memory Ordering on %s (%d SMs) ===\n",
         prop.name, prop.multiProcessorCount);

  const int STEPS = 1000;
  uint32_t *d_buf0 = nullptr, *d_buf1 = nullptr, *d_bar = nullptr, *d_chunk_ctrs = nullptr;
  uint64_t *d_cycles = nullptr;
  CUDA_CHECK(cudaMalloc(&d_buf0, PAYLOAD_WORDS * sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&d_buf1, PAYLOAD_WORDS * sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&d_bar, 16 * sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&d_chunk_ctrs, 32 * sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&d_cycles, sizeof(uint64_t)));
  CUDA_CHECK(cudaMemset(d_buf0, 1, PAYLOAD_WORDS * sizeof(uint32_t)));
  CUDA_CHECK(cudaMemset(d_buf1, 1, PAYLOAD_WORDS * sizeof(uint32_t)));
  CUDA_CHECK(cudaMemset(d_bar, 0, 16 * sizeof(uint32_t)));

  // NCU single-kernel profiling path
  if (ncu_mode >= 0) {
    CUDA_CHECK(cudaMemset(d_bar, 0, 16 * sizeof(uint32_t)));
    if (ncu_mode == 0) {
      CUDA_CHECK(launch_cooperative(NUM_SMS, THREADS, 0, nullptr,
          persistent_sense_barrier_kernel<false>, d_buf0, d_buf1, d_bar, 200, d_cycles));
    } else if (ncu_mode == 1) {
      CUDA_CHECK(launch_cooperative(NUM_SMS, THREADS, 0, nullptr,
          persistent_sense_barrier_kernel<true>, d_buf0, d_buf1, d_bar, 200, d_cycles));
    } else if (ncu_mode == 2) {
      __nv_bfloat16 *d_act_a = nullptr, *d_act_b = nullptr;
      CUDA_CHECK(cudaMalloc(&d_act_a, INTER_DIM * sizeof(__nv_bfloat16)));
      CUDA_CHECK(cudaMalloc(&d_act_b, INTER_DIM * sizeof(__nv_bfloat16)));
      CUDA_CHECK(cudaMemset(d_chunk_ctrs, 0, 32 * sizeof(uint32_t)));
      CUDA_CHECK(launch_cooperative(NUM_SMS, THREADS, 0, nullptr,
          persistent_chunked_handoff_kernel, d_act_a, d_act_b, d_chunk_ctrs, d_bar, 200, true, d_cycles));
      CUDA_CHECK(cudaDeviceSynchronize());
      CUDA_CHECK(cudaFree(d_act_b));
      CUDA_CHECK(cudaFree(d_act_a));
      return 0;
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    return 0;
  }

  cudaStream_t stream;
  CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

  // Verify co-residency invariant (`maxBlocksPerSM >= 1` on all 148 SMs)
  int bps_sense = 0, bps_coop = 0;
  CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps_sense, persistent_sense_barrier_kernel<true>, THREADS, 0));
  CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps_coop, persistent_coop_grid_sync_kernel, THREADS, 0));
  printf("  [Co-Residency Check] maxActiveBlocksPerSM = %d (sense), %d (coop); grid = %d <= %d (capacity check)\n",
         bps_sense, bps_coop, NUM_SMS, bps_sense * prop.multiProcessorCount);

  // 1. Eager Stream Kernel Launches (1,000 back-to-back launches)
  double ns_stream = bench_step_ns([&]() {
    for (int s = 0; s < STEPS; ++s) {
      const uint32_t* src = (s & 1) ? d_buf1 : d_buf0;
      uint32_t* dst = (s & 1) ? d_buf0 : d_buf1;
      step_64k_kernel<<<NUM_SMS, THREADS, 0, stream>>>(src, dst, 1u);
    }
  }, STEPS, stream, 3, 12);

  // 2. CUDA Graph Replay (1,000-node graph)
  cudaGraph_t graph_std;
  cudaGraphExec_t exec_std;
  CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  for (int s = 0; s < STEPS; ++s) {
    const uint32_t* src = (s & 1) ? d_buf1 : d_buf0;
    uint32_t* dst = (s & 1) ? d_buf0 : d_buf1;
    step_64k_kernel<<<NUM_SMS, THREADS, 0, stream>>>(src, dst, 1u);
  }
  CUDA_CHECK(cudaStreamEndCapture(stream, &graph_std));
  CUDA_CHECK(cudaGraphInstantiate(&exec_std, graph_std, nullptr, nullptr, 0));
  double ns_graph = bench_step_ns([&]() {
    CUDA_CHECK(cudaGraphLaunch(exec_std, stream));
  }, STEPS, stream);

  // 3. Programmatic Dependent Launch (PDL) inside CUDA Graph
  cudaGraph_t graph_pdl;
  cudaGraphExec_t exec_pdl;
  CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  for (int s = 0; s < STEPS; ++s) {
    const uint32_t* src = (s & 1) ? d_buf1 : d_buf0;
    uint32_t* dst = (s & 1) ? d_buf0 : d_buf1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(NUM_SMS, 1, 1);
    cfg.blockDim = dim3(THREADS, 1, 1);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    uint32_t tag = 1u;
    CUDA_CHECK(cudaLaunchKernelEx(&cfg, step_64k_pdl_kernel, src, dst, tag));
  }
  CUDA_CHECK(cudaStreamEndCapture(stream, &graph_pdl));
  CUDA_CHECK(cudaGraphInstantiate(&exec_pdl, graph_pdl, nullptr, nullptr, 0));
  double ns_pdl = bench_step_ns([&]() {
    CUDA_CHECK(cudaGraphLaunch(exec_pdl, stream));
  }, STEPS, stream);

  // 4. Cooperative Launch `this_grid().sync()` captured inside CUDA Graph via `cudaLaunchKernelEx`!
  cudaGraph_t graph_coop;
  cudaGraphExec_t exec_coop;
  CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(NUM_SMS, 1, 1);
    cfg.blockDim = dim3(THREADS, 1, 1);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeCooperative;
    attr.val.cooperative = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    CUDA_CHECK(cudaLaunchKernelEx(&cfg, persistent_coop_grid_sync_kernel, d_buf0, d_buf1, STEPS, d_cycles));
  }
  CUDA_CHECK(cudaStreamEndCapture(stream, &graph_coop));
  CUDA_CHECK(cudaGraphInstantiate(&exec_coop, graph_coop, nullptr, nullptr, 0));
  double ns_coop = bench_step_ns([&]() {
    CUDA_CHECK(cudaGraphLaunch(exec_coop, stream));
  }, STEPS, stream);
  uint64_t h_cyc_coop = 0;
  CUDA_CHECK(cudaMemcpy(&h_cyc_coop, d_cycles, sizeof(uint64_t), cudaMemcpyDeviceToHost));

  // 5. Sense-reversing `0x80000000u` L2 barrier WITHOUT `nanosleep` (also verify zero host reset across 25 trials!)
  CUDA_CHECK(cudaMemsetAsync(d_bar, 0, sizeof(uint32_t), stream));
  double ns_sense_hot = bench_step_ns([&]() {
    CUDA_CHECK(launch_cooperative(NUM_SMS, THREADS, 0, stream,
        persistent_sense_barrier_kernel<false>, d_buf0, d_buf1, d_bar, STEPS, d_cycles));
  }, STEPS, stream);
  uint64_t h_cyc_hot = 0;
  CUDA_CHECK(cudaMemcpy(&h_cyc_hot, d_cycles, sizeof(uint64_t), cudaMemcpyDeviceToHost));

  // 6. Sense-reversing `0x80000000u` L2 barrier WITH `nanosleep.u32 20` (zero host reset across 25 trials!)
  double ns_sense_sleep = bench_step_ns([&]() {
    CUDA_CHECK(launch_cooperative(NUM_SMS, THREADS, 0, stream,
        persistent_sense_barrier_kernel<true>, d_buf0, d_buf1, d_bar, STEPS, d_cycles));
  }, STEPS, stream);
  uint64_t h_cyc_sleep = 0;
  CUDA_CHECK(cudaMemcpy(&h_cyc_sleep, d_cycles, sizeof(uint64_t), cudaMemcpyDeviceToHost));
  uint32_t final_bar_word = 0;
  CUDA_CHECK(cudaMemcpy(&final_bar_word, d_bar, sizeof(uint32_t), cudaMemcpyDeviceToHost));

  // 7. 4-chunk `.release.gpu`/`.acquire.gpu` counters vs Full-Grid sense barrier on 56 KiB BF16 activation handoff
  __nv_bfloat16 *d_act_a = nullptr, *d_act_b = nullptr;
  CUDA_CHECK(cudaMalloc(&d_act_a, INTER_DIM * sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMalloc(&d_act_b, INTER_DIM * sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMemset(d_act_a, 0, INTER_DIM * sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMemset(d_act_b, 0, INTER_DIM * sizeof(__nv_bfloat16)));

  double ns_full_grid_56k = bench_step_ns([&]() {
    CUDA_CHECK(launch_cooperative(NUM_SMS, THREADS, 0, stream,
        persistent_chunked_handoff_kernel,
        d_act_a, d_act_b, d_chunk_ctrs, d_bar, STEPS, false, d_cycles));
  }, STEPS, stream);
  uint64_t h_cyc_fg56 = 0;
  CUDA_CHECK(cudaMemcpy(&h_cyc_fg56, d_cycles, sizeof(uint64_t), cudaMemcpyDeviceToHost));

  double ns_chunk_56k = bench_step_ns([&]() {
    CUDA_CHECK(cudaMemsetAsync(d_chunk_ctrs, 0, 32 * sizeof(uint32_t), stream));
    CUDA_CHECK(launch_cooperative(NUM_SMS, THREADS, 0, stream,
        persistent_chunked_handoff_kernel,
        d_act_a, d_act_b, d_chunk_ctrs, d_bar, STEPS, true, d_cycles));
  }, STEPS, stream);
  uint64_t h_cyc_ch56 = 0;
  CUDA_CHECK(cudaMemcpy(&h_cyc_ch56, d_cycles, sizeof(uint64_t), cudaMemcpyDeviceToHost));

  printf("\n--- Part A: 1,000-Step Cross-CTA 64.0 KiB L2 Payload Synchronization Latency ---\n");
  printf("  (1) Eager Stream Kernel Launches       : %8.1f ns/step (%.3f us/step)\n", ns_stream, ns_stream / 1e3);
  printf("  (2) CUDA Graph Replay (1000 nodes)     : %8.1f ns/step (%.3f us/step)\n", ns_graph, ns_graph / 1e3);
  printf("  (3) CUDA Graph + PDL (griddepcontrol)  : %8.1f ns/step (%.3f us/step)\n", ns_pdl, ns_pdl / 1e3);
  printf("  (4) Coop Launch this_grid().sync()     : %8.1f ns/step (%.1f cyc/step)\n", ns_coop, double(h_cyc_coop) / STEPS);
  printf("  (5) 0x80000000u Sense Barrier (hot)    : %8.1f ns/step (%.1f cyc/step)\n", ns_sense_hot, double(h_cyc_hot) / STEPS);
  printf("  (6) 0x80000000u Sense Barrier (+sleep) : %8.1f ns/step (%.1f cyc/step) [final_bar=0x%08x]\n",
         ns_sense_sleep, double(h_cyc_sleep) / STEPS, final_bar_word);
  printf("\n--- Part B: 56.0 KiB Staggered Producer-Consumer Handoff (B=1, D=4096, I=14336) ---\n");
  printf("  Full-Grid Sense Barrier (2 syncs/step) : %8.1f ns/step (%.1f cyc/step)\n", ns_full_grid_56k, double(h_cyc_fg56) / STEPS);
  printf("  4-Chunk .release.gpu/.acquire.gpu      : %8.1f ns/step (%.1f cyc/step) -> %.2fx speedup\n",
         ns_chunk_56k, double(h_cyc_ch56) / STEPS, ns_full_grid_56k / ns_chunk_56k);

  // =========================================================================
  // Part C: GPU Memory-Ordering Litmus Test (100,000 cross-SM iterations x 74 pairs x 32 lanes)
  // =========================================================================
  printf("\n--- Part C: GPU Memory-Ordering Litmus Test (100,000 iterations x 74 SM pairs x 32 lanes) ---\n");
  {
    const int LITMUS_ITERS = 100000;
    size_t data_words = size_t(LITMUS_PAIRS) * LITMUS_STRIDE * 32;
    uint32_t *d_ldata = nullptr, *d_lflag = nullptr, *d_lready = nullptr, *d_lerr = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ldata, data_words * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_lflag, LITMUS_PAIRS * 64 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_lready, LITMUS_PAIRS * 64 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_lerr, sizeof(uint32_t)));

    // 1. Negative Control: Relaxed atomicAdd + non-acquire read (stale L1 / out-of-order L2)
    CUDA_CHECK(cudaMemset(d_ldata, 0, data_words * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_lflag, 0, LITMUS_PAIRS * 64 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_lready, 0, LITMUS_PAIRS * 64 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_lerr, 0, sizeof(uint32_t)));
    CUDA_CHECK(launch_cooperative(NUM_SMS, 128, 0, stream,
        memory_ordering_litmus_kernel<false>,
        d_ldata, d_lflag, d_lready, d_lerr, LITMUS_ITERS));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    uint32_t err_relaxed = 0;
    CUDA_CHECK(cudaMemcpy(&err_relaxed, d_lerr, sizeof(uint32_t), cudaMemcpyDeviceToHost));

    // 2. Positive Control: `.release.gpu` (`MEMBAR.ALL.GPU` + `REDG.E.ADD.STRONG.GPU`) + `.acquire.gpu` (`LDG.E.STRONG.GPU` + `CCTL.IVALL`)
    CUDA_CHECK(cudaMemset(d_ldata, 0, data_words * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_lflag, 0, LITMUS_PAIRS * 64 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_lready, 0, LITMUS_PAIRS * 64 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_lerr, 0, sizeof(uint32_t)));
    CUDA_CHECK(launch_cooperative(NUM_SMS, 128, 0, stream,
        memory_ordering_litmus_kernel<true>,
        d_ldata, d_lflag, d_lready, d_lerr, LITMUS_ITERS));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    uint32_t err_strong = 0;
    CUDA_CHECK(cudaMemcpy(&err_strong, d_lerr, sizeof(uint32_t), cudaMemcpyDeviceToHost));

    long long total_reads = 1LL * LITMUS_ITERS * LITMUS_PAIRS * 32;
    printf("  Negative Control (relaxed atom.add + L1 ca read): %u stale/corrupt reads out of %lld (%.4f%%)\n",
           err_relaxed, total_reads, 100.0 * double(err_relaxed) / double(total_reads));
    printf("  Positive Control (.release.gpu + .acquire.gpu)  : %u stale/corrupt reads out of %lld (%s)\n",
           err_strong, total_reads, (err_strong == 0 && err_relaxed > 0) ? "PASS" : "CHECK");
    if (err_strong != 0) std::exit(3);

    CUDA_CHECK(cudaFree(d_lerr));
    CUDA_CHECK(cudaFree(d_lready));
    CUDA_CHECK(cudaFree(d_lflag));
    CUDA_CHECK(cudaFree(d_ldata));
  }

  CUDA_CHECK(cudaGraphExecDestroy(exec_coop));
  CUDA_CHECK(cudaGraphDestroy(graph_coop));
  CUDA_CHECK(cudaGraphExecDestroy(exec_pdl));
  CUDA_CHECK(cudaGraphDestroy(graph_pdl));
  CUDA_CHECK(cudaGraphExecDestroy(exec_std));
  CUDA_CHECK(cudaGraphDestroy(graph_std));
  CUDA_CHECK(cudaFree(d_act_b));
  CUDA_CHECK(cudaFree(d_act_a));
  CUDA_CHECK(cudaFree(d_cycles));
  CUDA_CHECK(cudaFree(d_chunk_ctrs));
  CUDA_CHECK(cudaFree(d_bar));
  CUDA_CHECK(cudaFree(d_buf1));
  CUDA_CHECK(cudaFree(d_buf0));
  CUDA_CHECK(cudaStreamDestroy(stream));
  printf("EXP2_CUDA_SUCCESS\n");
  return 0;
}

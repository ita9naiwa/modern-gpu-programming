// =============================================================================
// ch12_sm_contention_b300.cu -- Chapter 12 B300 SM Contention & Copy Engine Lab
//
// [Goal] Directly measure on 1 NVIDIA B300 GPU (sm_103a, 148 SMs) how much:
//   (a) 0-SM hardware Copy Engine (CE) bidirectional H2D + D2H transfers, vs
//   (b) High-priority SM-occupying communication/reduction kernels
//       (K in {8, 16, 24, 32} SMs, mimicking NCCL NVLink/IB channel CTAs)
//   slow down concurrent BF16 Tensor Core GEMMs (4096^3 and 8192^3).
//
// [Design]
//   1. Stream priorities matching production distributed runtimes:
//      - s_comm at highest_prio (like NCCL communication streams)
//      - s_gemm at lowest_prio  (compute stream bound via cublasSetStream)
//   2. Standalone baseline: cublasGemmEx (CUDA_R_16BF, CUBLAS_COMPUTE_32F),
//      20 back-to-back GEMMs per trial x 5 trials at M=N=K=4096 and 8192.
//   3. Case A -- Hardware Copy Engine Overlap (0 SMs):
//      Continuous pinned 512 MiB H2D + 512 MiB D2H cudaMemcpyAsync on two
//      dedicated non-blocking copy streams spanning the entire 20-GEMM window.
//   4. Case B -- Persistent SM-Stealing Ring-Reduction Kernels (K in {8,16,24,32}):
//      K persistent CTAs (512 threads/CTA, >50% SM dynamic shared memory reserved
//      to enforce 1 CTA/SM -> K distinct %smid values) launched on s_comm BEFORE
//      s_gemm starts its 20 GEMMs, terminated immediately after the 20th GEMM via
//      a 1-thread release-store stop_flag<<<1,1,0,s_gemm>>> kernel:
//        (i)  SM-only contention: register FMA + SMEM ring spin (~0 HBM/L2 traffic),
//             isolating pure SM wave/occupancy stealing vs (148 - K)/148.
//        (ii) SM + L2/HBM traffic contention: float4 streaming read + reduce +
//             write across 128 MiB HBM ring buffers (384 MiB total working set > L2),
//             mimicking NCCL Ring AllReduce / ReduceScatter channels.
//
// [Build]
//   # CUDA toolkit / NGC container:
//   nvcc -O3 -std=c++17 -arch=sm_103a labs/ch12_sm_contention_b300.cu -lcublas -o ch12_sm_contention_b300
//   # Or pip wheel nvidia-cu13 (where libcublas.so.13 has no unversioned symlink):
//   nvcc -O3 -std=c++17 -arch=sm_103a -I$CU13/include labs/ch12_sm_contention_b300.cu -L$CU13/lib -l:libcublas.so.13 -o ch12_sm_contention_b300
//
// [Run]
//   ./ch12_sm_contention_b300
// =============================================================================

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#define CUDA_CK(call)                                                          \
  do {                                                                         \
    cudaError_t err__ = (call);                                                \
    if (err__ != cudaSuccess) {                                                \
      fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err__),   \
              __FILE__, __LINE__);                                             \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

#define CUBLAS_CK(call)                                                        \
  do {                                                                         \
    cublasStatus_t st__ = (call);                                              \
    if (st__ != CUBLAS_STATUS_SUCCESS) {                                       \
      fprintf(stderr, "cuBLAS error %d at %s:%d\n", static_cast<int>(st__),    \
              __FILE__, __LINE__);                                             \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

// -----------------------------------------------------------------------------
// Device helpers: GPU-scoped acquire/release & hardware %smid / %globaltimer
// -----------------------------------------------------------------------------
__device__ __forceinline__ int ld_acquire_gpu(const int* ptr) {
  int val;
  asm volatile("ld.global.acquire.gpu.b32 %0, [%1];" : "=r"(val) : "l"(ptr));
  return val;
}

__device__ __forceinline__ void st_release_gpu(int* ptr, int val) {
  asm volatile("st.global.release.gpu.b32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ uint32_t get_smid() {
  uint32_t smid;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
  return smid;
}

__device__ __forceinline__ uint64_t get_globaltimer_ns() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

// -----------------------------------------------------------------------------
// Handshake kernels on s_gemm:
//   - wait_comm_ready_kernel: ensures all K persistent s_comm CTAs are live on
//     their SMs before timed GEMM #1 begins.
//   - stop_flag_kernel: signals s_comm CTAs to exit immediately after GEMM #20.
// -----------------------------------------------------------------------------
__global__ void wait_comm_ready_kernel(const int* __restrict__ ready_count,
                                       int target_k,
                                       int* __restrict__ timeout_flag) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    const uint64_t t0 = get_globaltimer_ns();
    constexpr uint64_t TIMEOUT_NS = 10000000000ULL; // 10 s safety watchdog
    while (ld_acquire_gpu(ready_count) < target_k) {
      if (get_globaltimer_ns() - t0 > TIMEOUT_NS) {
        st_release_gpu(timeout_flag, 1);
        break;
      }
    }
  }
}

__global__ void stop_flag_kernel(int* __restrict__ stop_flag) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    st_release_gpu(stop_flag, 1);
  }
}

// -----------------------------------------------------------------------------
// Persistent communication / ring-reduction kernel on high-priority s_comm:
//   MODE == 0: SM-only contention (register FMA + SMEM ring spin, ~0 HBM/L2)
//   MODE == 1: SM + L2/HBM contention (float4 streaming read + reduce + write
//              across 128 MiB HBM ring buffers: dst[i] = src0[i] + a * src1[i])
// Dynamic SMEM is sized > 50% of sharedMemPerMultiprocessor at launch so the
// hardware block scheduler strictly places at most 1 CTA per SM.
// -----------------------------------------------------------------------------
template <int MODE>
__global__ __launch_bounds__(512, 1) void persistent_comm_kernel(
    const float4* __restrict__ ring_src0,
    const float4* __restrict__ ring_src1,
    float4* __restrict__ ring_dst,
    size_t ring_num_vec4, // 128 MiB / 16 B = 8,388,608 float4 elements
    int* __restrict__ ready_count,
    const int* __restrict__ stop_flag,
    int* __restrict__ timeout_flag,
    uint32_t* __restrict__ smid_out,
    uint64_t* __restrict__ bytes_processed_out,
    float* __restrict__ sink_out) {
  extern __shared__ float smem_raw[];
  __shared__ int s_stop;

  const int tid = threadIdx.x;
  const int cta = blockIdx.x;
  const int num_ctas = gridDim.x;

  if (tid < 512) {
    smem_raw[tid] = 1.0001f * static_cast<float>(tid + 1);
  }
  if (tid == 0) {
    s_stop = 0;
    smid_out[cta] = get_smid();
    __threadfence();
    atomicAdd(ready_count, 1);
  }
  __syncthreads();

  const uint64_t t0 = get_globaltimer_ns();
  constexpr uint64_t TIMEOUT_NS = 15000000000ULL; // 15 s safety watchdog

  float acc0 = 0.1f + 0.001f * static_cast<float>(tid);
  float acc1 = 0.2f + 0.001f * static_cast<float>(cta);
  size_t cursor = static_cast<size_t>(cta) * 512ULL + static_cast<size_t>(tid);
  const size_t stride = static_cast<size_t>(num_ctas) * 512ULL;
  const size_t mask = ring_num_vec4 - 1ULL; // ring_num_vec4 is a power of two
  uint64_t vec4_iters = 0;

  while (true) {
    if constexpr (MODE == 0) {
      // SM-only contention: pure SMEM + register FMA ring spin (~0 HBM/L2 traffic)
      #pragma unroll 8
      for (int step = 0; step < 64; ++step) {
        int peer = (tid + step * 17) & 511;
        float v = smem_raw[peer];
        acc0 = fmaf(acc0, 0.99993f, v * 0.0001f);
        acc1 = fmaf(acc1, 0.99991f, acc0 * 0.0001f);
        smem_raw[tid] = acc0 + acc1;
      }
    } else {
      // SM + L2/HBM traffic contention: stream & reduce float4 packets across
      // 128 MiB ring buffers (src0 + src1 -> dst = 48 B HBM traffic per float4)
      #pragma unroll 4
      for (int step = 0; step < 16; ++step) {
        size_t idx = (cursor + static_cast<size_t>(step) * stride) & mask;
        float4 a = ring_src0[idx];
        float4 b = ring_src1[idx];
        float4 c;
        c.x = a.x + 0.5f * b.x;
        c.y = a.y + 0.5f * b.y;
        c.z = a.z + 0.5f * b.z;
        c.w = a.w + 0.5f * b.w;
        ring_dst[idx] = c;
        acc0 += c.x * 1e-6f;
        acc1 += c.y * 1e-6f;
      }
      cursor = (cursor + 16ULL * stride) & mask;
      vec4_iters += 16ULL;
    }

    if (tid == 0) {
      if (ld_acquire_gpu(stop_flag) != 0) {
        s_stop = 1;
      } else if (get_globaltimer_ns() - t0 > TIMEOUT_NS) {
        st_release_gpu(timeout_flag, 1);
        s_stop = 1;
      }
    }
    __syncthreads();
    if (s_stop != 0) {
      break;
    }
  }

  // Prevent compiler dead-code elimination without perturbing timing
  if (tid == 0) {
    if ((acc0 + acc1) == -12345678.0f) {
      sink_out[cta] = acc0 + acc1;
    }
    if constexpr (MODE == 1) {
      // Each of the 512 threads read 2 float4s (32 B) and wrote 1 float4 (16 B) = 48 B/iter
      bytes_processed_out[cta] = vec4_iters * 512ULL * 48ULL;
    } else {
      bytes_processed_out[cta] = 0ULL;
    }
  }
}

// -----------------------------------------------------------------------------
// Sampled FP32 dot-product reference for TN cublasGemmEx verification:
//   We configure cublasGemmEx with CUBLAS_OP_T on B [N, K] (lda=K) and
//   CUBLAS_OP_N on A [M, K] (ldb=K) writing C [M, N] row-major (ldc=N), so:
//     C[row, col] = sum_{k=0}^{K-1} A[row * K + k] * B[col * K + k].
// -----------------------------------------------------------------------------
__global__ void gemm_spotcheck_ref_kernel(const __nv_bfloat16* __restrict__ A,
                                          const __nv_bfloat16* __restrict__ B,
                                          const __nv_bfloat16* __restrict__ C,
                                          int M, int N, int K_dim,
                                          int num_samples,
                                          float* __restrict__ abs_errs) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= num_samples) return;

  // Deterministic quasi-uniform coverage of corners, edges, and interior
  uint64_t h = static_cast<uint64_t>(idx) * 2654435761ULL + 17ULL;
  int row = (idx == 0) ? 0 : (idx == 1) ? (M - 1) : static_cast<int>((h >> 8) % M);
  int col = (idx == 0) ? 0 : (idx == 1) ? (N - 1) : static_cast<int>((h * 11400714819323198485ULL >> 32) % N);

  float acc = 0.0f;
  const size_t a_base = static_cast<size_t>(row) * K_dim;
  const size_t b_base = static_cast<size_t>(col) * K_dim;
  for (int k = 0; k < K_dim; ++k) {
    acc += __bfloat162float(A[a_base + k]) * __bfloat162float(B[b_base + k]);
  }
  float got = __bfloat162float(C[static_cast<size_t>(row) * N + col]);
  abs_errs[idx] = fabsf(got - acc);
}

__global__ void max_abs_diff_bf16_kernel(const __nv_bfloat16* __restrict__ X,
                                         const __nv_bfloat16* __restrict__ Y,
                                         size_t n,
                                         float* __restrict__ block_max) {
  __shared__ float s_max[256];
  float local_max = 0.0f;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    float d = fabsf(__bfloat162float(X[i]) - __bfloat162float(Y[i]));
    if (d > local_max) local_max = d;
  }
  s_max[threadIdx.x] = local_max;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      if (s_max[threadIdx.x + stride] > s_max[threadIdx.x]) {
        s_max[threadIdx.x] = s_max[threadIdx.x + stride];
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    block_max[blockIdx.x] = s_max[0];
  }
}

__global__ void init_bf16_kernel(__nv_bfloat16* __restrict__ out, size_t n, uint32_t seed) {
  size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    uint32_t x = static_cast<uint32_t>(i) * 1664525u + seed;
    x ^= x >> 15;
    x *= 2246822519u;
    float val = (static_cast<float>(x & 0xFFFFu) / 65536.0f - 0.5f) * 0.25f;
    out[i] = __float2bfloat16(val);
  }
}

__global__ void init_ring_vec4_kernel(float4* __restrict__ buf, size_t n_vec4, float scale) {
  size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n_vec4) {
    float v = scale * static_cast<float>((i & 1023ULL) + 1ULL) * 1e-3f;
    buf[i] = make_float4(v, -v, 0.5f * v, 0.25f * v);
  }
}

// -----------------------------------------------------------------------------
// Host statistics helpers
// -----------------------------------------------------------------------------
struct Stats {
  double med;
  double min_v;
  double max_v;
};

static Stats compute_stats(std::vector<double> vals) {
  std::sort(vals.begin(), vals.end());
  return Stats{vals[vals.size() / 2], vals.front(), vals.back()};
}

static int count_distinct_smids(const std::vector<uint32_t>& smids) {
  std::vector<uint32_t> sorted = smids;
  std::sort(sorted.begin(), sorted.end());
  sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
  return static_cast<int>(sorted.size());
}

static float device_max_bf16_diff(const __nv_bfloat16* dX,
                                  const __nv_bfloat16* dY,
                                  size_t n,
                                  float* d_scratch,
                                  cudaStream_t stream) {
  constexpr int BLOCKS = 256;
  max_abs_diff_bf16_kernel<<<BLOCKS, 256, 0, stream>>>(dX, dY, n, d_scratch);
  std::vector<float> h_max(BLOCKS, 0.0f);
  CUDA_CK(cudaMemcpyAsync(h_max.data(), d_scratch, BLOCKS * sizeof(float),
                          cudaMemcpyDeviceToHost, stream));
  CUDA_CK(cudaStreamSynchronize(stream));
  float m = 0.0f;
  for (float v : h_max) {
    if (v > m) m = v;
  }
  return m;
}

static void launch_gemm_batch(cublasHandle_t handle,
                              int M, int N, int K_dim,
                              const __nv_bfloat16* d_A,
                              const __nv_bfloat16* d_B,
                              __nv_bfloat16* d_C,
                              int num_gemms) {
  const float alpha = 1.0f;
  const float beta = 0.0f;
  for (int i = 0; i < num_gemms; ++i) {
    // Row-major C [M, N] = A [M, K] * B^T [K, N] maps to column-major:
    //   C_col [N, M] = B_col^T [N, K] * A_col [K, M]
    CUBLAS_CK(cublasGemmEx(handle,
                           CUBLAS_OP_T, CUBLAS_OP_N,
                           N, M, K_dim,
                           &alpha,
                           d_B, CUDA_R_16BF, K_dim,
                           d_A, CUDA_R_16BF, K_dim,
                           &beta,
                           d_C, CUDA_R_16BF, N,
                           CUBLAS_COMPUTE_32F,
                           CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  }
}

int main(int argc, char** argv) {
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
      printf("Usage: %s\n", argv[0]);
      printf("Measures B300 BF16 Tensor Core GEMM (4096^3, 8192^3) slowdown under:\n");
      printf("  - Case A: 0-SM hardware Copy Engine 512 MiB H2D + D2H overlap\n");
      printf("  - Case B: High-priority persistent ring kernels on K in {8,16,24,32} SMs\n");
      printf("            (Mode i: SM-only spin; Mode ii: SM + 128 MiB HBM/L2 ring reduction)\n");
      return 0;
    }
  }

  // Ensure multi-stream hardware queues are never collapsed to 1 by inherited SLURM env
  setenv("CUDA_DEVICE_MAX_CONNECTIONS", "32", 1);

  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count == 0) {
    printf("No CUDA GPU detected on this host -- skipping execution.\n");
    return 0;
  }
  CUDA_CK(cudaSetDevice(0));

  cudaDeviceProp prop{};
  CUDA_CK(cudaGetDeviceProperties(&prop, 0));
  int driver_ver = 0, runtime_ver = 0;
  CUDA_CK(cudaDriverGetVersion(&driver_ver));
  CUDA_CK(cudaRuntimeGetVersion(&runtime_ver));

  int lowest_prio = 0, highest_prio = 0;
  CUDA_CK(cudaDeviceGetStreamPriorityRange(&lowest_prio, &highest_prio));

  printf("====================================================================================================\n");
  printf("Chapter 12 B300 SM Contention & Copy Engine Overlap Ground Truth\n");
  printf("  GPU             : %s (cc %d.%d, %d SMs, L2 %.1f MiB, SMEM/SM %.1f KiB)\n",
         prop.name, prop.major, prop.minor, prop.multiProcessorCount,
         prop.l2CacheSize / (1024.0 * 1024.0),
         prop.sharedMemPerMultiprocessor / 1024.0);
  printf("  CUDA Driver/RT  : %d.%d / %d.%d | Stream priority range: [lowest=%d, highest=%d]\n",
         driver_ver / 1000, (driver_ver % 100) / 10,
         runtime_ver / 1000, (runtime_ver % 100) / 10,
         lowest_prio, highest_prio);
  printf("  Command         : ./ch12_sm_contention_b300\n");
  printf("====================================================================================================\n");

  // Configure dynamic SMEM > 50% of SM capacity so hardware enforces strictly 1 CTA per SM
  size_t dyn_smem_bytes = (prop.sharedMemPerMultiprocessor / 2) + 4096;
  if (dyn_smem_bytes > static_cast<size_t>(prop.sharedMemPerBlockOptin)) {
    dyn_smem_bytes = static_cast<size_t>(prop.sharedMemPerBlockOptin);
  }
  CUDA_CK(cudaFuncSetAttribute(persistent_comm_kernel<0>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               static_cast<int>(dyn_smem_bytes)));
  CUDA_CK(cudaFuncSetAttribute(persistent_comm_kernel<1>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               static_cast<int>(dyn_smem_bytes)));
  printf("  Persistent comm CTA config: 512 threads/CTA, %.1f KiB dynamic SMEM/CTA -> 1 CTA/SM enforced\n\n",
         dyn_smem_bytes / 1024.0);

  // Create priority streams + Copy Engine streams
  cudaStream_t s_comm, s_gemm, s_h2d, s_d2h;
  CUDA_CK(cudaStreamCreateWithPriority(&s_comm, cudaStreamNonBlocking, highest_prio));
  CUDA_CK(cudaStreamCreateWithPriority(&s_gemm, cudaStreamNonBlocking, lowest_prio));
  CUDA_CK(cudaStreamCreateWithFlags(&s_h2d, cudaStreamNonBlocking));
  CUDA_CK(cudaStreamCreateWithFlags(&s_d2h, cudaStreamNonBlocking));

  cublasHandle_t handle;
  CUBLAS_CK(cublasCreate(&handle));
  CUBLAS_CK(cublasSetStream(handle, s_gemm));
  void* d_cublas_ws = nullptr;
  constexpr size_t CUBLAS_WS_BYTES = 64ULL * 1024ULL * 1024ULL; // 64 MiB workspace
  CUDA_CK(cudaMalloc(&d_cublas_ws, CUBLAS_WS_BYTES));
  CUBLAS_CK(cublasSetWorkspace(handle, d_cublas_ws, CUBLAS_WS_BYTES));

  // Allocate max GEMM buffers once (8192 x 8192 BF16 = 128 MiB per matrix)
  constexpr int MAX_DIM = 8192;
  const size_t max_elems = static_cast<size_t>(MAX_DIM) * MAX_DIM;
  __nv_bfloat16 *d_A = nullptr, *d_B = nullptr, *d_C = nullptr, *d_C_ref = nullptr;
  CUDA_CK(cudaMalloc(&d_A, max_elems * sizeof(__nv_bfloat16)));
  CUDA_CK(cudaMalloc(&d_B, max_elems * sizeof(__nv_bfloat16)));
  CUDA_CK(cudaMalloc(&d_C, max_elems * sizeof(__nv_bfloat16)));
  CUDA_CK(cudaMalloc(&d_C_ref, max_elems * sizeof(__nv_bfloat16)));

  init_bf16_kernel<<<static_cast<int>((max_elems + 255) / 256), 256, 0, s_gemm>>>(d_A, max_elems, 1337u);
  init_bf16_kernel<<<static_cast<int>((max_elems + 255) / 256), 256, 0, s_gemm>>>(d_B, max_elems, 7331u);
  CUDA_CK(cudaStreamSynchronize(s_gemm));

  // Allocate 512 MiB pinned host + device buffers for Case A (Hardware Copy Engine)
  constexpr size_t COPY_BYTES = 512ULL * 1024ULL * 1024ULL; // 512 MiB
  uint8_t *h_pinned_h2d = nullptr, *h_pinned_d2h = nullptr;
  uint8_t *d_copy_h2d = nullptr, *d_copy_d2h = nullptr;
  CUDA_CK(cudaMallocHost(&h_pinned_h2d, COPY_BYTES));
  CUDA_CK(cudaMallocHost(&h_pinned_d2h, COPY_BYTES));
  CUDA_CK(cudaMalloc(&d_copy_h2d, COPY_BYTES));
  CUDA_CK(cudaMalloc(&d_copy_d2h, COPY_BYTES));
  std::memset(h_pinned_h2d, 0xA5, COPY_BYTES);
  std::memset(h_pinned_d2h, 0x00, COPY_BYTES);
  CUDA_CK(cudaMemset(d_copy_d2h, 0x5A, COPY_BYTES));

  // Allocate 128 MiB HBM ring buffers (src0, src1, dst = 384 MiB > L2 cache) for Case B Mode (ii)
  constexpr size_t RING_BYTES = 128ULL * 1024ULL * 1024ULL; // 128 MiB per ring buffer
  constexpr size_t RING_VEC4 = RING_BYTES / sizeof(float4); // 8,388,608 float4 packets
  float4 *d_ring_src0 = nullptr, *d_ring_src1 = nullptr, *d_ring_dst = nullptr;
  CUDA_CK(cudaMalloc(&d_ring_src0, RING_BYTES));
  CUDA_CK(cudaMalloc(&d_ring_src1, RING_BYTES));
  CUDA_CK(cudaMalloc(&d_ring_dst, RING_BYTES));
  init_ring_vec4_kernel<<<static_cast<int>((RING_VEC4 + 255) / 256), 256, 0, s_comm>>>(d_ring_src0, RING_VEC4, 1.0f);
  init_ring_vec4_kernel<<<static_cast<int>((RING_VEC4 + 255) / 256), 256, 0, s_comm>>>(d_ring_src1, RING_VEC4, 2.0f);
  CUDA_CK(cudaMemsetAsync(d_ring_dst, 0, RING_BYTES, s_comm));
  CUDA_CK(cudaStreamSynchronize(s_comm));

  // Handshake & telemetry buffers
  constexpr int MAX_K_SMS = 64;
  int *d_ready_count = nullptr, *d_stop_flag = nullptr, *d_timeout_flag = nullptr;
  uint32_t* d_smids = nullptr;
  uint64_t* d_bytes_proc = nullptr;
  float *d_sink = nullptr, *d_err_scratch = nullptr;
  CUDA_CK(cudaMalloc(&d_ready_count, sizeof(int)));
  CUDA_CK(cudaMalloc(&d_stop_flag, sizeof(int)));
  CUDA_CK(cudaMalloc(&d_timeout_flag, sizeof(int)));
  CUDA_CK(cudaMalloc(&d_smids, MAX_K_SMS * sizeof(uint32_t)));
  CUDA_CK(cudaMalloc(&d_bytes_proc, MAX_K_SMS * sizeof(uint64_t)));
  CUDA_CK(cudaMalloc(&d_sink, MAX_K_SMS * sizeof(float)));
  CUDA_CK(cudaMalloc(&d_err_scratch, 4096 * sizeof(float)));

  cudaEvent_t ev_start, ev_stop, ev_ce_h2d_start, ev_ce_h2d_end, ev_ce_d2h_end, ev_comm_start, ev_comm_end;
  CUDA_CK(cudaEventCreate(&ev_start));
  CUDA_CK(cudaEventCreate(&ev_stop));
  CUDA_CK(cudaEventCreate(&ev_ce_h2d_start));
  CUDA_CK(cudaEventCreate(&ev_ce_h2d_end));
  CUDA_CK(cudaEventCreate(&ev_ce_d2h_end));
  CUDA_CK(cudaEventCreate(&ev_comm_start));
  CUDA_CK(cudaEventCreate(&ev_comm_end));

  // Calibrate 1 bidirectional 512 MiB Copy Engine transfer so Case A always spans 100% of s_gemm
  CUDA_CK(cudaEventRecord(ev_ce_h2d_start, s_h2d));
  CUDA_CK(cudaMemcpyAsync(d_copy_h2d, h_pinned_h2d, COPY_BYTES, cudaMemcpyHostToDevice, s_h2d));
  CUDA_CK(cudaMemcpyAsync(h_pinned_d2h, d_copy_d2h, COPY_BYTES, cudaMemcpyDeviceToHost, s_d2h));
  CUDA_CK(cudaEventRecord(ev_ce_h2d_end, s_h2d));
  CUDA_CK(cudaStreamSynchronize(s_h2d));
  CUDA_CK(cudaStreamSynchronize(s_d2h));
  float single_copy_ms = 1.0f;
  CUDA_CK(cudaEventElapsedTime(&single_copy_ms, ev_ce_h2d_start, ev_ce_h2d_end));
  double single_bidir_gbs = (2.0 * static_cast<double>(COPY_BYTES)) / (single_copy_ms * 1e-3) / 1e9;
  printf("  Copy Engine calibration (512 MiB H2D + 512 MiB D2H): %.2f ms/iter (%.1f GB/s bidirectional)\n",
         single_copy_ms, single_bidir_gbs);

  bool all_ok = true;
  constexpr int NUM_GEMMS_PER_TRIAL = 20;
  constexpr int NUM_TRIALS = 5;
  const int k_list[4] = {8, 16, 24, 32};
  const int shapes[2] = {4096, 8192};

  for (int shape_idx = 0; shape_idx < 2; ++shape_idx) {
    const int M = shapes[shape_idx];
    const int N = M;
    const int K_dim = M;
    const size_t c_elems = static_cast<size_t>(M) * N;
    const double flops_per_gemm = 2.0 * static_cast<double>(M) * N * K_dim;

    printf("\n----------------------------------------------------------------------------------------------------\n");
    printf("BF16 Tensor Core GEMM Shape: M = N = K = %d  (%.3f GFLOP/GEMM, %d GEMMs/trial x %d trials)\n",
           M, flops_per_gemm / 1e9, NUM_GEMMS_PER_TRIAL, NUM_TRIALS);
    printf("----------------------------------------------------------------------------------------------------\n");

    // Warm-up cuBLAS kernels on s_gemm
    launch_gemm_batch(handle, M, N, K_dim, d_A, d_B, d_C_ref, 5);
    CUDA_CK(cudaStreamSynchronize(s_gemm));

    // Verify standalone GEMM numerical accuracy against FP32 spot-check reference (4096 elements)
    constexpr int NUM_SPOT = 4096;
    gemm_spotcheck_ref_kernel<<<NUM_SPOT / 256, 256, 0, s_gemm>>>(
        d_A, d_B, d_C_ref, M, N, K_dim, NUM_SPOT, d_err_scratch);
    std::vector<float> h_spot_err(NUM_SPOT, 0.0f);
    CUDA_CK(cudaMemcpyAsync(h_spot_err.data(), d_err_scratch, NUM_SPOT * sizeof(float),
                            cudaMemcpyDeviceToHost, s_gemm));
    CUDA_CK(cudaStreamSynchronize(s_gemm));
    float max_spot_err = 0.0f;
    for (float e : h_spot_err) {
      if (e > max_spot_err) max_spot_err = e;
    }
    const bool ref_ok = std::isfinite(max_spot_err) && (max_spot_err < 2.5e-2f);
    all_ok = all_ok && ref_ok;

    // 1. Standalone GEMM baseline (K = 0 SMs)
    std::vector<double> base_ms_per_gemm;
    for (int t = 0; t < NUM_TRIALS; ++t) {
      CUDA_CK(cudaEventRecord(ev_start, s_gemm));
      launch_gemm_batch(handle, M, N, K_dim, d_A, d_B, d_C_ref, NUM_GEMMS_PER_TRIAL);
      CUDA_CK(cudaEventRecord(ev_stop, s_gemm));
      CUDA_CK(cudaEventSynchronize(ev_stop));
      float total_ms = 0.0f;
      CUDA_CK(cudaEventElapsedTime(&total_ms, ev_start, ev_stop));
      base_ms_per_gemm.push_back(static_cast<double>(total_ms) / NUM_GEMMS_PER_TRIAL);
    }
    const Stats base_st = compute_stats(base_ms_per_gemm);
    const double base_tflops = flops_per_gemm / (base_st.med * 1e-3) / 1e12;
    const double batch_window_ms = base_st.med * NUM_GEMMS_PER_TRIAL;

    // 2. Case A: Hardware Copy Engine Overlap (0 SMs, 512 MiB H2D + 512 MiB D2H)
    const int ce_iters = std::clamp(
        static_cast<int>(std::ceil((2.5 * batch_window_ms + 8.0) / std::max(0.5f, single_copy_ms))),
        2, 32);
    std::vector<double> ce_ms_per_gemm;
    std::vector<double> ce_bw_gbs;
    bool ce_covered_window = true;
    for (int t = 0; t < NUM_TRIALS; ++t) {
      CUDA_CK(cudaDeviceSynchronize());
      CUDA_CK(cudaEventRecord(ev_ce_h2d_start, s_h2d));
      for (int c = 0; c < ce_iters; ++c) {
        CUDA_CK(cudaMemcpyAsync(d_copy_h2d, h_pinned_h2d, COPY_BYTES, cudaMemcpyHostToDevice, s_h2d));
        CUDA_CK(cudaMemcpyAsync(h_pinned_d2h, d_copy_d2h, COPY_BYTES, cudaMemcpyDeviceToHost, s_d2h));
      }
      CUDA_CK(cudaEventRecord(ev_ce_h2d_end, s_h2d));
      CUDA_CK(cudaEventRecord(ev_ce_d2h_end, s_d2h));

      // Let DMA engines enter active transfer state before starting the 20-GEMM batch
      usleep(100);
      CUDA_CK(cudaEventRecord(ev_start, s_gemm));
      launch_gemm_batch(handle, M, N, K_dim, d_A, d_B, d_C, NUM_GEMMS_PER_TRIAL);
      CUDA_CK(cudaEventRecord(ev_stop, s_gemm));

      CUDA_CK(cudaEventSynchronize(ev_stop));
      CUDA_CK(cudaStreamSynchronize(s_h2d));
      CUDA_CK(cudaStreamSynchronize(s_d2h));

      float gemm_ms = 0.0f, h2d_ms = 0.0f, d2h_ms = 0.0f;
      CUDA_CK(cudaEventElapsedTime(&gemm_ms, ev_start, ev_stop));
      CUDA_CK(cudaEventElapsedTime(&h2d_ms, ev_ce_h2d_start, ev_ce_h2d_end));
      CUDA_CK(cudaEventElapsedTime(&d2h_ms, ev_ce_h2d_start, ev_ce_d2h_end));
      if (std::min(h2d_ms, d2h_ms) < gemm_ms) {
        ce_covered_window = false;
      }
      ce_ms_per_gemm.push_back(static_cast<double>(gemm_ms) / NUM_GEMMS_PER_TRIAL);
      double span_s = std::max(h2d_ms, d2h_ms) * 1e-3;
      ce_bw_gbs.push_back((2.0 * ce_iters * static_cast<double>(COPY_BYTES)) / span_s / 1e9);
    }
    const Stats ce_st = compute_stats(ce_ms_per_gemm);
    const Stats ce_bw_st = compute_stats(ce_bw_gbs);
    const double ce_tflops = flops_per_gemm / (ce_st.med * 1e-3) / 1e12;
    const double ce_slowdown_pct = 100.0 * (ce_st.med - base_st.med) / base_st.med;
    const float ce_diff = device_max_bf16_diff(d_C, d_C_ref, c_elems, d_err_scratch, s_gemm);
    const bool ce_ok = (ce_diff == 0.0f) && ce_covered_window;
    all_ok = all_ok && ce_ok;

    printf("%-34s | %6s | %10s | %11s | %10s | %9s | %s\n",
           "Concurrent Mode", "K SMs", "Uniq %smid", "GEMM med ms", "TFLOP/s", "Slowdown", "Notes / Check");
    printf("-----------------------------------+--------+------------+-------------+------------+-----------+-------------------------------\n");
    printf("%-34s | %6d | %10s | %11.4f | %10.1f | %8.2f%% | [%.4f, %.4f] ms ref err=%.2e %s\n",
           "Standalone cublasGemmEx", 0, "0",
           base_st.med, base_tflops, 0.0,
           base_st.min_v, base_st.max_v, max_spot_err, ref_ok ? "PASS" : "FAIL");
    printf("%-34s | %6d | %10s | %11.4f | %10.1f | %+8.2f%% | CE %.1f GB/s |diff|=%.1e %s\n",
           "Case A: Copy Engine (H2D + D2H)", 0, "0 (DMA)",
           ce_st.med, ce_tflops, ce_slowdown_pct,
           ce_bw_st.med, ce_diff, ce_ok ? "PASS" : "FAIL");

    // 3. Case B: SM-Stealing Persistent Kernels for K in {8, 16, 24, 32}
    auto run_case_b = [&](int mode, int req_k) {
      const int k_sms = std::min(req_k, std::max(1, prop.multiProcessorCount - 4));
      std::vector<double> trial_ms;
      std::vector<double> comm_bw_gbs;
      int min_distinct_sms = k_sms;
      int timeout_observed = 0;

      // 1 warm-up pass for this (mode, K)
      for (int iter = -1; iter < NUM_TRIALS; ++iter) {
        CUDA_CK(cudaMemsetAsync(d_ready_count, 0, sizeof(int), s_comm));
        CUDA_CK(cudaMemsetAsync(d_stop_flag, 0, sizeof(int), s_comm));
        CUDA_CK(cudaMemsetAsync(d_timeout_flag, 0, sizeof(int), s_comm));
        CUDA_CK(cudaStreamSynchronize(s_comm));

        CUDA_CK(cudaEventRecord(ev_comm_start, s_comm));
        if (mode == 0) {
          persistent_comm_kernel<0><<<k_sms, 512, dyn_smem_bytes, s_comm>>>(
              d_ring_src0, d_ring_src1, d_ring_dst, RING_VEC4,
              d_ready_count, d_stop_flag, d_timeout_flag,
              d_smids, d_bytes_proc, d_sink);
        } else {
          persistent_comm_kernel<1><<<k_sms, 512, dyn_smem_bytes, s_comm>>>(
              d_ring_src0, d_ring_src1, d_ring_dst, RING_VEC4,
              d_ready_count, d_stop_flag, d_timeout_flag,
              d_smids, d_bytes_proc, d_sink);
        }
        CUDA_CK(cudaEventRecord(ev_comm_end, s_comm));

        // Wait on s_gemm until all K persistent CTAs are resident on their SMs
        wait_comm_ready_kernel<<<1, 1, 0, s_gemm>>>(d_ready_count, k_sms, d_timeout_flag);
        CUDA_CK(cudaEventRecord(ev_start, s_gemm));
        launch_gemm_batch(handle, M, N, K_dim, d_A, d_B, d_C, NUM_GEMMS_PER_TRIAL);
        CUDA_CK(cudaEventRecord(ev_stop, s_gemm));
        stop_flag_kernel<<<1, 1, 0, s_gemm>>>(d_stop_flag);

        CUDA_CK(cudaStreamSynchronize(s_gemm));
        CUDA_CK(cudaStreamSynchronize(s_comm));

        if (iter >= 0) {
          float gemm_ms = 0.0f, comm_ms = 0.0f;
          CUDA_CK(cudaEventElapsedTime(&gemm_ms, ev_start, ev_stop));
          CUDA_CK(cudaEventElapsedTime(&comm_ms, ev_comm_start, ev_comm_end));
          trial_ms.push_back(static_cast<double>(gemm_ms) / NUM_GEMMS_PER_TRIAL);

          std::vector<uint32_t> h_smids(k_sms, 0);
          std::vector<uint64_t> h_bytes(k_sms, 0);
          int h_timeout = 0;
          CUDA_CK(cudaMemcpy(h_smids.data(), d_smids, k_sms * sizeof(uint32_t), cudaMemcpyDeviceToHost));
          CUDA_CK(cudaMemcpy(h_bytes.data(), d_bytes_proc, k_sms * sizeof(uint64_t), cudaMemcpyDeviceToHost));
          CUDA_CK(cudaMemcpy(&h_timeout, d_timeout_flag, sizeof(int), cudaMemcpyDeviceToHost));
          timeout_observed |= h_timeout;

          int distinct = count_distinct_smids(h_smids);
          if (distinct < min_distinct_sms) min_distinct_sms = distinct;

          uint64_t sum_bytes = 0;
          for (uint64_t b : h_bytes) sum_bytes += b;
          comm_bw_gbs.push_back(static_cast<double>(sum_bytes) / (std::max(comm_ms, 0.001f) * 1e-3) / 1e9);
        }
      }

      const Stats st = compute_stats(trial_ms);
      const Stats bw_st = compute_stats(comm_bw_gbs);
      const double tflops = flops_per_gemm / (st.med * 1e-3) / 1e12;
      const double slowdown_pct = 100.0 * (st.med - base_st.med) / base_st.med;
      const double sm_stolen_pct = 100.0 * static_cast<double>(k_sms) / prop.multiProcessorCount;
      const float diff = device_max_bf16_diff(d_C, d_C_ref, c_elems, d_err_scratch, s_gemm);
      const bool ok = (timeout_observed == 0) && (min_distinct_sms == k_sms) && (diff == 0.0f);
      all_ok = all_ok && ok;

      char smid_buf[32];
      std::snprintf(smid_buf, sizeof(smid_buf), "%d/%d", min_distinct_sms, k_sms);
      if (mode == 0) {
        printf("%-34s | %6d | %10s | %11.4f | %10.1f | %+8.2f%% | SMs stolen %.1f%% |diff|=%.1e %s\n",
               "Case B(i):  SM-only ring spin", k_sms, smid_buf,
               st.med, tflops, slowdown_pct, sm_stolen_pct, diff, ok ? "PASS" : "FAIL");
      } else {
        printf("%-34s | %6d | %10s | %11.4f | %10.1f | %+8.2f%% | ring %.0f GB/s |diff|=%.1e %s\n",
               "Case B(ii): SM + 128 MiB HBM/L2", k_sms, smid_buf,
               st.med, tflops, slowdown_pct, bw_st.med, diff, ok ? "PASS" : "FAIL");
      }
    };

    for (int ki = 0; ki < 4; ++ki) {
      run_case_b(0, k_list[ki]);
    }
    for (int ki = 0; ki < 4; ++ki) {
      run_case_b(1, k_list[ki]);
    }
  }

  // Clean up resources
  CUDA_CK(cudaEventDestroy(ev_start));
  CUDA_CK(cudaEventDestroy(ev_stop));
  CUDA_CK(cudaEventDestroy(ev_ce_h2d_start));
  CUDA_CK(cudaEventDestroy(ev_ce_h2d_end));
  CUDA_CK(cudaEventDestroy(ev_ce_d2h_end));
  CUDA_CK(cudaEventDestroy(ev_comm_start));
  CUDA_CK(cudaEventDestroy(ev_comm_end));

  CUDA_CK(cudaFree(d_ready_count));
  CUDA_CK(cudaFree(d_stop_flag));
  CUDA_CK(cudaFree(d_timeout_flag));
  CUDA_CK(cudaFree(d_smids));
  CUDA_CK(cudaFree(d_bytes_proc));
  CUDA_CK(cudaFree(d_sink));
  CUDA_CK(cudaFree(d_err_scratch));
  CUDA_CK(cudaFree(d_ring_src0));
  CUDA_CK(cudaFree(d_ring_src1));
  CUDA_CK(cudaFree(d_ring_dst));
  CUDA_CK(cudaFree(d_copy_h2d));
  CUDA_CK(cudaFree(d_copy_d2h));
  CUDA_CK(cudaFreeHost(h_pinned_h2d));
  CUDA_CK(cudaFreeHost(h_pinned_d2h));
  CUDA_CK(cudaFree(d_A));
  CUDA_CK(cudaFree(d_B));
  CUDA_CK(cudaFree(d_C));
  CUDA_CK(cudaFree(d_C_ref));
  CUDA_CK(cudaFree(d_cublas_ws));
  CUBLAS_CK(cublasDestroy(handle));
  CUDA_CK(cudaStreamDestroy(s_comm));
  CUDA_CK(cudaStreamDestroy(s_gemm));
  CUDA_CK(cudaStreamDestroy(s_h2d));
  CUDA_CK(cudaStreamDestroy(s_d2h));

  if (!all_ok) {
    fprintf(stderr, "\nONE OR MORE CHECKS FAILED\n");
    return 1;
  }
  printf("\nALL CHECKS PASSED\n");
  return 0;
}

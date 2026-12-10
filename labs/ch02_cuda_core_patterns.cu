// =============================================================================
// ch02_cuda_core_patterns.cu : Chapter 2, CUDA C++ core patterns
//
// [Goal]
//   Measure four basic patterns that control GPU kernel speed.
//     (1) float4 vector load/store vs scalar copy
//     (2) coalesced read vs strided read (waste of 128 B cache lines and 32 B sectors)
//     (3) warp shuffle (__shfl_down_sync) reduction vs shared-memory tree reduction
//     (4) inclusive prefix sum per block (warp shuffle scan plus a scan of the warp totals)
//   The results are checked against a CPU reference, and the time is measured with cudaEvent.
//   Coverage: copy and reduce check every element. The stride read checks only strides 1 and 32,
//   one thread out of every 997. The block scan checks every 61st block.
//   The tail sizes (N = 1, 31, 33, 1000, 1000003) run in a separate correctness check, not in the timing.
//
// [Build]
//   B300 (the primary GPU, compute capability 10.3):  nvcc -O3 -arch=sm_103a -std=c++17 ch02_cuda_core_patterns.cu -o ch02 && ./ch02
//   H100 (sm_90):   nvcc -O3 -arch=sm_90 -std=c++17 ch02_cuda_core_patterns.cu -o ch02
//   B200 (sm_100a): nvcc -O3 -arch=sm_100a -std=c++17 ch02_cuda_core_patterns.cu -o ch02
//   This file needs sm_80 or newer. An sm_90 binary fails to launch on B300, so build with sm_103a there.
//
// [Run]   ./ch02 [N (default 1<<26 floats = 256 MiB)]
//
// [Expected output shape]  (The numbers depend on the GPU. The lines below show only the shape.)
//   [copy]   scalar : x.xxx ms  yyyy.y GB/s
//   [copy]   float4 : x.xxx ms  yyyy.y GB/s   (Usually the same as or faster than scalar. When memory bandwidth is already the limit, the gap is small.)
//   [read]   stride=1  : ... GB/s (effective)   stride=32 gives a much lower effective bandwidth. Strides 1 to 8 vary, because L2 serves part of the reads.
//   [reduce] smem tree : ...   shfl : ...        (shfl is usually faster or the same)
//   [scan]   block inclusive scan max|err| ~1e-4 or less (the fp32 sum order differs)
//   ALL CHECKS PASSED
//
// Needs a GPU. Verified on B300 (NVIDIA B300 SXM6, sm_103a, driver 580.178.04, CUDA 13.4 nvcc): it compiles, runs, and passes.
//    The values measured on B300 appear in the section "Measured: this lab on NVIDIA B300" of chapter 2.
//    The numbers in the expected output above show only the shape.
// =============================================================================
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                          \
  do {                                                                            \
    cudaError_t err__ = (call);                                                   \
    if (err__ != cudaSuccess) {                                                   \
      fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err__),      \
              __FILE__, __LINE__);                                                \
      exit(1);                                                                    \
    }                                                                             \
  } while (0)

static const unsigned FULL_MASK = 0xffffffffu;

// -----------------------------------------------------------------------------
// Timing helper: one warm-up run (removes clock, cache, and JIT effects), then the average of iters runs.
// cudaEvent times the work on the GPU stream, so host launch delay does not mix in.
// -----------------------------------------------------------------------------
template <typename F>
static float time_ms(F&& launch, int iters = 20) {
  cudaEvent_t a, b;
  CUDA_CHECK(cudaEventCreate(&a));
  CUDA_CHECK(cudaEventCreate(&b));
  launch();                                   // warm-up
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaEventRecord(a));
  for (int i = 0; i < iters; ++i) launch();
  CUDA_CHECK(cudaEventRecord(b));
  CUDA_CHECK(cudaEventSynchronize(b));
  float ms = 0.f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
  CUDA_CHECK(cudaEventDestroy(a));
  CUDA_CHECK(cudaEventDestroy(b));
  return ms / iters;
}

// =============================================================================
// (1) scalar copy vs float4 copy
//   scalar: one thread does one 4 B load and one 4 B store. A warp requests one 128 B line.
//   float4: one thread moves 16 B (LDG.128/STG.128). It moves the same bytes with four times fewer instructions.
//   When memory is already saturated, the speed gap is small. The gain grows when instruction issue slots and
//   load/store unit (LSU) pressure matter, for example with L2-resident data, small N, or a kernel that does other work.
//   float4 needs 16 B alignment. cudaMalloc returns 256 B alignment, so it is safe.
// =============================================================================
__global__ void copy_scalar(const float* __restrict__ in, float* __restrict__ out, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t stride = (size_t)gridDim.x * blockDim.x;       // grid-stride loop: separates the grid size from N
  for (; i < n; i += stride) out[i] = in[i];
}

__global__ void copy_float4(const float4* __restrict__ in, float4* __restrict__ out, size_t n4) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (; i < n4; i += stride) out[i] = in[i];           // 16 B per access: LDG.E.128 / STG.E.128
}

// =============================================================================
// (2) coalesced vs strided read
//   coalesced: the 32 threads of a warp read 32 x 4 B = 128 B in one row. All four 32 B sectors are used.
//   stride s: thread t reads in[t*s]. When s >= 8, the 32 threads touch 32 different sectors and use only
//   4 B of each 32 B sector. Only 1/8 of the bytes read are useful. Effective bandwidth is 1/min(s,8) of the peak.
//   Coalescing is the ratio of useful bytes to the bytes actually moved.
//   Each thread sums 8 elements and writes one result to out. This stops the compiler from removing the loads.
// =============================================================================
__global__ void read_strided(const float* __restrict__ in, float* __restrict__ out,
                             size_t n_threads_total, int stride) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n_threads_total) return;
  float acc = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    // Neighbor threads t and t+1 differ by stride elements. With stride=1 the access is fully coalesced.
    size_t idx = (t * (size_t)stride + (size_t)k * n_threads_total * stride) ;
    acc += in[idx];
  }
  out[t] = acc;
}

// =============================================================================
// (3) block reduction: shared-memory tree vs warp shuffle
//   SMEM tree: log2(B) = 8 steps. Each step needs __syncthreads() and a round trip through shared memory (SMEM).
//   Shuffle: the 32 lanes of a warp swap register values directly (SHFL). This needs no SMEM and no barrier.
//   Across the block, only the 8 warp sums go to SMEM. Then warp 0 runs one more shuffle reduction.
//   As a result, the barrier count falls from 9 to 1 (one after the load plus 8 for the tree steps),
//   and SMEM traffic drops a lot.
// Both kernels write one partial sum per block to partial[blockIdx.x]. The host adds the final sum.
// =============================================================================
constexpr int RB = 256;       // reduction block size

__global__ void reduce_smem_tree(const float* __restrict__ in, float* __restrict__ partial, size_t n) {
  __shared__ float s[RB];
  size_t i = (size_t)blockIdx.x * RB * 2 + threadIdx.x;   // Each thread loads 2 values. The first add runs during the load.
  float v = 0.f;
  if (i < n) v += in[i];
  if (i + RB < n) v += in[i + RB];
  s[threadIdx.x] = v;
  __syncthreads();
  for (int off = RB / 2; off > 0; off >>= 1) {            // 128, 64, ..., 1: one barrier per step
    if (threadIdx.x < off) s[threadIdx.x] += s[threadIdx.x + off];
    __syncthreads();
  }
  if (threadIdx.x == 0) partial[blockIdx.x] = s[0];
}

__device__ __forceinline__ float warp_sum(float v) {
  // __shfl_down_sync: lane l reads the value of lane l+off. After 5 steps (16, 8, 4, 2, 1), lane 0 holds the sum.
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(FULL_MASK, v, off);
  return v;
}

__global__ void reduce_shfl(const float* __restrict__ in, float* __restrict__ partial, size_t n) {
  __shared__ float warp_part[RB / 32];
  size_t i = (size_t)blockIdx.x * RB * 2 + threadIdx.x;
  float v = 0.f;
  if (i < n) v += in[i];
  if (i + RB < n) v += in[i + RB];
  v = warp_sum(v);                                         // Sum inside the warp, with no SMEM or barrier
  int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  if (lane == 0) warp_part[wid] = v;
  __syncthreads();                                         // The only block-wide barrier
  if (wid == 0) {
    v = (lane < RB / 32) ? warp_part[lane] : 0.f;
    v = warp_sum(v);
    if (lane == 0) partial[blockIdx.x] = v;
  }
}

// =============================================================================
// (4) block-level inclusive scan (prefix sum). Block size = 256. Each block runs on its own.
//   Step 1: inclusive scan inside each warp. __shfl_up_sync runs Hillis-Steele steps (gaps 1, 2, 4, 8, 16).
//   Step 2: each warp stores its last lane sum (the warp total) in SMEM[8].
//   Step 3: the first warp scans those 8 totals. This gives the offset of each warp, the sum of the warps before it.
//   Step 4: each thread adds the offset of its own warp.
//   This method does more work than needed (O(n log 32)). It finishes in registers, so its latency is very short.
//   A full scan over all N elements also needs a scan of the block totals (for example, decoupled look-back).
//   See the ch02 chapter text.
// =============================================================================
__device__ __forceinline__ float warp_inclusive_scan(float v) {
  int lane = threadIdx.x & 31;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    float up = __shfl_up_sync(FULL_MASK, v, off);
    if (lane >= off) v += up;                              // Lanes below off have no neighbor, so they keep their value
  }
  return v;
}

__global__ void block_scan(const float* __restrict__ in, float* __restrict__ out, size_t n) {
  __shared__ float warp_total[RB / 32];
  size_t i = (size_t)blockIdx.x * RB + threadIdx.x;
  float v = (i < n) ? in[i] : 0.f;
  int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  v = warp_inclusive_scan(v);
  if (lane == 31) warp_total[wid] = v;
  __syncthreads();
  if (wid == 0) {
    float t = (lane < RB / 32) ? warp_total[lane] : 0.f;
    t = warp_inclusive_scan(t);
    if (lane < RB / 32) warp_total[lane] = t;              // Keep the inclusive totals
  }
  __syncthreads();
  if (wid > 0) v += warp_total[wid - 1];                   // Add the sum of the earlier warps
  if (i < n) out[i] = v;
}

// ------------------------------- host side ------------------------------------
static double bw_gbs(double bytes, float ms) { return bytes / (ms * 1e-3) / 1e9; }

// Correctness check, separate from the timing, for any length n (1, 31, 33, 1000, 1000003 ...).
//   copy: float4 for n/4 values. The remaining tail (0 to 3 floats) uses scalar copy.
//   reduce: rounded-up grid plus a bounds check in the kernel. scan: rounded-up grid plus a bounds check.
static bool check_tail_size(size_t n) {
  std::vector<float> h(n);
  for (size_t i = 0; i < n; ++i) h[i] = (float)((i * 2654435761u) % 1000) / 1000.f;
  float *d_in, *d_out, *d_part;
  unsigned rgrid = (unsigned)((n + RB * 2 - 1) / (RB * 2));
  unsigned sgrid = (unsigned)((n + RB - 1) / RB);
  CUDA_CHECK(cudaMalloc(&d_in, n * 4));
  CUDA_CHECK(cudaMalloc(&d_out, n * 4));
  CUDA_CHECK(cudaMalloc(&d_part, rgrid * 4));
  CUDA_CHECK(cudaMemcpy(d_in, h.data(), n * 4, cudaMemcpyHostToDevice));
  std::vector<float> r(n);

  CUDA_CHECK(cudaMemset(d_out, 0, n * 4));
  size_t n4 = n / 4, done = n4 * 4;                        // cudaMalloc pointers are 256 B aligned, so float4 access is allowed
  if (n4) copy_float4<<<(unsigned)((n4 + 255) / 256), 256>>>((const float4*)d_in, (float4*)d_out, n4);
  if (done < n) copy_scalar<<<1, 256>>>(d_in + done, d_out + done, n - done);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaMemcpy(r.data(), d_out, n * 4, cudaMemcpyDeviceToHost));
  bool c_copy = (r == h);

  double ref = 0;
  for (size_t i = 0; i < n; ++i) ref += h[i];
  bool c_red = true;
  for (int which = 0; which < 2; ++which) {
    if (which == 0) reduce_smem_tree<<<rgrid, RB>>>(d_in, d_part, n);
    else            reduce_shfl<<<rgrid, RB>>>(d_in, d_part, n);
    CUDA_CHECK(cudaGetLastError());
    std::vector<float> part(rgrid);
    CUDA_CHECK(cudaMemcpy(part.data(), d_part, rgrid * 4, cudaMemcpyDeviceToHost));
    double s = 0;
    for (float p : part) s += p;
    c_red &= fabs(s - ref) <= 1e-4 * fabs(ref) + 1e-6;
  }

  block_scan<<<sgrid, RB>>>(d_in, d_out, n);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaMemcpy(r.data(), d_out, n * 4, cudaMemcpyDeviceToHost));
  double maxerr = 0, run_sum = 0;
  for (size_t i = 0; i < n; ++i) {
    if (i % RB == 0) run_sum = 0;                          // Each block scans on its own
    run_sum += h[i];
    maxerr = fmax(maxerr, fabs(run_sum - r[i]));
  }
  bool c_scan = maxerr < 1e-3;
  printf("[tails]  n=%-8zu copy %s  reduce %s  scan %s\n", n, c_copy ? "ok" : "MISMATCH",
         c_red ? "ok" : "MISMATCH", c_scan ? "ok" : "MISMATCH");
  CUDA_CHECK(cudaFree(d_in));
  CUDA_CHECK(cudaFree(d_out));
  CUDA_CHECK(cudaFree(d_part));
  return c_copy && c_red && c_scan;
}

int main(int argc, char** argv) {
  size_t N = (argc > 1) ? strtoull(argv[1], nullptr, 10) : (size_t)1 << 26;
  if (N < 4096) {                                          // Reject 0 too, so N never becomes 0 silently
    fprintf(stderr, "usage: ./ch02 [N >= 4096]   (the timing range rounds N down to a multiple of 4096)\n");
    return 2;
  }
  N = (N / 4096) * 4096;                                   // Timing range: N becomes a multiple of 4096, so it is a multiple of 4 and of the block size
  int dev = 0;
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
  printf("device: %s (sm_%d%d), N=%zu floats (%.1f MiB)\n", prop.name, prop.major, prop.minor,
         N, N * 4.0 / (1 << 20));

  bool ok = true;
  for (size_t tn : {(size_t)1, (size_t)31, (size_t)33, (size_t)1000, (size_t)1000003}) ok &= check_tail_size(tn);

  std::vector<float> h(N);
  for (size_t i = 0; i < N; ++i) h[i] = (float)((i * 2654435761u) % 1000) / 1000.f;  // Pseudo-random values in [0, 1)

  float *d_in, *d_out;
  CUDA_CHECK(cudaMalloc(&d_in, N * 4));
  CUDA_CHECK(cudaMalloc(&d_out, N * 4));
  CUDA_CHECK(cudaMemcpy(d_in, h.data(), N * 4, cudaMemcpyHostToDevice));
  int sms = prop.multiProcessorCount;

  // ---- (1) copy: scalar vs float4 ----
  {
    int grid = sms * 8;
    float t1 = time_ms([&] { copy_scalar<<<grid, 256>>>(d_in, d_out, N); });
    CUDA_CHECK(cudaGetLastError());
    std::vector<float> r(N);
    CUDA_CHECK(cudaMemcpy(r.data(), d_out, N * 4, cudaMemcpyDeviceToHost));
    bool c1 = (r == h);
    CUDA_CHECK(cudaMemset(d_out, 0, N * 4));
    float t2 = time_ms([&] { copy_float4<<<grid, 256>>>((const float4*)d_in, (float4*)d_out, N / 4); });
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(r.data(), d_out, N * 4, cudaMemcpyDeviceToHost));
    bool c2 = (r == h);
    printf("[copy]   scalar : %7.3f ms  %7.1f GB/s  %s\n", t1, bw_gbs(2.0 * N * 4, t1), c1 ? "ok" : "MISMATCH");
    printf("[copy]   float4 : %7.3f ms  %7.1f GB/s  %s\n", t2, bw_gbs(2.0 * N * 4, t2), c2 ? "ok" : "MISMATCH");
    ok &= c1 && c2;
  }

  // ---- (2) coalesced vs strided read ----
  {
    // The thread count is N/(8*stride_max) for every stride. All strides then use the same thread count and load count.
    int strides[] = {1, 2, 4, 8, 32};
    size_t threads = N / (8 * 32);
    float* d_o2;
    CUDA_CHECK(cudaMalloc(&d_o2, threads * 4));
    double t_stride1 = 0;                                   // Time of the first pass (stride 1), used for the ratio
    unsigned grid = (unsigned)((threads + 255) / 256);
    for (int s : strides) {
      float t = time_ms([&] { read_strided<<<grid, 256>>>(d_in, d_o2, threads, s); });
      CUDA_CHECK(cudaGetLastError());
      // Useful bytes = the bytes the threads meant to read (threads*8*4). The bytes actually moved are more.
      if (s == 1) t_stride1 = t;
      // Footprint = address range touched = threads x 8 loads x stride x 4 B. If it fits in L2, L2 serves the reads.
      double span_mib = (double)threads * 8 * s * 4 / (1 << 20);
      printf("[read]   stride=%-2d : %7.3f ms  %7.1f GB/s (effective, useful bytes only)  footprint %.0f MiB%s  "
             "predicted eff %.3f, time x%.2f vs stride 1\n",
             s, t, bw_gbs((double)threads * 8 * 4, t), span_mib,
             span_mib * (1 << 20) < prop.l2CacheSize ? " [L2-resident]" : "",
             1.0 / (s < 8 ? s : 8), t / t_stride1);
      if (s == 1 || s == 32) {                              // The CPU check covers only the two end strides, to save time
        std::vector<float> r(threads);
        CUDA_CHECK(cudaMemcpy(r.data(), d_o2, threads * 4, cudaMemcpyDeviceToHost));
        double maxerr = 0;
        for (size_t t0 = 0; t0 < threads; t0 += 997) {
          float ref = 0.f;
          for (int k = 0; k < 8; ++k) ref += h[t0 * s + (size_t)k * threads * s];
          maxerr = fmax(maxerr, fabs((double)ref - r[t0]));
        }
        printf("         verify stride=%d max|err| = %.3g\n", s, maxerr);
        ok &= maxerr < 1e-5;
      }
    }
    CUDA_CHECK(cudaFree(d_o2));
  }

  // ---- (3) reduction ----
  {
    unsigned grid = (unsigned)((N + RB * 2 - 1) / (RB * 2));
    float* d_part;
    CUDA_CHECK(cudaMalloc(&d_part, grid * 4));
    std::vector<float> part(grid);
    double ref = 0;
    for (size_t i = 0; i < N; ++i) ref += h[i];             // The CPU sums in double precision (reference value)
    auto run = [&](const char* name, auto kernel) {
      float t = time_ms([&] { kernel<<<grid, RB>>>(d_in, d_part, N); });
      CUDA_CHECK(cudaGetLastError());
      CUDA_CHECK(cudaMemcpy(part.data(), d_part, grid * 4, cudaMemcpyDeviceToHost));
      double s = 0;
      for (float p : part) s += p;
      double rel = fabs(s - ref) / ref;
      printf("[reduce] %-9s: %7.3f ms  %7.1f GB/s  rel.err=%.2e\n", name, t, bw_gbs(N * 4.0, t), rel);
      ok &= rel < 1e-4;   // The fp32 sum order differs, so results are not bit-exact. Judge by relative error.
    };
    run("smem tree", reduce_smem_tree);
    run("shfl", reduce_shfl);
    CUDA_CHECK(cudaFree(d_part));
  }

  // ---- (4) block scan ----
  {
    unsigned grid = (unsigned)(N / RB);
    float t = time_ms([&] { block_scan<<<grid, RB>>>(d_in, d_out, N); });
    CUDA_CHECK(cudaGetLastError());
    std::vector<float> r(N);
    CUDA_CHECK(cudaMemcpy(r.data(), d_out, N * 4, cudaMemcpyDeviceToHost));
    double maxerr = 0;
    for (size_t b = 0; b < N / RB; b += 61) {               // Compare only some blocks with the CPU scan
      double run_sum = 0;
      for (int j = 0; j < RB; ++j) {
        run_sum += h[b * RB + j];
        maxerr = fmax(maxerr, fabs(run_sum - r[b * RB + j]));
      }
    }
    printf("[scan]   block inclusive scan: %7.3f ms  max|err| = %.3g (allowed for the fp32 sum order difference)\n", t, maxerr);
    ok &= maxerr < 1e-3;
  }

  CUDA_CHECK(cudaFree(d_in));
  CUDA_CHECK(cudaFree(d_out));
  printf(ok ? "ALL CHECKS PASSED\n" : "SOME CHECKS FAILED\n");
  return ok ? 0 : 1;
}

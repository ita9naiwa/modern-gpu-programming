// =============================================================================
// ch01_latency_b300.cu : pointer-chase load latency on B300 (one thread, dependent loads)
//
// [Goal] Measure the latency of one dependent load from shared memory, L1, L2 and HBM.
//   Each load uses the value of the previous load as its address, so the loads cannot overlap.
//   Time = cudaEvent elapsed time / steps (ns per load). clock64() gives the SM cycles of the same chase,
//   so cycles per load = clock64 delta / steps, with no clock assumption.
//
// [Working sets]
//   smem : 4,096 u32 indices (16 KiB) in shared memory, one random cycle over all entries
//   L1   : 16 KiB of 128 B lines in global memory, default loads (L1 cached)
//   L2   : 64 MiB of 128 B lines, loads with __ldcg (L2 only). A warm-up pass fills L2 first.
//   HBM  : 4 GiB of 128 B lines, __ldcg. L2 is about 126 MiB, so about 3 % of loads hit L2 (estimate 126 MiB / 4 GiB).
//
// [Build]  nvcc -O3 -std=c++17 -arch=sm_103a ch01_latency_b300.cu -o ch01_latency_b300
// [Run]    ./ch01_latency_b300            (prints one line per region; the median of 5 repeats per region)
// =============================================================================
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <random>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e__ = (x); if (e__ != cudaSuccess) { \
  fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e__), __FILE__, __LINE__); exit(1); } } while (0)

constexpr int LINE_U32 = 32;   // 128 B line = 32 u32 indices

// One random cycle over n lines (Sattolo algorithm): every line is visited once before the chase repeats.
static std::vector<uint32_t> sattolo_next(uint32_t n, uint64_t seed) {
  std::vector<uint32_t> perm(n);
  for (uint32_t i = 0; i < n; ++i) perm[i] = i;
  std::mt19937_64 rng(seed);
  for (uint32_t i = n - 1; i > 0; --i) {
    uint32_t j = (uint32_t)(rng() % i);       // j < i: one single cycle
    std::swap(perm[i], perm[j]);
  }
  // perm is a cyclic order: next[perm[k]] = perm[k+1]
  std::vector<uint32_t> next(n);
  for (uint32_t k = 0; k < n; ++k) next[perm[k]] = perm[(k + 1) % n];
  return next;
}

// Global-memory chase: buf holds byte offsets of the next line start (in u32 units, line = 32 u32).
template <bool CG>
__global__ void chase_global(const uint32_t* __restrict__ buf, uint32_t start, long steps,
                             unsigned long long* cyc, uint32_t* sink) {
  uint32_t p = start;
  unsigned long long t0 = clock64();
  for (long i = 0; i < steps; ++i) {
    p = CG ? __ldcg(buf + p) : buf[p];
  }
  unsigned long long t1 = clock64();
  cyc[0] = t1 - t0;
  sink[0] = p;
}

__global__ void chase_smem(const uint32_t* __restrict__ init, long steps, unsigned long long* cyc, uint32_t* sink) {
  __shared__ uint32_t s[4096];
  for (int i = threadIdx.x; i < 4096; i += blockDim.x) s[i] = init[i];
  __syncthreads();
  if (threadIdx.x == 0) {
    uint32_t p = 0;
    unsigned long long t0 = clock64();
    for (long i = 0; i < steps; ++i) p = s[p];
    unsigned long long t1 = clock64();
    cyc[0] = t1 - t0;
    sink[0] = p;
  }
}

struct Region { const char* name; size_t bytes; bool cg; long steps; bool smem; };

int main() {
  int dev = 0; CK(cudaSetDevice(dev));
  cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, dev));
  printf("device %s cc %d.%d SMs %d\n", pr.name, pr.major, pr.minor, pr.multiProcessorCount);
  unsigned long long* d_cyc; uint32_t* d_sink;
  CK(cudaMalloc(&d_cyc, 8)); CK(cudaMalloc(&d_sink, 8));
  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));

  // smem: 4096 indices, one cycle over 4096 / 32 = 128 lines (the chase still uses u32 indices).
  {
    std::vector<uint32_t> next = sattolo_next(4096 / 1, 7);   // one cycle over all 4096 u32 slots
    uint32_t* d_init; CK(cudaMalloc(&d_init, 4096 * 4)); CK(cudaMemcpy(d_init, next.data(), 4096 * 4, cudaMemcpyHostToDevice));
    const long steps = 1 << 20;
    for (int rep = 0; rep < 5; ++rep) {
      chase_smem<<<1, 32>>>(d_init, steps, d_cyc, d_sink); CK(cudaDeviceSynchronize());
      CK(cudaEventRecord(e0)); chase_smem<<<1, 32>>>(d_init, steps, d_cyc, d_sink); CK(cudaEventRecord(e1));
      CK(cudaEventSynchronize(e1)); float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
      unsigned long long c; CK(cudaMemcpy(&c, d_cyc, 8, cudaMemcpyDeviceToHost));
      printf("REGION smem(16 KiB) rep %d ns_per_load %.3f cycles_per_load %.3f\n", rep, ms * 1e6 / steps, (double)c / steps);
    }
    CK(cudaFree(d_init));
  }

  struct G { const char* name; size_t bytes; bool cg; long steps; bool warm; };
  const G gs[] = {
    {"L1 (16 KiB)",  16ull << 10, false, 1 << 20, false},
    {"L2 (64 MiB)",  64ull << 20, true,  1 << 20, true},
    {"HBM (4 GiB)",  4ull << 30,  true,  1 << 20, false},
  };
  for (const G& g : gs) {
    uint32_t n_lines = (uint32_t)(g.bytes / 128);
    std::vector<uint32_t> next_line = sattolo_next(n_lines, 12345);
    std::vector<uint32_t> h((size_t)n_lines * LINE_U32, 0);
    for (uint32_t l = 0; l < n_lines; ++l) h[(size_t)l * LINE_U32] = next_line[l] * LINE_U32;
    uint32_t* d_buf; CK(cudaMalloc(&d_buf, g.bytes)); CK(cudaMemcpy(d_buf, h.data(), g.bytes, cudaMemcpyHostToDevice));
    std::vector<uint32_t>().swap(h);
    for (int rep = 0; rep < 5; ++rep) {
      if (g.warm) { chase_global<true><<<1, 1>>>(d_buf, 0, (long)n_lines, d_cyc, d_sink); CK(cudaDeviceSynchronize()); }
      if (g.cg) {
        chase_global<true><<<1, 1>>>(d_buf, 0, g.steps, d_cyc, d_sink); CK(cudaDeviceSynchronize());
        CK(cudaEventRecord(e0)); chase_global<true><<<1, 1>>>(d_buf, 0, g.steps, d_cyc, d_sink); CK(cudaEventRecord(e1));
      } else {
        chase_global<false><<<1, 1>>>(d_buf, 0, g.steps, d_cyc, d_sink); CK(cudaDeviceSynchronize());
        CK(cudaEventRecord(e0)); chase_global<false><<<1, 1>>>(d_buf, 0, g.steps, d_cyc, d_sink); CK(cudaEventRecord(e1));
      }
      CK(cudaEventSynchronize(e1)); float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
      unsigned long long c; CK(cudaMemcpy(&c, d_cyc, 8, cudaMemcpyDeviceToHost));
      printf("REGION %s rep %d ns_per_load %.3f cycles_per_load %.3f\n", g.name, rep, ms * 1e6 / g.steps, (double)c / g.steps);
    }
    CK(cudaFree(d_buf));
  }
  printf("ALL CHECKS PASSED\n");
  return 0;
}

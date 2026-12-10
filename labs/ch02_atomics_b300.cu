// =============================================================================
// ch02_atomics_b300.cu : atomics on one address versus a block reduction + one atomic per CTA (B300)
//
// [Goal] Time N = 2^26 increments of one int counter in two ways.
//   (a) naive   : every thread calls atomicAdd(&total, 1) once. All N calls hit one address.
//   (b) reduce  : each thread adds its values in registers, each CTA sums its 256 threads
//                 with warp shuffles and shared memory, then thread 0 calls atomicAdd once per CTA.
//                 The number of atomics is N / (256 threads x 8 values per thread) = 32,768 CTAs x 1.
// Both versions must return exactly N (int adds are exact in any order). The program checks that.
//
// [Build]  nvcc -O3 -std=c++17 -arch=sm_103a ch02_atomics_b300.cu -o ch02_atomics_b300
// [Run]    ./ch02_atomics_b300     (prints the median of 11 trials of 5 calls each, and [min, max] of trial means)
// =============================================================================
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e__ = (x); if (e__ != cudaSuccess) { \
  fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e__), __FILE__, __LINE__); exit(1); } } while (0)

constexpr int THREADS = 256;
constexpr int VPT = 8;                          // values per thread in the reduce version
constexpr long long N = 1LL << 26;

// (a) one atomic per element, all to the same address.
__global__ void naive_atomic(int* total, long long n) {
  long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) atomicAdd(total, 1);
}

// (b) per-thread sum of VPT values, warp shuffle, shared memory, then one atomic per CTA.
__global__ void reduce_atomic(int* total, long long n) {
  __shared__ int warp_sums[THREADS / 32];
  int v = 0;
  long long base = (long long)blockIdx.x * THREADS * VPT + threadIdx.x;
#pragma unroll
  for (int k = 0; k < VPT; ++k) {
    long long i = base + (long long)k * THREADS;
    if (i < n) v += 1;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
  if ((threadIdx.x & 31) == 0) warp_sums[threadIdx.x >> 5] = v;
  __syncthreads();
  if (threadIdx.x < 32) {
    int s = (threadIdx.x < THREADS / 32) ? warp_sums[threadIdx.x] : 0;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
    if (threadIdx.x == 0) atomicAdd(total, s);
  }
}

static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

int main() {
  cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, 0));
  printf("device %s cc %d.%d SMs %d\n", pr.name, pr.major, pr.minor, pr.multiProcessorCount);
  int* d_total; CK(cudaMalloc(&d_total, 4));
  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  int grid_naive = (int)((N + THREADS - 1) / THREADS);
  int grid_red = (int)(N / ((long long)THREADS * VPT));
  printf("N = %lld (2^26) elements, naive grid %d CTAs x %d threads, reduce grid %d CTAs x %d threads x %d values\n",
         N, grid_naive, THREADS, grid_red, THREADS, VPT);

  const int WARM = 2, TRIALS = 11, REPS = 5;
  auto time_kernel = [&](auto launch, const char* name, int expect_check) {
    for (int w = 0; w < WARM; ++w) { CK(cudaMemset(d_total, 0, 4)); launch(); }
    CK(cudaDeviceSynchronize());
    std::vector<double> means;
    int last = -1;
    for (int t = 0; t < TRIALS; ++t) {
      float sum = 0.f;
      for (int r = 0; r < REPS; ++r) {
        CK(cudaMemset(d_total, 0, 4));
        CK(cudaEventRecord(e0)); launch(); CK(cudaEventRecord(e1));
        CK(cudaEventSynchronize(e1));
        float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); sum += ms;
      }
      means.push_back(sum / REPS * 1000.0);            // us
    }
    CK(cudaMemset(d_total, 0, 4)); launch(); CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(&last, d_total, 4, cudaMemcpyDeviceToHost));
    bool ok = (last == expect_check);
    double med = median(means);
    double mn = *std::min_element(means.begin(), means.end()), mx = *std::max_element(means.begin(), means.end());
    printf("%s: median %.1f us [%.1f, %.1f] per call, total = %d (%s)\n", name, med, mn, mx, last, ok ? "exact" : "WRONG");
    if (!ok) exit(2);
    return med;
  };

  double a = time_kernel([&] { naive_atomic<<<grid_naive, THREADS>>>(d_total, N); }, "naive (one atomic per element)", (int)N);
  double b = time_kernel([&] { reduce_atomic<<<grid_red, THREADS>>>(d_total, N); }, "reduce (one atomic per CTA)", (int)N);
  printf("ratio naive / reduce = %.1f (median time)\n", a / b);
  printf("ALL CHECKS PASSED\n");
  return 0;
}

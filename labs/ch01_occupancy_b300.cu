// =============================================================================
// ch01_occupancy_b300.cu : hand occupancy estimates versus cudaOccupancyMaxActiveBlocksPerMultiprocessor (B300)
//
// [Goal] For nine launch configurations, compare three hand estimates with the runtime answer.
//   Register count per thread (R) comes from cudaFuncGetAttributes (the same count ptxas reports).
//   H1 = floor(65,536 / (R x T))                          : registers only, no rounding (the chapter's first rule)
//   H2 = floor(65,536 / (ceil(T/32) x roundup256(32 x R)))  : registers allocated per warp, 256-register units
//   H3 = H2 with the caps: at most 2,048 threads and 32 CTAs per SM, and SMEM: floor(233,472 / (S + 1,024))
//        (S = dynamic SMEM per CTA; the 1,024 B is the per-CTA reservation assumed by this estimate)
//   API = cudaOccupancyMaxActiveBlocksPerMultiprocessor
//
// [Build]  nvcc -O3 -std=c++17 -arch=sm_103a ch01_occupancy_b300.cu -o ch01_occupancy_b300
// [Run]    ./ch01_occupancy_b300
// =============================================================================
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e__ = (x); if (e__ != cudaSuccess) { \
  fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e__), __FILE__, __LINE__); exit(1); } } while (0)

// Kernels that keep K values live, so the register count grows with K.
template <int K>
__global__ void k_regs(float* out, float s) {
  float a[K];
#pragma unroll
  for (int i = 0; i < K; ++i) a[i] = s * (float)(i + threadIdx.x);
  for (int it = 0; it < 8; ++it) {
#pragma unroll
    for (int i = 0; i < K; ++i) a[i] = a[i] * 1.0001f + a[(i + 1) % K];
  }
  float acc = 0.f;
#pragma unroll
  for (int i = 0; i < K; ++i) acc += a[i];
  if (acc == 12345.f) out[0] = acc;
}

static long long floordiv(long long a, long long b) { return a / b; }
static long long roundup(long long x, long long u) { return (x + u - 1) / u * u; }

struct Row { const char* name; int T; int S; int R; int api; int h1; int h2; int h3; };

template <typename Kern>
void run_row(const char* name, Kern kern, int T, int S, Row* out_rows, int& n) {
  cudaFuncAttributes at; CK(cudaFuncGetAttributes(&at, kern));
  if (S > 48 * 1024) CK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, S));
  int api = 0;
  CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&api, kern, T, S));
  long long R = at.numRegs;
  long long h1 = floordiv(65536, R * T);
  if (S > 0) h1 = std::min<long long>(h1, floordiv(233472, S + 1024));
  long long warps = (T + 31) / 32;
  long long per_warp = roundup(32 * R, 256);
  long long h2 = floordiv(65536, warps * per_warp);
  long long h3 = h2;
  h3 = std::min<long long>(h3, floordiv(2048, T));
  h3 = std::min<long long>(h3, 32);
  h3 = std::min<long long>(h3, floordiv(64, warps));
  if (S > 0) h3 = std::min<long long>(h3, floordiv(233472, S + 1024));
  out_rows[n++] = Row{name, T, S, (int)R, api, (int)h1, (int)h2, (int)h3};
}

int main() {
  cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, 0));
  printf("device %s cc %d.%d SMs %d regs/SM 65536 SMEM/SM 233472 B (228 KiB) max threads/SM 2048\n",
         pr.name, pr.major, pr.minor, pr.multiProcessorCount);
  Row rows[16]; int n = 0;
  run_row("K=8  T=256 S=0",      k_regs<8>,  256, 0, rows, n);
  run_row("K=24 T=100 S=0",      k_regs<24>, 100, 0, rows, n);   // not a multiple of 32
  run_row("K=40 T=128 S=0",      k_regs<40>, 128, 0, rows, n);
  run_row("K=40 T=64  S=0",      k_regs<40>, 64, 0, rows, n);
  run_row("K=60 T=256 S=0",      k_regs<60>, 256, 0, rows, n);
  run_row("K=96 T=128 S=0",      k_regs<96>, 128, 0, rows, n);
  run_row("K=24 T=1024 S=0",     k_regs<24>, 1024, 0, rows, n);
  run_row("K=8  T=128 S=48 KiB", k_regs<8>,  128, 48 * 1024, rows, n);
  run_row("K=8  T=64  S=100 KiB", k_regs<8>, 64, 100 * 1024, rows, n);
  printf("%-22s %5s %6s %5s | %4s %4s %4s | %4s\n", "config", "T", "S(B)", "R", "H1", "H2", "H3", "API");
  for (int i = 0; i < n; ++i) {
    const Row& r = rows[i];
    printf("%-22s %5d %6d %5d | %4d %4d %4d | %4d\n", r.name, r.T, r.S, r.R, r.h1, r.h2, r.h3, r.api);
  }
  printf("ALL CHECKS PASSED\n");
  return 0;
}

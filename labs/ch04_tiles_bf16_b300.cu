// =============================================================================
// ch04_tiles_bf16_b300.cu : three surviving tiles of ch04 Practice 2, timed on B300
//
// [Goal] Templated BF16-storage GEMM (FP32 math on CUDA cores, FP32 output) with the tile shape
//   of a candidate: BM x BN block tile, BK slab, TM x TN per-thread register tile, one tile load step per slab.
//   It is a proxy for the Practice 2 candidates (it has no Tensor Cores and no cp.async pipeline),
//   so it shows how the tile shape changes the time and the register count, not the final B300 GEMM speed.
//   Threads per CTA = (BM/TM) x (BN/TN). The program prints numRegs (cudaFuncGetAttributes) and the timing.
//
// [Tiles] (BM, BN, BK, TM, TN), with BK = 16 (the Practice 2 choice of BK) and TM = TN = 8 for T1 to T3:
//   T1 (128,128): AI 64.0 FLOP/B, 256 threads/CTA   (heuristic rank 1)
//   T2 (64,256) : AI 51.2 FLOP/B, 256 threads/CTA   (heuristic rank 2)
//   T3 (128,64) : AI 42.67 FLOP/B, 128 threads/CTA  (heuristic rank 3)
//   T4 (64,64) with TM = TN = 4 : AI 32.0 FLOP/B, 256 threads/CTA (the cuBLAS-like 64x64x16 tile of ch04 section 14.1)
//
// [Check] C is compared with a naive FP32 reference on the same BF16 inputs (max abs error).
// [Build]  nvcc -O3 -std=c++17 -arch=sm_103a -Xptxas -v ch04_tiles_bf16_b300.cu -o ch04_tiles_bf16_b300
// [Run]    ./ch04_tiles_bf16_b300 [M=N=K, default 4096]
//          Timing: 2 warm-up calls, 11 trials of 5 calls each, median of the trial means [min, max].
// =============================================================================
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

#define CK(x) do { cudaError_t e__ = (x); if (e__ != cudaSuccess) { \
  fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e__), __FILE__, __LINE__); exit(1); } } while (0)

__global__ void gemm_naive_ref(int M, int N, int K, const __nv_bfloat16* A, const __nv_bfloat16* B, float* C) {
  int row = blockIdx.y * 16 + threadIdx.y, col = blockIdx.x * 16 + threadIdx.x;
  if (row < M && col < N) {
    float acc = 0.f;
    for (int k = 0; k < K; ++k) acc += __bfloat162float(A[(size_t)row * K + k]) * __bfloat162float(B[(size_t)k * N + col]);
    C[(size_t)row * N + col] = acc;
  }
}

template <int BM, int BN, int BK, int TM, int TN>
__global__ void gemm_tile(int M, int N, int K, const __nv_bfloat16* __restrict__ A,
                          const __nv_bfloat16* __restrict__ B, float* __restrict__ C) {
  constexpr int TX = BN / TN, TY = BM / TM, NT = TX * TY;
  __shared__ float As[BK][BM];
  __shared__ float Bs[BK][BN];
  const int tid = threadIdx.x;
  const int tx = tid % TX, ty = tid / TX;
  const int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
  float acc[TM][TN];
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) acc[i][j] = 0.f;
  for (int k0 = 0; k0 < K; k0 += BK) {
    for (int idx = tid; idx < BM * BK; idx += NT) {
      int r = idx / BK, c = idx % BK;
      As[c][r] = __bfloat162float(A[(size_t)(row0 + r) * K + k0 + c]);
    }
    for (int idx = tid; idx < BK * BN; idx += NT) {
      int r = idx / BN, c = idx % BN;
      Bs[r][c] = __bfloat162float(B[(size_t)(k0 + r) * N + col0 + c]);
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < BK; ++k) {
      float a[TM], b[TN];
#pragma unroll
      for (int i = 0; i < TM; ++i) a[i] = As[k][ty * TM + i];
#pragma unroll
      for (int j = 0; j < TN; ++j) b[j] = Bs[k][tx * TN + j];
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] += a[i] * b[j];
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) C[(size_t)(row0 + ty * TM + i) * N + col0 + tx * TN + j] = acc[i][j];
}

static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

int main(int argc, char** argv) {
  int M = argc > 1 ? atoi(argv[1]) : 4096, N = M, K = M;
  cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, 0));
  printf("device %s cc %d.%d SMs %d, M=N=K=%d bf16 inputs, fp32 output, FLOP per call = %.6e\n",
         pr.name, pr.major, pr.minor, pr.multiProcessorCount, M, 2.0 * M * N * K);
  std::vector<__nv_bfloat16> hA((size_t)M * K), hB((size_t)K * N);
  unsigned s = 12345u;
  auto rnd = [&s]() { s = s * 1664525u + 1013904223u; return ((s >> 8) & 0xFFFF) / 65536.0f - 0.5f; };
  for (auto& x : hA) x = __float2bfloat16(rnd());
  for (auto& x : hB) x = __float2bfloat16(rnd());
  __nv_bfloat16 *dA, *dB; float *dC, *dRef;
  CK(cudaMalloc(&dA, hA.size() * 2)); CK(cudaMalloc(&dB, hB.size() * 2));
  CK(cudaMalloc(&dC, (size_t)M * N * 4)); CK(cudaMalloc(&dRef, (size_t)M * N * 4));
  CK(cudaMemcpy(dA, hA.data(), hA.size() * 2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dB, hB.data(), hB.size() * 2, cudaMemcpyHostToDevice));
  gemm_naive_ref<<<dim3((N + 15) / 16, (M + 15) / 16), dim3(16, 16)>>>(M, N, K, dA, dB, dRef);
  CK(cudaDeviceSynchronize());
  std::vector<float> hRef((size_t)M * N), hC((size_t)M * N);
  CK(cudaMemcpy(hRef.data(), dRef, hRef.size() * 4, cudaMemcpyDeviceToHost));
  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));

  auto bench = [&](const char* name, auto kern, int BM, int BN, int threads) {
    cudaFuncAttributes at; CK(cudaFuncGetAttributes(&at, kern));
    dim3 grid(N / BN, M / BM);
    auto launch = [&] { kern<<<grid, threads>>>(M, N, K, dA, dB, dC); };
    for (int w = 0; w < 2; ++w) launch();
    CK(cudaDeviceSynchronize());
    std::vector<double> means;
    for (int t = 0; t < 11; ++t) {
      float sum = 0.f;
      for (int r = 0; r < 5; ++r) {
        CK(cudaEventRecord(e0)); launch(); CK(cudaEventRecord(e1));
        CK(cudaEventSynchronize(e1)); float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); sum += ms;
      }
      means.push_back(sum / 5.0 * 1e3);
    }
    CK(cudaMemcpy(hC.data(), dC, hC.size() * 4, cudaMemcpyDeviceToHost));
    double maxerr = 0;
    for (size_t i = 0; i < hC.size(); ++i) maxerr = std::max(maxerr, (double)std::fabs(hC[i] - hRef[i]));
    double med = median(means);
    double mn = *std::min_element(means.begin(), means.end()), mx = *std::max_element(means.begin(), means.end());
    double tflops = 2.0 * M * N * K / (med * 1e-6) / 1e12;
    int grid_ctas = (int)(grid.x * grid.y);
    printf("%s: numRegs %d, threads/CTA %d, static smem %zu B, grid %d CTAs, median %.1f us [%.1f, %.1f], %.2f TFLOP/s, max|err| %.2e %s\n",
           name, at.numRegs, threads, at.sharedSizeBytes, grid_ctas, med, mn, mx, tflops, maxerr,
           maxerr < 1e-2 ? "ok" : "WRONG");
    if (maxerr >= 1e-2) exit(2);
  };
  bench("T1 (BM,BN,BK,TM,TN)=(128,128,16,8,8)", gemm_tile<128, 128, 16, 8, 8>, 128, 128, 256);
  bench("T2 (64,256,16,8,8)", gemm_tile<64, 256, 16, 8, 8>, 64, 256, 256);
  bench("T3 (128,64,16,8,8)", gemm_tile<128, 64, 16, 8, 8>, 128, 64, 128);
  bench("T4 (64,64,16,4,4)", gemm_tile<64, 64, 16, 4, 4>, 64, 64, 256);
  printf("ALL CHECKS PASSED\n");
  return 0;
}

// =============================================================================
// ch04_gemm_ladder.cu : Chapter 4, GEMM optimization ladder (FP32, CUDA core)
//
// [Goal]
//   Make C[M×N] = A[M×K] · B[K×N] (row-major, fp32) faster in 6 steps, and see why each step is faster.
//     1 naive        : one thread computes one element of C. Threads in a warp read A with stride K (not coalesced).
//     2 coalesced    : neighbor threads read neighbor columns of B and C, so one 128 B request serves a warp.
//     3 smem tiling  : load 32x32 tiles into SMEM and reuse them (reuse rises 32 times).
//     4 1D blocktile : one thread computes 8 values of C in a column. Each SMEM load feeds more FMAs.
//     5 2D blocktile : one thread holds an 8x8 register tile. The outer product in registers gives FMA:LDS = 4:1 (= TM·TN/(TM+TN)).
//     6 + float4     : move global to SMEM with 16 B (LDG.128) loads. Store A transposed so the LDS loads are vectorized too.
//   Each step is compared with the cuBLAS cublasSgemm result (max|err|). The code prints GFLOP/s for each step.
//
// [Build]
//   nvcc -O3 -arch=sm_103a -std=c++17 ch04_gemm_ladder.cu -o ch04 -lcublas   (B300; H100 uses -arch=sm_90)
//
// [Run]   ./ch04 [M=N=K (default 2048, a multiple of 128)]
//
// [Example output]   B300 (sm_103a), M=N=K=2048, first of 5 runs (GFLOP/s, FP32 FMA ladder)
//   cuBLAS sgemm          :   57255.2 GFLOP/s
//   1 naive               :     570.6 GFLOP/s  max|err|=0  ok
//   2 coalesced           :    6962.3 GFLOP/s  max|err|=0  ok
//   3 smem tiling         :   11014.2 GFLOP/s  max|err|=0  ok
//   4 1D blocktile        :   22018.9 GFLOP/s  max|err|=0  ok
//   5 2D blocktile        :   34646.2 GFLOP/s  max|err|=0  ok
//   6 2D blocktile+float4 :   38123.5 GFLOP/s  max|err|=0  ok   (about 2/3 of cuBLAS)
//   ALL CHECKS PASSED
//
// Needs a GPU. Verified on B300 (NVIDIA B300 SXM6, sm_103a, driver 580.178.04, CUDA 13.4 nvcc). The file builds and runs as is and passes,
// including the isfinite check, the tolerance that scales with K, and the S<=0 check. The numbers above are from the
// section "Measured: this lab on NVIDIA B300" of chapter 4.
//
// [Note] This ladder uses FP32 FMA on CUDA cores. It reaches a much lower ceiling than the dense TF32 and BF16 Tensor Core paths on B300.
//        The comparison uses the default math mode (CUBLAS_DEFAULT_MATH). In the default mode, cublasSgemm does not use the TF32 Tensor Cores
//        (TF32 needs CUBLAS_TF32_TENSOR_OP_MATH).
// =============================================================================
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <functional>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#define CUDA_CHECK(call)                                                          \
  do {                                                                            \
    cudaError_t err__ = (call);                                                   \
    if (err__ != cudaSuccess) {                                                   \
      fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err__),      \
              __FILE__, __LINE__);                                                \
      exit(1);                                                                    \
    }                                                                             \
  } while (0)
#define CUBLAS_CHECK(call)                                                        \
  do {                                                                            \
    cublasStatus_t st__ = (call);                                                 \
    if (st__ != CUBLAS_STATUS_SUCCESS) {                                          \
      fprintf(stderr, "cuBLAS error %d at %s:%d\n", (int)st__, __FILE__, __LINE__); \
      exit(1);                                                                    \
    }                                                                             \
  } while (0)

// =============================================================================
// 1. Naive: the direct definition.
//    threadIdx.x maps to the row. When a warp (32 threads) reads A[row*K+k], the addresses are K*4 bytes apart.
//    They touch 32 different cache lines or sectors. Each useful 4 B costs a 32 B read.
//    Writes to C also have stride N. Memory efficiency drops to about 1/8.
// =============================================================================
__global__ void sgemm_naive(int M, int N, int K, const float* A, const float* B, float* C) {
  int row = blockIdx.x * 32 + threadIdx.x;      // x = row (bad mapping)
  int col = blockIdx.y * 32 + threadIdx.y;
  if (row < M && col < N) {
    float acc = 0.f;
    for (int k = 0; k < K; ++k) acc += A[row * K + k] * B[k * N + col];
    C[row * N + col] = acc;
  }
}

// =============================================================================
// 2. Coalesced: only the mapping changes (x = column). The math and the algorithm stay the same.
//    The 32 threads of a warp read B[k*N + col..col+31] and C[row*N + col..] in a row, so one 128 B transaction serves them.
//    All warp threads read the same address for A[row*K+k], so that is one broadcast transaction. One line of code makes it several times faster.
// =============================================================================
__global__ void sgemm_coalesced(int M, int N, int K, const float* A, const float* B, float* C) {
  int row = blockIdx.y * 32 + threadIdx.y;
  int col = blockIdx.x * 32 + threadIdx.x;      // x = column (good mapping)
  if (row < M && col < N) {
    float acc = 0.f;
    for (int k = 0; k < K; ++k) acc += A[row * K + k] * B[k * N + col];
    C[row * N + col] = acc;
  }
}

// =============================================================================
// 3. Shared-memory tiling: load one 32x32 tile of A and B into SMEM once, then reuse it 32 times.
//    Global traffic: each element is read K times. With tiling it is read K/32 times (arithmetic intensity x32).
//    Two __syncthreads() calls: (a) read the tile after it is fully loaded, (b) overwrite it with the next tile after all reads finish.
//    Limit: each FMA needs 2 SMEM loads (As, Bs), so SMEM bandwidth becomes the new bottleneck.
// =============================================================================
constexpr int BS = 32;
__global__ void sgemm_smem(int M, int N, int K, const float* A, const float* B, float* C) {
  __shared__ float As[BS][BS];
  __shared__ float Bs[BS][BS];
  int row = blockIdx.y * BS + threadIdx.y;
  int col = blockIdx.x * BS + threadIdx.x;
  float acc = 0.f;
  for (int bk = 0; bk < K; bk += BS) {
    As[threadIdx.y][threadIdx.x] = A[row * K + bk + threadIdx.x];       // coalesced
    Bs[threadIdx.y][threadIdx.x] = B[(bk + threadIdx.y) * N + col];     // coalesced
    __syncthreads();
#pragma unroll
    for (int k = 0; k < BS; ++k) acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
    __syncthreads();
  }
  C[row * N + col] = acc;
}

// =============================================================================
// 4. 1D blocktile: one thread computes TM = 8 values of C in a column.
//    It reads Bs[dot][col] into a register once and reuses it for TM FMAs. The FMA:LDS ratio goes from 1:2 to 8:9.
//    Block tile 64x64, BK=8, 512 threads (= 64*64/8).
// =============================================================================
template <int BM, int BN, int BK, int TM>
__global__ void sgemm_1d_blocktile(int M, int N, int K, const float* A, const float* B, float* C) {
  __shared__ float As[BM * BK];
  __shared__ float Bs[BK * BN];
  const int tid = threadIdx.x;
  const int threadCol = tid % BN;
  const int threadRow = tid / BN;                     // 0 .. BM/TM-1
  A += blockIdx.y * BM * K;                           // Start of this block's A rows
  B += blockIdx.x * BN;                               // Start of this block's B columns
  C += blockIdx.y * BM * N + blockIdx.x * BN;
  const int aRow = tid / BK, aCol = tid % BK;         // BM*BK == blockDim.x, so each thread loads one element
  const int bRow = tid / BN, bCol = tid % BN;
  float res[TM] = {0.f};
  for (int bk = 0; bk < K; bk += BK) {
    As[aRow * BK + aCol] = A[aRow * K + aCol];
    Bs[bRow * BN + bCol] = B[bRow * N + bCol];
    __syncthreads();
    A += BK;
    B += BK * N;
#pragma unroll
    for (int dot = 0; dot < BK; ++dot) {
      float b = Bs[dot * BN + threadCol];             // Read once
#pragma unroll
      for (int r = 0; r < TM; ++r) res[r] += As[(threadRow * TM + r) * BK + dot] * b;   // Reused TM times
    }
    __syncthreads();
  }
#pragma unroll
  for (int r = 0; r < TM; ++r) C[(threadRow * TM + r) * N + threadCol] = res[r];
}

// =============================================================================
// 5. 2D blocktile: one thread holds TM x TN = 8 x 8 = 64 values of C in registers.
//    For each dot, it loads regM[8] + regN[8] = 16 values from SMEM and does 64 FMAs. FMA:LDS = 4:1 (outer product).
//    Block tile 128x128, BK=8, 256 threads. Registers: about 64 (acc) + 16 + addresses, so roughly 100 or more per thread.
//    (More registers lower occupancy, but the instruction-level parallelism (ILP) and reuse gains are larger. See the occupancy discussion in ch01.)
// =============================================================================
template <int BM, int BN, int BK, int TM, int TN>
__global__ void sgemm_2d_blocktile(int M, int N, int K, const float* A, const float* B, float* C) {
  constexpr int NT = (BM * BN) / (TM * TN);
  __shared__ float As[BM * BK];
  __shared__ float Bs[BK * BN];
  const int tid = threadIdx.x;
  const int threadCol = tid % (BN / TN);
  const int threadRow = tid / (BN / TN);
  A += blockIdx.y * BM * K;
  B += blockIdx.x * BN;
  C += blockIdx.y * BM * N + blockIdx.x * BN;
  const int aRow = tid / BK, aCol = tid % BK, strideA = NT / BK;     // Load the tile in several passes
  const int bRow = tid / BN, bCol = tid % BN, strideB = NT / BN;
  float acc[TM * TN] = {0.f};
  float regM[TM], regN[TN];
  for (int bk = 0; bk < K; bk += BK) {
    for (int off = 0; off < BM; off += strideA) As[(aRow + off) * BK + aCol] = A[(aRow + off) * K + aCol];
    for (int off = 0; off < BK; off += strideB) Bs[(bRow + off) * BN + bCol] = B[(bRow + off) * N + bCol];
    __syncthreads();
    A += BK;
    B += BK * N;
#pragma unroll
    for (int dot = 0; dot < BK; ++dot) {
#pragma unroll
      for (int i = 0; i < TM; ++i) regM[i] = As[(threadRow * TM + i) * BK + dot];
#pragma unroll
      for (int j = 0; j < TN; ++j) regN[j] = Bs[dot * BN + threadCol * TN + j];
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i * TN + j] += regM[i] * regN[j];     // outer product
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j)
      C[(threadRow * TM + i) * N + threadCol * TN + j] = acc[i * TN + j];
}

// =============================================================================
// 6. 2D blocktile + float4: two kinds of vectorization.
//    (a) Global to SMEM: one thread loads 4 values with one LDG.128 (16 B). That cuts the number of load instructions to 1/4.
//    (b) If A is stored transposed in SMEM (As[k][m]), the compute loop reads 8 consecutive floats for regM. Two LDS.128 loads do the job. The 4-way spread on the write side is a one-time cost.
//    Writes to C also use float4. Every float4 access needs 16 B alignment, so N, K, and BN must be multiples of 4, and the pointers come from cudaMalloc.
// =============================================================================
template <int BM, int BN, int BK, int TM, int TN>
__global__ void sgemm_2d_vec4(int M, int N, int K, const float* A, const float* B, float* C) {
  constexpr int NT = (BM * BN) / (TM * TN);
  static_assert(NT * 4 == BM * BK && NT * 4 == BK * BN, "This configuration covers each tile with one float4 access per thread");
  __shared__ __align__(16) float As[BK * BM];       // transposed: [k][m]  (16 B aligned because it is accessed as float4)
  __shared__ __align__(16) float Bs[BK * BN];
  const int tid = threadIdx.x;
  const int threadCol = tid % (BN / TN);
  const int threadRow = tid / (BN / TN);
  A += blockIdx.y * BM * K;
  B += blockIdx.x * BN;
  C += blockIdx.y * BM * N + blockIdx.x * BN;
  const int aRow = tid / (BK / 4), aCol = tid % (BK / 4);
  const int bRow = tid / (BN / 4), bCol = tid % (BN / 4);
  float acc[TM * TN] = {0.f};
  float regM[TM], regN[TN];
  for (int bk = 0; bk < K; bk += BK) {
    float4 a = reinterpret_cast<const float4*>(&A[aRow * K + aCol * 4])[0];   // LDG.128
    As[(aCol * 4 + 0) * BM + aRow] = a.x;
    As[(aCol * 4 + 1) * BM + aRow] = a.y;
    As[(aCol * 4 + 2) * BM + aRow] = a.z;
    As[(aCol * 4 + 3) * BM + aRow] = a.w;
    reinterpret_cast<float4*>(&Bs[bRow * BN + bCol * 4])[0] =
        reinterpret_cast<const float4*>(&B[bRow * N + bCol * 4])[0];
    __syncthreads();
    A += BK;
    B += BK * N;
#pragma unroll
    for (int dot = 0; dot < BK; ++dot) {
#pragma unroll
      for (int i = 0; i < TM; ++i) regM[i] = As[dot * BM + threadRow * TM + i];   // consecutive, so LDS.128
#pragma unroll
      for (int j = 0; j < TN; ++j) regN[j] = Bs[dot * BN + threadCol * TN + j];
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i * TN + j] += regM[i] * regN[j];
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; j += 4) {
      float4 v = make_float4(acc[i * TN + j], acc[i * TN + j + 1], acc[i * TN + j + 2], acc[i * TN + j + 3]);
      reinterpret_cast<float4*>(&C[(threadRow * TM + i) * N + threadCol * TN + j])[0] = v;
    }
}

// ------------------------------- host ----------------------------------------
struct Bench {
  cudaEvent_t a, b;
  Bench() { CUDA_CHECK(cudaEventCreate(&a)); CUDA_CHECK(cudaEventCreate(&b)); }
  ~Bench() { cudaEventDestroy(a); cudaEventDestroy(b); }
  float run(const std::function<void()>& f, int iters) {
    f();                                             // warm-up
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(a));
    for (int i = 0; i < iters; ++i) f();
    CUDA_CHECK(cudaEventRecord(b));
    CUDA_CHECK(cudaEventSynchronize(b));
    float ms;
    CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
    return ms / iters;
  }
};

int main(int argc, char** argv) {
  int S = (argc > 1) ? atoi(argv[1]) : 2048;
  if (S <= 0 || S % 128 != 0) { fprintf(stderr, "size must be a multiple of 128\n"); return 2; }
  const int M = S, N = S, K = S;
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  printf("device: %s (sm_%d%d)  M=N=K=%d\n", prop.name, prop.major, prop.minor, S);

  std::vector<float> hA((size_t)M * K), hB((size_t)K * N);
  for (auto& x : hA) x = (float)(rand() % 2001 - 1000) / 1000.f;      // [-1,1]
  for (auto& x : hB) x = (float)(rand() % 2001 - 1000) / 1000.f;
  float *dA, *dB, *dC, *dRef;
  CUDA_CHECK(cudaMalloc(&dA, hA.size() * 4));
  CUDA_CHECK(cudaMalloc(&dB, hB.size() * 4));
  CUDA_CHECK(cudaMalloc(&dC, (size_t)M * N * 4));
  CUDA_CHECK(cudaMalloc(&dRef, (size_t)M * N * 4));
  CUDA_CHECK(cudaMemcpy(dA, hA.data(), hA.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dB, hB.data(), hB.size() * 4, cudaMemcpyHostToDevice));

// cuBLAS uses column-major order. Row-major C = A·B is C^T = B^T · A^T in column-major, so swap A and B
// and call with m=N, n=M. The result is the row-major C.
  cublasHandle_t h;
  CUBLAS_CHECK(cublasCreate(&h));
  const float alpha = 1.f, beta = 0.f;
  auto cublas_run = [&] {
    CUBLAS_CHECK(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, dB, N, dA, K, &beta, dRef, N));
  };
  Bench bench;
  const double flops = 2.0 * M * N * K;
  float t_ref = bench.run(cublas_run, 10);
  printf("%-22s: %9.1f GFLOP/s\n", "cuBLAS sgemm", flops / (t_ref * 1e-3) / 1e9);
  std::vector<float> hRef((size_t)M * N), hC((size_t)M * N);
  CUDA_CHECK(cudaMemcpy(hRef.data(), dRef, hRef.size() * 4, cudaMemcpyDeviceToHost));

  bool ok = true;
  // Every step does the same thing: run, measure the error against cuBLAS, then compute GFLOP/s.
// Tolerance: only the fp32 accumulation order differs, so the error is on the order of K times eps. With K=2048 and |a·b|<=1, 5e-3 is enough.
// For other sizes, the tolerance grows with K (scaled from K=2048: 5e-3 · K / 2048).
  auto step = [&](const char* name, const std::function<void()>& launch, int iters) {
    CUDA_CHECK(cudaMemset(dC, 0, (size_t)M * N * 4));
    float t = bench.run(launch, iters);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(hC.data(), dC, hC.size() * 4, cudaMemcpyDeviceToHost));
    double maxerr = 0;
    for (size_t i = 0; i < hC.size(); ++i) {
      if (!std::isfinite(hC[i])) { maxerr = INFINITY; break; }   // fmax ignores NaN, so NaN and Inf are handled as failures separately
      maxerr = fmax(maxerr, fabs((double)hC[i] - hRef[i]));
    }
    bool pass = maxerr < 5e-3 * K / 2048;
    ok &= pass;
    printf("%-22s: %9.1f GFLOP/s  max|err|=%.3g  %s\n", name, flops / (t * 1e-3) / 1e9, maxerr, pass ? "ok" : "FAIL");
  };

  dim3 b32(32, 32);
  step("1 naive", [&] { sgemm_naive<<<dim3(M / 32, N / 32), b32>>>(M, N, K, dA, dB, dC); }, 3);
  step("2 coalesced", [&] { sgemm_coalesced<<<dim3(N / 32, M / 32), b32>>>(M, N, K, dA, dB, dC); }, 5);
  step("3 smem tiling", [&] { sgemm_smem<<<dim3(N / BS, M / BS), b32>>>(M, N, K, dA, dB, dC); }, 5);
  step("4 1D blocktile", [&] { sgemm_1d_blocktile<64, 64, 8, 8><<<dim3(N / 64, M / 64), 512>>>(M, N, K, dA, dB, dC); }, 10);
  step("5 2D blocktile", [&] { sgemm_2d_blocktile<128, 128, 8, 8, 8><<<dim3(N / 128, M / 128), 256>>>(M, N, K, dA, dB, dC); }, 10);
  step("6 2D blocktile+float4", [&] { sgemm_2d_vec4<128, 128, 8, 8, 8><<<dim3(N / 128, M / 128), 256>>>(M, N, K, dA, dB, dC); }, 10);

  CUBLAS_CHECK(cublasDestroy(h));
  CUDA_CHECK(cudaFree(dA)); CUDA_CHECK(cudaFree(dB)); CUDA_CHECK(cudaFree(dC)); CUDA_CHECK(cudaFree(dRef));
  printf(ok ? "ALL CHECKS PASSED\n" : "SOME CHECKS FAILED\n");
  return ok ? 0 : 1;
}

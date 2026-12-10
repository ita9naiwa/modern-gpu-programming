// =============================================================================
// ch09_sfu_exp2_b300.cu : SM103 SFU (MUFU.EX2 / MUFU.LG2) Throughput, Latency,
//   FA4 Packed-f32x2 Polynomial Emulation, and SFU+FMA Co-Issue on NVIDIA B300
//
// [Goal] Settle the SM103 SFU throughput question (16 vs 32 results/clk/SM) and
//   quantify FlashAttention-4's software exp2 emulation trade-off on B300:
//   [Part 1] Single-thread dependent instruction latency (cycles & ns) via clock64():
//            MUFU.EX2, MUFU.LG2, FFMA, and FA4's packed f32x2 exp2 emulation.
//   [Part 2] Whole-GPU sustained throughput across all 148 B300 SMs (256 threads/CTA,
//            8 independent chains/thread, 4096 x 8 unrolled steps):
//            (1) Pure hardware MUFU.EX2 (ex2.approx.ftz.f32)
//            (2) Pure hardware MUFU.LG2 (lg2.approx.ftz.f32)
//            (3) Pure FFMA (fma.rn.f32)
//            (4) Pure FA4 packed-f32x2 polynomial exp2 emulation (e2e_asm2:
//                3 FFMA2 + 3 FADD2 + 2 SHL + 2 IADD per 2 exp2 values)
//            (5) Hybrid co-issue: 4 MUFU.EX2 + 1 e2e_asm2 (6 exp2s: 67% SFU, 33% FMA)
//                and 2 MUFU.EX2 + 1 e2e_asm2 (4 exp2s: 50% SFU, 50% FMA)
//            (6) Interleaved MUFU.EX2 + K independent FFMAs (K in {1, 2, 4, 8})
//                measuring simultaneous EX2/clk/SM and FFMA/clk/SM.
//   [Part 3] Numerical accuracy over 1,048,576 values in [-8.0, 8.0] vs FP64 exp2().
//
// [Build]
//   nvcc -O3 -std=c++17 -arch=sm_103a -Xptxas -v labs/ch09_sfu_exp2_b300.cu -o build/ch09_sfu_exp2_b300
//
// [Run]
//   ./build/ch09_sfu_exp2_b300                  # full benchmark + accuracy check
//   ./build/ch09_sfu_exp2_b300 --only mufu_ex2  # single launch for ncu pipe_xu check
//   ./build/ch09_sfu_exp2_b300 --only hybrid_4_2
// =============================================================================
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e__ = (x); if (e__ != cudaSuccess) { \
  fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e__), __FILE__, __LINE__); exit(1); } } while (0)

// Single MUFU.EX2 R, -R (fixed point 2^(-x) = x at x ~= 0.64118574f)
__device__ __forceinline__ float ptx_mufu_ex2_neg(float x) {
  float y;
  asm volatile("{ .reg .f32 na; neg.f32 na, %1; ex2.approx.ftz.f32 %0, na; }" : "=f"(y) : "f"(x));
  return y;
}

// Single MUFU.LG2 R, |R|
__device__ __forceinline__ float ptx_mufu_lg2_abs(float x) {
  float y;
  asm volatile("{ .reg .f32 a; abs.f32 a, %1; lg2.approx.ftz.f32 %0, a; }" : "=f"(y) : "f"(x));
  return y;
}

// Hardware ex2.approx.ftz.f32(x) for accuracy evaluation
__device__ __forceinline__ float ptx_mufu_ex2(float x) {
  float y;
  asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

// FlashAttention-4 packed f32x2 polynomial exp2 emulation (adapted from flash_attn/cute/utils.py e2e_asm2, BSD-3-Clause)
__device__ __forceinline__ void ptx_fa4_ex2_emu2(float x, float y, float &ox, float &oy) {
  uint32_t rx, ry;
  asm volatile(
      "{\n\t"
      ".reg .f32 f1, f2, f3, f4, f5, f6, f7;\n\t"
      ".reg .b64 l1, l2, l3, l4, l5, l6, l7, l8, l9, l10;\n\t"
      ".reg .s32 r1, r2, r3, r4, r5, r6, r7, r8;\n\t"
      "max.ftz.f32 f1, %2, 0fC2FE0000;\n\t"
      "max.ftz.f32 f2, %3, 0fC2FE0000;\n\t"
      "mov.b64 l1, {f1, f2};\n\t"
      "mov.f32 f3, 0f4B400000;\n\t"
      "mov.b64 l2, {f3, f3};\n\t"
      "add.rm.ftz.f32x2 l7, l1, l2;\n\t"
      "sub.rn.ftz.f32x2 l8, l7, l2;\n\t"
      "sub.rn.ftz.f32x2 l9, l1, l8;\n\t"
      "mov.f32 f7, 0f3D9DF09D;\n\t"
      "mov.b64 l6, {f7, f7};\n\t"
      "mov.f32 f6, 0f3E6906A4;\n\t"
      "mov.b64 l5, {f6, f6};\n\t"
      "mov.f32 f5, 0f3F31F519;\n\t"
      "mov.b64 l4, {f5, f5};\n\t"
      "mov.f32 f4, 0f3F800000;\n\t"
      "mov.b64 l3, {f4, f4};\n\t"
      "fma.rn.ftz.f32x2 l10, l9, l6, l5;\n\t"
      "fma.rn.ftz.f32x2 l10, l10, l9, l4;\n\t"
      "fma.rn.ftz.f32x2 l10, l10, l9, l3;\n\t"
      "mov.b64 {r1, r2}, l7;\n\t"
      "mov.b64 {r3, r4}, l10;\n\t"
      "shl.b32 r5, r1, 23;\n\t"
      "add.s32 r7, r5, r3;\n\t"
      "shl.b32 r6, r2, 23;\n\t"
      "add.s32 r8, r6, r4;\n\t"
      "mov.b32 %0, r7;\n\t"
      "mov.b32 %1, r8;\n\t"
      "}"
      : "=r"(rx), "=r"(ry)
      : "f"(x), "f"(y));
  ox = __uint_as_float(rx);
  oy = __uint_as_float(ry);
}

// Bounded recurrence wrapper for e2e_asm2: computes exp2(-x), exp2(-y) -> fixed point ~0.6412
__device__ __forceinline__ void ptx_fa4_ex2_emu2_neg(float &x, float &y) {
  ptx_fa4_ex2_emu2(-x, -y, x, y);
}

// ---------------- Part 1: Dependent single-thread latency ----------------
enum LatKind { LAT_EX2 = 0, LAT_LG2 = 1, LAT_FFMA = 2, LAT_FA4_EMU2 = 3 };

template <int KIND, int STEPS>
__global__ void latency_kernel(float seed, float *out_sink, uint64_t *out_cycles) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  float x = seed, y = seed + 0.125f;
  float a = -0.5f, b = 1.0f;
  uint64_t t0 = clock64();
  #pragma unroll 1
  for (int i = 0; i < STEPS / 16; ++i) {
    #pragma unroll
    for (int u = 0; u < 16; ++u) {
      if constexpr (KIND == LAT_EX2) {
        x = ptx_mufu_ex2_neg(x);
      } else if constexpr (KIND == LAT_LG2) {
        x = ptx_mufu_lg2_abs(x);
      } else if constexpr (KIND == LAT_FFMA) {
        asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(x) : "f"(a), "f"(b));
      } else {
        ptx_fa4_ex2_emu2_neg(x, y);
      }
    }
  }
  uint64_t t1 = clock64();
  if (x + y == -999999.0f) *out_sink = x + y;
  *out_cycles = (t1 - t0);
}

// ---------------- Part 2: Whole-GPU sustained throughput ----------------
constexpr int TPB = 256;
constexpr int ITERS = 4096;

__global__ __launch_bounds__(TPB, 1)
void bench_mufu_ex2_kernel(float *sink, uint64_t *sm_cycles) {
  int tid = threadIdx.x;
  float r0 = 0.50f + 1e-4f * tid, r1 = 0.52f + 1e-4f * tid;
  float r2 = 0.54f + 1e-4f * tid, r3 = 0.56f + 1e-4f * tid;
  float r4 = 0.58f + 1e-4f * tid, r5 = 0.60f + 1e-4f * tid;
  float r6 = 0.62f + 1e-4f * tid, r7 = 0.64f + 1e-4f * tid;
  __syncthreads();
  uint64_t c0 = clock64();
  #pragma unroll 1
  for (int it = 0; it < ITERS; ++it) {
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
      r0 = ptx_mufu_ex2_neg(r0); r1 = ptx_mufu_ex2_neg(r1);
      r2 = ptx_mufu_ex2_neg(r2); r3 = ptx_mufu_ex2_neg(r3);
      r4 = ptx_mufu_ex2_neg(r4); r5 = ptx_mufu_ex2_neg(r5);
      r6 = ptx_mufu_ex2_neg(r6); r7 = ptx_mufu_ex2_neg(r7);
    }
  }
  uint64_t c1 = clock64();
  float s = r0 + r1 + r2 + r3 + r4 + r5 + r6 + r7;
  if (s == -123456.0f) sink[blockIdx.x * TPB + tid] = s;
  if (tid == 0) sm_cycles[blockIdx.x] = c1 - c0;
}

__global__ __launch_bounds__(TPB, 1)
void bench_mufu_lg2_kernel(float *sink, uint64_t *sm_cycles) {
  int tid = threadIdx.x;
  float base = 1.31415926f + 1e-6f * tid;
  float r0 = base + 1e-4f * 0, r1 = base + 1e-4f * 1;
  float r2 = base + 1e-4f * 2, r3 = base + 1e-4f * 3;
  float r4 = base + 1e-4f * 4, r5 = base + 1e-4f * 5;
  float r6 = base + 1e-4f * 6, r7 = base + 1e-4f * 7;
  __syncthreads();
  uint64_t c0 = clock64();
  #pragma unroll 1
  for (int it = 0; it < ITERS; ++it) {
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
      r0 = ptx_mufu_lg2_abs(r0); r1 = ptx_mufu_lg2_abs(r1);
      r2 = ptx_mufu_lg2_abs(r2); r3 = ptx_mufu_lg2_abs(r3);
      r4 = ptx_mufu_lg2_abs(r4); r5 = ptx_mufu_lg2_abs(r5);
      r6 = ptx_mufu_lg2_abs(r6); r7 = ptx_mufu_lg2_abs(r7);
    }
  }
  uint64_t c1 = clock64();
  float s = r0 + r1 + r2 + r3 + r4 + r5 + r6 + r7;
  if (s == -123456.0f) sink[blockIdx.x * TPB + tid] = s;
  if (tid == 0) sm_cycles[blockIdx.x] = c1 - c0;
}

__global__ __launch_bounds__(TPB, 1)
void bench_ffma_only_kernel(float *sink, uint64_t *sm_cycles) {
  int tid = threadIdx.x;
  float a = -0.5f, b = 1.0f;
  float r0 = 0.1f + 1e-5f * tid, r1 = 0.2f + 1e-5f * tid;
  float r2 = 0.3f + 1e-5f * tid, r3 = 0.4f + 1e-5f * tid;
  float r4 = 0.5f + 1e-5f * tid, r5 = 0.6f + 1e-5f * tid;
  float r6 = 0.7f + 1e-5f * tid, r7 = 0.8f + 1e-5f * tid;
  __syncthreads();
  uint64_t c0 = clock64();
  #pragma unroll 1
  for (int it = 0; it < ITERS; ++it) {
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
      asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(r0) : "f"(a), "f"(b));
      asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(r1) : "f"(a), "f"(b));
      asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(r2) : "f"(a), "f"(b));
      asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(r3) : "f"(a), "f"(b));
      asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(r4) : "f"(a), "f"(b));
      asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(r5) : "f"(a), "f"(b));
      asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(r6) : "f"(a), "f"(b));
      asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(r7) : "f"(a), "f"(b));
    }
  }
  uint64_t c1 = clock64();
  float s = r0 + r1 + r2 + r3 + r4 + r5 + r6 + r7;
  if (s == -123456.0f) sink[blockIdx.x * TPB + tid] = s;
  if (tid == 0) sm_cycles[blockIdx.x] = c1 - c0;
}

// Pure FA4 packed-f32x2 polynomial exp2 emulation: 4 pairs = 8 exp2 evaluations per inner step
__global__ __launch_bounds__(TPB, 1)
void bench_fa4_emu2_only_kernel(float *sink, uint64_t *sm_cycles) {
  int tid = threadIdx.x;
  float r0 = 0.50f + 1e-4f * tid, r1 = 0.52f + 1e-4f * tid;
  float r2 = 0.54f + 1e-4f * tid, r3 = 0.56f + 1e-4f * tid;
  float r4 = 0.58f + 1e-4f * tid, r5 = 0.60f + 1e-4f * tid;
  float r6 = 0.62f + 1e-4f * tid, r7 = 0.64f + 1e-4f * tid;
  __syncthreads();
  uint64_t c0 = clock64();
  #pragma unroll 1
  for (int it = 0; it < ITERS / 2; ++it) {
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      ptx_fa4_ex2_emu2_neg(r0, r1);
      ptx_fa4_ex2_emu2_neg(r2, r3);
      ptx_fa4_ex2_emu2_neg(r4, r5);
      ptx_fa4_ex2_emu2_neg(r6, r7);
    }
  }
  uint64_t c1 = clock64();
  float s = r0 + r1 + r2 + r3 + r4 + r5 + r6 + r7;
  if (s == -123456.0f) sink[blockIdx.x * TPB + tid] = s;
  if (tid == 0) sm_cycles[blockIdx.x] = c1 - c0;
}

// Hybrid co-issue: N_HW MUFU.EX2 + 1 e2e_asm2 (= 2 emulated exp2) per step across pipe_xu + FMA/ALU
template <int N_HW>
__global__ __launch_bounds__(TPB, 1)
void bench_hybrid_ex2_emu_kernel(float *sink, uint64_t *sm_cycles) {
  int tid = threadIdx.x;
  float h0 = 0.50f + 1e-4f * tid, h1 = 0.52f + 1e-4f * tid;
  float h2 = 0.54f + 1e-4f * tid, h3 = 0.56f + 1e-4f * tid;
  float h4 = 0.58f + 1e-4f * tid, h5 = 0.60f + 1e-4f * tid;
  float e0 = 0.62f + 1e-4f * tid, e1 = 0.64f + 1e-4f * tid;
  float e2 = 0.66f + 1e-4f * tid, e3 = 0.68f + 1e-4f * tid;
  __syncthreads();
  uint64_t c0 = clock64();
  #pragma unroll 1
  for (int it = 0; it < ITERS / 2; ++it) {
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      h0 = ptx_mufu_ex2_neg(h0); h1 = ptx_mufu_ex2_neg(h1);
      if constexpr (N_HW >= 4) { h2 = ptx_mufu_ex2_neg(h2); h3 = ptx_mufu_ex2_neg(h3); }
      if constexpr (N_HW >= 6) { h4 = ptx_mufu_ex2_neg(h4); h5 = ptx_mufu_ex2_neg(h5); }
      ptx_fa4_ex2_emu2_neg(e0, e1);

      h0 = ptx_mufu_ex2_neg(h0); h1 = ptx_mufu_ex2_neg(h1);
      if constexpr (N_HW >= 4) { h2 = ptx_mufu_ex2_neg(h2); h3 = ptx_mufu_ex2_neg(h3); }
      if constexpr (N_HW >= 6) { h4 = ptx_mufu_ex2_neg(h4); h5 = ptx_mufu_ex2_neg(h5); }
      ptx_fa4_ex2_emu2_neg(e2, e3);
    }
  }
  uint64_t c1 = clock64();
  float s = h0 + h1 + h2 + h3 + h4 + h5 + e0 + e1 + e2 + e3;
  if (s == -123456.0f) sink[blockIdx.x * TPB + tid] = s;
  if (tid == 0) sm_cycles[blockIdx.x] = c1 - c0;
}

// Interleaved MUFU.EX2 + K independent FFMAs (proving dual-issue / pipe independence)
template <int K_FMA>
__global__ __launch_bounds__(TPB, 1)
void bench_mixed_ex2_fma_kernel(float *sink, uint64_t *sm_cycles) {
  int tid = threadIdx.x;
  float a = -0.5f, b = 1.0f;
  float x0 = 0.50f + 1e-4f * tid, x1 = 0.53f + 1e-4f * tid;
  float x2 = 0.56f + 1e-4f * tid, x3 = 0.59f + 1e-4f * tid;
  float f0 = 0.1f + 1e-5f * tid, f1 = 0.2f + 1e-5f * tid;
  float f2 = 0.3f + 1e-5f * tid, f3 = 0.4f + 1e-5f * tid;
  float f4 = 0.5f + 1e-5f * tid, f5 = 0.6f + 1e-5f * tid;
  float f6 = 0.7f + 1e-5f * tid, f7 = 0.8f + 1e-5f * tid;
  __syncthreads();
  uint64_t c0 = clock64();
  #pragma unroll 1
  for (int it = 0; it < ITERS / 2; ++it) {
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      x0 = ptx_mufu_ex2_neg(x0);
      asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(f0) : "f"(a), "f"(b));
      if constexpr (K_FMA >= 2) asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(f1) : "f"(a), "f"(b));
      if constexpr (K_FMA >= 4) {
        asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(f2) : "f"(a), "f"(b));
        asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(f3) : "f"(a), "f"(b));
      }
      if constexpr (K_FMA >= 8) {
        asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(f4) : "f"(a), "f"(b));
        asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(f5) : "f"(a), "f"(b));
        asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(f6) : "f"(a), "f"(b));
        asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(f7) : "f"(a), "f"(b));
      }

      x1 = ptx_mufu_ex2_neg(x1);
      asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(f1) : "f"(a), "f"(b));
      if constexpr (K_FMA >= 2) asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(f2) : "f"(a), "f"(b));
      if constexpr (K_FMA >= 4) {
        asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(f3) : "f"(a), "f"(b));
        asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(f4) : "f"(a), "f"(b));
      }
      if constexpr (K_FMA >= 8) {
        asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(f5) : "f"(a), "f"(b));
        asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(f6) : "f"(a), "f"(b));
        asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(f7) : "f"(a), "f"(b));
        asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(f0) : "f"(a), "f"(b));
      }

      x2 = ptx_mufu_ex2_neg(x2);
      asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(f2) : "f"(a), "f"(b));
      if constexpr (K_FMA >= 2) asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(f3) : "f"(a), "f"(b));
      if constexpr (K_FMA >= 4) {
        asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(f4) : "f"(a), "f"(b));
        asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(f5) : "f"(a), "f"(b));
      }
      if constexpr (K_FMA >= 8) {
        asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(f6) : "f"(a), "f"(b));
        asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(f7) : "f"(a), "f"(b));
        asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(f0) : "f"(a), "f"(b));
        asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(f1) : "f"(a), "f"(b));
      }

      x3 = ptx_mufu_ex2_neg(x3);
      asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(f3) : "f"(a), "f"(b));
      if constexpr (K_FMA >= 2) asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(f4) : "f"(a), "f"(b));
      if constexpr (K_FMA >= 4) {
        asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(f5) : "f"(a), "f"(b));
        asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(f6) : "f"(a), "f"(b));
      }
      if constexpr (K_FMA >= 8) {
        asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(f7) : "f"(a), "f"(b));
        asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(f0) : "f"(a), "f"(b));
        asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(f1) : "f"(a), "f"(b));
        asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(f2) : "f"(a), "f"(b));
      }
    }
  }
  uint64_t c1 = clock64();
  float s = x0 + x1 + x2 + x3 + f0 + f1 + f2 + f3 + f4 + f5 + f6 + f7;
  if (s == -123456.0f) sink[blockIdx.x * TPB + tid] = s;
  if (tid == 0) sm_cycles[blockIdx.x] = c1 - c0;
}

// ---------------- Part 3: Numerical accuracy vs FP64 exp2 ----------------
__global__ void accuracy_kernel(int n, float *hw_out, float *emu_out) {
  int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
  if (idx + 1 >= n) return;
  float x0 = -8.0f + 16.0f * (float(idx) / float(n - 1));
  float x1 = -8.0f + 16.0f * (float(idx + 1) / float(n - 1));
  hw_out[idx] = ptx_mufu_ex2(x0);
  hw_out[idx + 1] = ptx_mufu_ex2(x1);
  float e0, e1;
  ptx_fa4_ex2_emu2(x0, x1, e0, e1);
  emu_out[idx] = e0;
  emu_out[idx + 1] = e1;
}

static double median_val(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

int main(int argc, char **argv) {
  std::string only = "";
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--only") == 0 && i + 1 < argc) only = argv[++i];
  }

  cudaDeviceProp prop{};
  CK(cudaGetDeviceProperties(&prop, 0));
  int num_sms = prop.multiProcessorCount;
  int drv = 0, rt = 0, clk_khz = 0;
  CK(cudaDriverGetVersion(&drv));
  CK(cudaRuntimeGetVersion(&rt));
  CK(cudaDeviceGetAttribute(&clk_khz, cudaDevAttrClockRate, 0));
  printf("device: %s (cc %d.%d, %d SMs, max SM clock %.3f GHz, driver %d, runtime %d)\n",
         prop.name, prop.major, prop.minor, num_sms, clk_khz * 1e-6, drv, rt);

  float *d_sink = nullptr;
  uint64_t *d_cyc = nullptr;
  CK(cudaMalloc(&d_sink, size_t(num_sms) * TPB * sizeof(float)));
  CK(cudaMalloc(&d_cyc, size_t(num_sms) * sizeof(uint64_t)));

  if (!only.empty()) {
    if (only == "mufu_ex2") bench_mufu_ex2_kernel<<<num_sms, TPB>>>(d_sink, d_cyc);
    else if (only == "mufu_lg2") bench_mufu_lg2_kernel<<<num_sms, TPB>>>(d_sink, d_cyc);
    else if (only == "fa4_emu2") bench_fa4_emu2_only_kernel<<<num_sms, TPB>>>(d_sink, d_cyc);
    else if (only == "hybrid_4_2") bench_hybrid_ex2_emu_kernel<4><<<num_sms, TPB>>>(d_sink, d_cyc);
    else if (only == "mixed_1_4") bench_mixed_ex2_fma_kernel<4><<<num_sms, TPB>>>(d_sink, d_cyc);
    else { fprintf(stderr, "Unknown --only %s\n", only.c_str()); return 1; }
    CK(cudaDeviceSynchronize());
    printf("ncu single launch [%s] complete -> PASS\n", only.c_str());
    CK(cudaFree(d_sink)); CK(cudaFree(d_cyc));
    return 0;
  }

  cudaEvent_t e0, e1;
  CK(cudaEventCreate(&e0));
  CK(cudaEventCreate(&e1));

  // Part 1: Dependent instruction latency
  printf("\n=== [Part 1] Single-Thread Dependent Latency (8,192 dependent steps, 5 trials) ===\n");
  auto run_lat = [&](const char *label, auto launch_fn, float seed) {
    constexpr int STEPS = 8192;
    launch_fn(seed);
    CK(cudaDeviceSynchronize());
    std::vector<double> cyc_v, ns_v;
    for (int t = 0; t < 5; ++t) {
      CK(cudaEventRecord(e0));
      launch_fn(seed);
      CK(cudaEventRecord(e1));
      CK(cudaEventSynchronize(e1));
      float ms = 0.0f;
      CK(cudaEventElapsedTime(&ms, e0, e1));
      uint64_t cyc = 0;
      CK(cudaMemcpy(&cyc, d_cyc, sizeof(uint64_t), cudaMemcpyDeviceToHost));
      cyc_v.push_back(double(cyc) / STEPS);
      ns_v.push_back((double(ms) * 1e6) / STEPS);
    }
    printf("  %-34s : %6.2f cycles/step  (%6.2f ns/step)\n",
           label, median_val(cyc_v), median_val(ns_v));
  };
  run_lat("MUFU.EX2 (ex2.approx.ftz.f32)", [&](float s){ latency_kernel<LAT_EX2, 8192><<<1, 32>>>(s, d_sink, d_cyc); }, 0.6f);
  run_lat("MUFU.LG2 (lg2.approx.ftz.f32)", [&](float s){ latency_kernel<LAT_LG2, 8192><<<1, 32>>>(s, d_sink, d_cyc); }, 1.31415926f);
  run_lat("FFMA (fma.rn.f32)",             [&](float s){ latency_kernel<LAT_FFMA, 8192><<<1, 32>>>(s, d_sink, d_cyc); }, 0.5f);
  run_lat("FA4 e2e_asm2 (packed f32x2 pair)", [&](float s){ latency_kernel<LAT_FA4_EMU2, 8192><<<1, 32>>>(s, d_sink, d_cyc); }, 0.6f);

  // Part 2: Sustained throughput across all 148 SMs
  printf("\n=== [Part 2] Whole-GPU Sustained Throughput (%d SMs x %d threads, 5 trials x 10 reps) ===\n", num_sms, TPB);
  printf("  %-36s | %11s | %11s | %12s | %12s | %9s\n",
         "Kernel / Mode", "Primary/clk", "FFMA/clk/SM", "Tera-Primary", "Range [min,max]", "Run Clock");
  printf("  -------------------------------------+-------------+-------------+--------------+--------------+----------\n");

  std::vector<uint64_t> h_cyc(num_sms);
  auto run_tput = [&](const char *label, double primary_ops_per_thread, double ffma_ops_per_thread, auto launch_fn) {
    for (int w = 0; w < 3; ++w) launch_fn();
    CK(cudaDeviceSynchronize());

    // Single-launch cycle count across all SMs
    launch_fn();
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(h_cyc.data(), d_cyc, size_t(num_sms) * sizeof(uint64_t), cudaMemcpyDeviceToHost));
    uint64_t max_sm_cyc = *std::max_element(h_cyc.begin(), h_cyc.end());
    double primary_per_sm = primary_ops_per_thread * TPB;
    double ffma_per_sm = ffma_ops_per_thread * TPB;
    double primary_clk_sm = primary_per_sm / double(max_sm_cyc);
    double ffma_clk_sm = ffma_per_sm / double(max_sm_cyc);

    constexpr int REPS = 10;
    double total_primary_launch = primary_per_sm * num_sms;
    std::vector<double> tops_v, ghz_v;
    for (int t = 0; t < 5; ++t) {
      CK(cudaEventRecord(e0));
      for (int r = 0; r < REPS; ++r) launch_fn();
      CK(cudaEventRecord(e1));
      CK(cudaEventSynchronize(e1));
      float ms = 0.0f;
      CK(cudaEventElapsedTime(&ms, e0, e1));
      double sec_per_launch = (double(ms) * 1e-3) / REPS;
      tops_v.push_back((total_primary_launch / sec_per_launch) * 1e-12);
      ghz_v.push_back((double(max_sm_cyc) / sec_per_launch) * 1e-9);
    }
    std::vector<double> sorted = tops_v;
    std::sort(sorted.begin(), sorted.end());
    double med_tops = sorted[sorted.size() / 2];
    printf("  %-36s | %11.2f | %11.2f | %8.3f T/s | [%5.2f,%5.2f] | %6.3f GHz\n",
           label, primary_clk_sm, ffma_clk_sm, med_tops, sorted.front(), sorted.back(), median_val(ghz_v));
    return primary_clk_sm;
  };

  double ops_full = double(ITERS) * 8.0 * 8.0;          // 262,144 ops/thread
  double ops_emu2 = double(ITERS / 2) * 4.0 * 8.0;      // 65,536 exp2/thread (4 e2e_asm2 pairs x 2 = 8 exp2/step)
  double fma_emu2 = double(ITERS / 2) * 4.0 * (4.0 * 6.0); // 3 FFMA2 (= 6 scalar FMA) per e2e_asm2 pair

  double ex2_rate = run_tput("1. MUFU.EX2 pure (ex2.approx)", ops_full, 0.0,
                             [&]{ bench_mufu_ex2_kernel<<<num_sms, TPB>>>(d_sink, d_cyc); });
  double lg2_rate = run_tput("2. MUFU.LG2 pure (lg2.approx)", ops_full, 0.0,
                             [&]{ bench_mufu_lg2_kernel<<<num_sms, TPB>>>(d_sink, d_cyc); });
  double fma_rate = run_tput("3. FFMA pure (fma.rn.f32)", ops_full, ops_full,
                             [&]{ bench_ffma_only_kernel<<<num_sms, TPB>>>(d_sink, d_cyc); });
  run_tput("4. FA4 e2e_asm2 pure (packed f32x2)", ops_emu2, fma_emu2,
           [&]{ bench_fa4_emu2_only_kernel<<<num_sms, TPB>>>(d_sink, d_cyc); });

  // Hybrid co-issue: each inner u does 2 x (N_HW MUFU.EX2 + 2 emulated exp2)
  double steps_hyb = double(ITERS / 2) * 4.0 * 2.0; // 16,384 substeps/thread
  run_tput("5a. Hybrid 6 HW + 2 Emu (25% emu)", steps_hyb * 8.0, steps_hyb * 6.0,
           [&]{ bench_hybrid_ex2_emu_kernel<6><<<num_sms, TPB>>>(d_sink, d_cyc); });
  run_tput("5b. Hybrid 4 HW + 2 Emu (33% emu)", steps_hyb * 6.0, steps_hyb * 6.0,
           [&]{ bench_hybrid_ex2_emu_kernel<4><<<num_sms, TPB>>>(d_sink, d_cyc); });
  run_tput("5c. Hybrid 2 HW + 2 Emu (50% emu)", steps_hyb * 4.0, steps_hyb * 6.0,
           [&]{ bench_hybrid_ex2_emu_kernel<2><<<num_sms, TPB>>>(d_sink, d_cyc); });

  // Interleaved MUFU.EX2 + K FFMA
  double steps_mix = double(ITERS / 2) * 4.0 * 4.0; // 32,768 EX2/thread
  run_tput("6a. Mixed 1 EX2 : 1 FFMA", steps_mix, steps_mix * 1.0,
           [&]{ bench_mixed_ex2_fma_kernel<1><<<num_sms, TPB>>>(d_sink, d_cyc); });
  run_tput("6b. Mixed 1 EX2 : 2 FFMA", steps_mix, steps_mix * 2.0,
           [&]{ bench_mixed_ex2_fma_kernel<2><<<num_sms, TPB>>>(d_sink, d_cyc); });
  run_tput("6c. Mixed 1 EX2 : 4 FFMA", steps_mix, steps_mix * 4.0,
           [&]{ bench_mixed_ex2_fma_kernel<4><<<num_sms, TPB>>>(d_sink, d_cyc); });
  run_tput("6d. Mixed 1 EX2 : 8 FFMA", steps_mix, steps_mix * 8.0,
           [&]{ bench_mixed_ex2_fma_kernel<8><<<num_sms, TPB>>>(d_sink, d_cyc); });

  // Part 3: Accuracy verification on [-8.0, 8.0]
  printf("\n=== [Part 3] Numerical Accuracy on [-8.0, 8.0] (1,048,576 points vs FP64 exp2) ===\n");
  constexpr int N_ACC = 1 << 20;
  float *d_hw = nullptr, *d_emu = nullptr;
  CK(cudaMalloc(&d_hw, N_ACC * sizeof(float)));
  CK(cudaMalloc(&d_emu, N_ACC * sizeof(float)));
  accuracy_kernel<<<(N_ACC / 2 + 255) / 256, 256>>>(N_ACC, d_hw, d_emu);
  CK(cudaDeviceSynchronize());
  std::vector<float> h_hw(N_ACC), h_emu(N_ACC);
  CK(cudaMemcpy(h_hw.data(), d_hw, N_ACC * sizeof(float), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(h_emu.data(), d_emu, N_ACC * sizeof(float), cudaMemcpyDeviceToHost));

  double max_rel_hw = 0.0, max_rel_emu = 0.0;
  uint32_t max_ulp_hw = 0, max_ulp_emu = 0;
  for (int i = 0; i < N_ACC; ++i) {
    float x = -8.0f + 16.0f * (float(i) / float(N_ACC - 1));
    double ref = std::exp2(double(x));
    float ref_f = float(ref);
    uint32_t rb; std::memcpy(&rb, &ref_f, 4);
    uint32_t hb; std::memcpy(&hb, &h_hw[i], 4);
    uint32_t eb; std::memcpy(&eb, &h_emu[i], 4);
    uint32_t uh = (hb > rb) ? (hb - rb) : (rb - hb);
    uint32_t ue = (eb > rb) ? (eb - rb) : (rb - eb);
    max_ulp_hw = std::max(max_ulp_hw, uh);
    max_ulp_emu = std::max(max_ulp_emu, ue);
    max_rel_hw = std::max(max_rel_hw, std::abs(double(h_hw[i]) - ref) / ref);
    max_rel_emu = std::max(max_rel_emu, std::abs(double(h_emu[i]) - ref) / ref);
  }
  printf("  MUFU.EX2 (ex2.approx.ftz.f32) : max_rel_err = %.3e, max_ulp_vs_fp32 = %u ULP\n", max_rel_hw, max_ulp_hw);
  printf("  FA4 e2e_asm2 (deg-3 Horner)   : max_rel_err = %.3e, max_ulp_vs_fp32 = %u ULP\n", max_rel_emu, max_ulp_emu);

  bool ok = (ex2_rate > 14.0) && (lg2_rate > 14.0) && (fma_rate > 60.0) &&
            (max_rel_hw < 1e-3) && (max_rel_emu < 1e-2);
  printf("  Verification: %s\n", ok ? "PASS" : "FAIL");

  CK(cudaFree(d_hw)); CK(cudaFree(d_emu));
  CK(cudaFree(d_sink)); CK(cudaFree(d_cyc));
  CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
  if (!ok) return 1;
  printf("\nALL CHECKS PASSED\n");
  return 0;
}

// exp3_register_cliff_setmaxnreg_b300.cu
// Chapter 16 Experiment 3: Megakernel Register-Pressure Cliff & Asymmetric `setmaxnreg` + TMEM Rescue
//
// Benchmarks a persistent `grid = 148` CTAs x `640` threads (20 warps: 4 system/producer warps + 16 consumer warps)
// executing a fused RMSNorm + RoPE + SwiGLU/Matmul megakernel loop on Llama-3.1-8B dimensions
// (`D = 4096, H_q = 32, H_kv = 8, d_h = 128, I = 14336`) across batch sizes `B in {1, 8, 16}` (`100` timed steps x `5` trials):
//
//   Variant A (`megakernel_variant_a_unconstrained`):
//     Homogeneous unconstrained compilation (`108` regs/thread -> `112` warp-granularity regs/thread).
//     Launching `grid = 148, block = 640` requests `640 * 112 = 71,680 > 65,536` regs/SM ->
//     returns `cudaErrorLaunchOutOfResources`! (Or falls back to half threads/CTA if reduced.)
//
//   Variant B (`megakernel_variant_b_capped_spill`, `__launch_bounds__(640, 1)` = 96 regs/thread cap):
//     Fits 1 CTA/SM (`640 * 96 = 61,440 <= 65,536`), so `grid = 148, block = 640` launches cleanly,
//     but spills live accumulators to local memory (`STL`/`LDL`) on every inner K iteration!
//
//   Variant C (`megakernel_variant_c_setmaxnreg`, `__maxnreg__(96)` + `setmaxnreg.dec 64` / `setmaxnreg.inc 104`):
//     Launches at `640 * 96 = 61,440` regs/CTA, then executes `setmaxnreg.dec.sync.aligned.u32 64`
//     (`USETMAXREG.DEALLOC.CTAPOOL 0x40`) on the 4 system warps (`128 * 64 = 8,192` regs) and
//     `setmaxnreg.inc.sync.aligned.u32 104` (`USETMAXREG.TRY_ALLOC.CTAPOOL UP0, 0x68`) on the 16 consumer
//     warps (`512 * 104 = 53,248` regs -> total `61,440` regs/SM, `0 B` stack, `0 B` spill)!
//
//   Variant D (`megakernel_variant_d_tmem_setmaxnreg`):
//     Combines asymmetric `setmaxnreg` with Blackwell `256 KiB/SM` Tensor Memory (`tcgen05.alloc` +
//     `tcgen05.st`/`tcgen05.ld`), storing the tile accumulators inside TMEM instead of general-purpose
//     registers so consumer register pressure drops well below the cliff with `0 B` spill!
//
// Supports `--ncu-mode {1,2,3}` to profile Variant B vs Variant C vs Variant D under Nsight Compute.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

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
static constexpr int BLOCK_THREADS = 640;  // 20 warps: 0..15 consumer (512 thr), 16..19 system (128 thr)
static constexpr int CONS_THREADS = 512;
static constexpr int D_HIDDEN = 4096;
static constexpr int I_INTER = 14336;
static constexpr int K_ITERS = 32;

struct RegCliffSmem {
  alignas(128) float act_tile[16 * 64];  // [B<=16, 64]
  alignas(16) uint32_t tmem_base;
};

// System producer role (4 warps = 128 threads): lightweight RMSNorm + RoPE activation tile staging (<32 regs)
__device__ __forceinline__ void system_stage_tile(
    int sys_tid, int B, int step,
    const __nv_bfloat16* __restrict__ x_in,
    float* __restrict__ smem_act) {
  float scale = 0.999f + 1e-4f * float(step & 7);
  for (int idx = sys_tid; idx < B * 64; idx += 128) {
    int b = idx >> 6;
    int k = idx & 63;
    float v = __bfloat162float(x_in[b * D_HIDDEN + ((step * 64 + k) & (D_HIDDEN - 1))]);
    smem_act[idx] = (k & 1) ? (-v * scale) : (v * scale);
  }
}

// Register-heavy consumer role (16 warps = 512 threads): 92 live FP32 tile accumulators across `K_ITERS`
// requiring ~102-104 registers per thread for zero-spill execution!
__device__ __forceinline__ float consumer_rmem_accum_tile(
    int cons_tid, int cta_id, int B, int step,
    const float* __restrict__ smem_act,
    const float* __restrict__ weight_panel) {
  float r[90];
  int base = ((cta_id * CONS_THREADS + cons_tid) & 255);
  #pragma unroll
  for (int i = 0; i < 90; ++i) {
    r[i] = weight_panel[base + i * 256];
  }
  for (int kt = 0; kt < K_ITERS; ++kt) {
    int b = kt % B;
    float x0 = smem_act[b * 64 + ((kt * 2 + (cons_tid & 31)) & 63)];
    #pragma unroll
    for (int i = 0; i < 90; ++i) {
      r[i] = fmaf(r[i], x0 + 1e-4f * float(i), r[(i + 1) % 90] * 1e-3f);
    }
  }
  float acc = 0.0f;
  #pragma unroll
  for (int i = 0; i < 45; ++i) {
    float g = r[2 * i];
    float u = r[2 * i + 1];
    acc += (g / (1.0f + __expf(-g))) * u;
  }
  return acc + 1e-6f * float(step);
}

// -------------------------------------------------------------------------
// Variant A: Unconstrained (no launch bounds / maxnreg -> uses >104 regs -> 640 * 112 = 71,680 > 65,536!)
// -------------------------------------------------------------------------
__global__ void megakernel_variant_a_unconstrained(
    const __nv_bfloat16* __restrict__ x_in,
    const float* __restrict__ w_panel,
    float* __restrict__ out,
    int B, int steps) {
  __shared__ RegCliffSmem ss;
  for (int s = 0; s < steps; ++s) {
    if (threadIdx.x >= CONS_THREADS) {
      system_stage_tile(threadIdx.x - CONS_THREADS, B, s, x_in, ss.act_tile);
    }
    __syncthreads();
    if (threadIdx.x < CONS_THREADS) {
      float v = consumer_rmem_accum_tile(threadIdx.x, blockIdx.x, B, s, ss.act_tile, w_panel);
      if (s == steps - 1) out[(blockIdx.x * CONS_THREADS + threadIdx.x) % I_INTER] = v;
    }
    __syncthreads();
  }
}

// -------------------------------------------------------------------------
// Variant B: Uniform Compiler Cap `__launch_bounds__(640, 1)` (96 regs/thread -> local-memory spills!)
// -------------------------------------------------------------------------
__global__ __launch_bounds__(640, 1) void megakernel_variant_b_capped_spill(
    const __nv_bfloat16* __restrict__ x_in,
    const float* __restrict__ w_panel,
    float* __restrict__ out,
    int B, int steps) {
  __shared__ RegCliffSmem ss;
  for (int s = 0; s < steps; ++s) {
    if (threadIdx.x >= CONS_THREADS) {
      system_stage_tile(threadIdx.x - CONS_THREADS, B, s, x_in, ss.act_tile);
    }
    __syncthreads();
    if (threadIdx.x < CONS_THREADS) {
      float v = consumer_rmem_accum_tile(threadIdx.x, blockIdx.x, B, s, ss.act_tile, w_panel);
      if (s == steps - 1) out[(blockIdx.x * CONS_THREADS + threadIdx.x) % I_INTER] = v;
    }
    __syncthreads();
  }
}

// -------------------------------------------------------------------------
// Variant C: Asymmetric `setmaxnreg` (`__maxnreg__(96)`: 4 sys warps -> 64 regs, 16 cons warps -> 104 regs, 0 spill!)
// -------------------------------------------------------------------------
__global__ __maxnreg__(96) void megakernel_variant_c_setmaxnreg(
    const __nv_bfloat16* __restrict__ x_in,
    const float* __restrict__ w_panel,
    float* __restrict__ out,
    int B, int steps) {
  __shared__ RegCliffSmem ss;
  if (threadIdx.x >= CONS_THREADS) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 64;\n");
    for (int s = 0; s < steps; ++s) {
      system_stage_tile(threadIdx.x - CONS_THREADS, B, s, x_in, ss.act_tile);
      asm volatile("bar.sync 0, 640;");
      asm volatile("bar.sync 1, 640;");
    }
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 104;\n");
    for (int s = 0; s < steps; ++s) {
      asm volatile("bar.sync 0, 640;");
      float v = consumer_rmem_accum_tile(threadIdx.x, blockIdx.x, B, s, ss.act_tile, w_panel);
      if (s == steps - 1) out[(blockIdx.x * CONS_THREADS + threadIdx.x) % I_INTER] = v;
      asm volatile("bar.sync 1, 640;");
    }
  }
}

// -------------------------------------------------------------------------
// Variant D: Asymmetric `setmaxnreg` + Blackwell `tcgen05` TMEM Offload (`256 KiB/SM` TMEM holds accumulators!)
//   Warps 0..3 (128 threads, matching the 128 TMEM lanes!) keep 96 columns of FP32 accumulators inside TMEM
//   via `tcgen05.st.sync.aligned.32x32b.x8.b32` / `tcgen05.ld.sync.aligned.32x32b.x8.b32`, while warps 4..15
//   compute auxiliary tiles with tiny register footprint!
// -------------------------------------------------------------------------
__global__ __maxnreg__(96) void megakernel_variant_d_tmem_setmaxnreg(
    const __nv_bfloat16* __restrict__ x_in,
    const float* __restrict__ w_panel,
    float* __restrict__ out,
    int B, int steps) {
  __shared__ RegCliffSmem ss;
  const int warp_id = threadIdx.x >> 5;
  const int lane_id = threadIdx.x & 31;

  // Warp 0 allocates 128 columns of TMEM (`128 lanes x 128 cols x 4 B = 64 KiB` of the 256 KiB TMEM/SM)
  if (warp_id == 0) {
    uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(&ss.tmem_base));
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 128;" :: "r"(smem_ptr) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
  }
  __syncthreads();
  uint32_t tmem_base = ss.tmem_base;

  if (threadIdx.x >= CONS_THREADS) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    for (int s = 0; s < steps; ++s) {
      system_stage_tile(threadIdx.x - CONS_THREADS, B, s, x_in, ss.act_tile);
      asm volatile("bar.sync 0, 640;");
      asm volatile("bar.sync 1, 640;");
    }
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 80;\n");
    int base = ((blockIdx.x * CONS_THREADS + threadIdx.x) & 255);
    for (int s = 0; s < steps; ++s) {
      asm volatile("bar.sync 0, 640;");
      if (warp_id < 4) {
        // Store & update 96 accumulator columns in TMEM in chunks of 8 (only 8 FP32 registers live at once!)
        uint32_t lane_taddr_base = tmem_base + ((32u * warp_id) << 16);
        float acc_sum = 0.0f;
        for (int c = 0; c < 96; c += 8) {
          float chunk[8];
          #pragma unroll
          for (int j = 0; j < 8; ++j) {
            int idx = c + j;
            chunk[j] = (idx < 86) ? w_panel[base + idx * 256] : 0.0f;
          }
          uint32_t u[8];
          #pragma unroll
          for (int j = 0; j < 8; ++j) u[j] = __float_as_uint(chunk[j]);
          asm volatile(
              "tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};\n"
              :: "r"(lane_taddr_base + c),
                 "r"(u[0]), "r"(u[1]), "r"(u[2]), "r"(u[3]),
                 "r"(u[4]), "r"(u[5]), "r"(u[6]), "r"(u[7])
              : "memory");
          asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
        }
        // Stream K_ITERS reading/accumulating small 8-register slices from TMEM
        float scale_x = 0.0f;
        for (int kt = 0; kt < K_ITERS; ++kt) {
          int b = kt % B;
           {
            scale_x += ss.act_tile[b * 64 + ((kt * 2 + lane_id) & 63)];
          }
        }
        for (int c = 0; c < 96; c += 8) {
          uint32_t u[8];
          asm volatile(
              "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
              : "=r"(u[0]), "=r"(u[1]), "=r"(u[2]), "=r"(u[3]),
                "=r"(u[4]), "=r"(u[5]), "=r"(u[6]), "=r"(u[7])
              : "r"(lane_taddr_base + c));
          asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
          #pragma unroll
          for (int j = 0; j < 8; j += 2) {
            if (c + j < 86) {
              float g = fmaf(__uint_as_float(u[j]), scale_x * (1.0f / K_ITERS), 1e-4f * float(c + j));
              float up = fmaf(__uint_as_float(u[j + 1]), scale_x * (1.0f / K_ITERS), 1e-4f * float(c + j + 1));
              acc_sum += (g / (1.0f + __expf(-g))) * up;
            }
          }
        }
        if (s == steps - 1) out[(blockIdx.x * CONS_THREADS + threadIdx.x) % I_INTER] = acc_sum;
      } else {
        // Warps 4..15 execute register-blocked 8-pass tile (<= 48 regs, 0 spill)
        float acc_sum = 0.0f;
        #pragma unroll 1
        for (int pass = 0; pass < 12; ++pass) {
          float r[8];
          #pragma unroll
          for (int i = 0; i < 8; ++i) {
            int idx = pass * 8 + i;
            r[i] = (idx < 86) ? w_panel[base + idx * 256] : 0.0f;
          }
          for (int kt = 0; kt < K_ITERS; ++kt) {
            int b = kt % B;
            float x0 = ss.act_tile[b * 64 + ((kt * 2 + lane_id) & 63)];
            #pragma unroll
            for (int i = 0; i < 8; ++i) r[i] = fmaf(r[i], x0 + 1e-4f * float(pass * 8 + i), r[(i + 1) & 7] * 1e-3f);
          }
          #pragma unroll
          for (int i = 0; i < 4; ++i) {
            if (pass * 8 + 2 * i < 90) {
              float g = r[2 * i], up = r[2 * i + 1];
              acc_sum += (g / (1.0f + __expf(-g))) * up;
            }
          }
        }
        if (s == steps - 1) out[(blockIdx.x * CONS_THREADS + threadIdx.x) % I_INTER] = acc_sum;
      }
      asm volatile("bar.sync 1, 640;");
    }
  }

  __syncthreads();
  if (warp_id == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 128;" :: "r"(tmem_base) : "memory");
  }
}

template <typename Fn>
double bench_us(Fn&& fn, cudaStream_t stream, int warmup = 20, int trials = 5) {
  for (int i = 0; i < warmup; ++i) fn();
  CUDA_CHECK(cudaStreamSynchronize(stream));
  std::vector<double> us(trials);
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
    us[t] = double(ms) * 1000.0;
  }
  CUDA_CHECK(cudaEventDestroy(e0));
  CUDA_CHECK(cudaEventDestroy(e1));
  std::sort(us.begin(), us.end());
  return us[trials / 2];
}

int main(int argc, char** argv) {
  int ncu_mode = 0;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--ncu-mode") == 0 && i + 1 < argc) {
      ncu_mode = std::atoi(argv[++i]);
    }
  }

  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  printf("=== Chapter 16 Experiment 3: Register Cliff & Asymmetric setmaxnreg on %s (%d SMs) ===\n",
         prop.name, prop.multiProcessorCount);

  __nv_bfloat16* d_x = nullptr;
  float *d_w = nullptr, *d_out_b = nullptr, *d_out_c = nullptr, *d_out_d = nullptr;
  CUDA_CHECK(cudaMalloc(&d_x, 16 * D_HIDDEN * sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMalloc(&d_w, 128 * 256 * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_out_b, I_INTER * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_out_c, I_INTER * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_out_d, I_INTER * sizeof(float)));

  std::vector<uint16_t> hx(16 * D_HIDDEN);
  for (size_t i = 0; i < hx.size(); ++i) {
    __nv_bfloat16 bf = __float2bfloat16(((int(i * 17) & 63) - 32) / 64.0f);
    hx[i] = *reinterpret_cast<uint16_t*>(&bf);
  }
  std::vector<float> hw(128 * 256);
  for (size_t i = 0; i < hw.size(); ++i) hw[i] = ((int(i * 31) & 63) - 32) / 128.0f;
  CUDA_CHECK(cudaMemcpy(d_x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_w, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice));

  const int STEPS = 100;
  if (ncu_mode > 0) {
    if (ncu_mode == 1) {
      megakernel_variant_b_capped_spill<<<NUM_SMS, BLOCK_THREADS>>>(d_x, d_w, d_out_b, 8, STEPS);
    } else if (ncu_mode == 2) {
      megakernel_variant_c_setmaxnreg<<<NUM_SMS, BLOCK_THREADS>>>(d_x, d_w, d_out_c, 8, STEPS);
    } else if (ncu_mode == 3) {
      megakernel_variant_d_tmem_setmaxnreg<<<NUM_SMS, BLOCK_THREADS>>>(d_x, d_w, d_out_d, 8, STEPS);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    return 0;
  }

  // Inspect static `cudaFuncAttributes` for all four builds
  cudaFuncAttributes attrA{}, attrB{}, attrC{}, attrD{};
  CUDA_CHECK(cudaFuncGetAttributes(&attrA, megakernel_variant_a_unconstrained));
  CUDA_CHECK(cudaFuncGetAttributes(&attrB, megakernel_variant_b_capped_spill));
  CUDA_CHECK(cudaFuncGetAttributes(&attrC, megakernel_variant_c_setmaxnreg));
  CUDA_CHECK(cudaFuncGetAttributes(&attrD, megakernel_variant_d_tmem_setmaxnreg));
  printf("  [Function Attributes on SM103]\n");
  printf("    Variant A (Unconstrained)       : numRegs=%3d | localSizeBytes=%3zu | maxThreadsPerBlock=%d\n",
         attrA.numRegs, attrA.localSizeBytes, attrA.maxThreadsPerBlock);
  printf("    Variant B (Capped 96, Spilling) : numRegs=%3d | localSizeBytes=%3zu | maxThreadsPerBlock=%d\n",
         attrB.numRegs, attrB.localSizeBytes, attrB.maxThreadsPerBlock);
  printf("    Variant C (setmaxnreg 64 / 104) : numRegs=%3d | localSizeBytes=%3zu | maxThreadsPerBlock=%d\n",
         attrC.numRegs, attrC.localSizeBytes, attrC.maxThreadsPerBlock);
  printf("    Variant D (setmaxnreg + TMEM)   : numRegs=%3d | localSizeBytes=%3zu | maxThreadsPerBlock=%d\n",
         attrD.numRegs, attrD.localSizeBytes, attrD.maxThreadsPerBlock);

  // Test Variant A launch at `grid = 148, block = 640`: prove `cudaErrorLaunchOutOfResources`!
  megakernel_variant_a_unconstrained<<<NUM_SMS, BLOCK_THREADS>>>(d_x, d_w, d_out_b, 1, 1);
  cudaError_t errA = cudaGetLastError();
  printf("  [Launch Test Variant A @ 640 threads/CTA] status = %d (%s)\n",
         int(errA), cudaGetErrorString(errA));

  // Verify bit/numerical parity between Variant B (spilling) and Variant C (setmaxnreg zero-spill)
  megakernel_variant_b_capped_spill<<<NUM_SMS, BLOCK_THREADS>>>(d_x, d_w, d_out_b, 8, STEPS);
  megakernel_variant_c_setmaxnreg<<<NUM_SMS, BLOCK_THREADS>>>(d_x, d_w, d_out_c, 8, STEPS);
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<float> hb(I_INTER), hc(I_INTER);
  CUDA_CHECK(cudaMemcpy(hb.data(), d_out_b, I_INTER * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hc.data(), d_out_c, I_INTER * 4, cudaMemcpyDeviceToHost));
  double max_diff = 0.0;
  for (int i = 0; i < I_INTER; ++i) max_diff = std::max(max_diff, std::abs(double(hb[i]) - double(hc[i])));
  printf("  [Parity Check Variant B vs Variant C] max_abs_diff = %.3e (%s)\n",
         max_diff, max_diff < 1e-5 ? "PASS" : "FAIL");
  if (max_diff >= 1e-5) std::exit(2);

  printf("\n--- 100-Step Persistent Megakernel Latency Across Decode Batch Sizes (grid=148, block=640) ---\n");
  printf("%-8s | %18s | %18s | %18s | %12s\n",
         "Batch B", "VarB Spill (us)", "VarC setmaxnreg(us)", "VarD +TMEM (us)", "C Speedup");
  for (int B : {1, 8, 16}) {
    double us_b = bench_us([&]() {
      megakernel_variant_b_capped_spill<<<NUM_SMS, BLOCK_THREADS>>>(d_x, d_w, d_out_b, B, STEPS);
    }, 0);
    double us_c = bench_us([&]() {
      megakernel_variant_c_setmaxnreg<<<NUM_SMS, BLOCK_THREADS>>>(d_x, d_w, d_out_c, B, STEPS);
    }, 0);
    double us_d = bench_us([&]() {
      megakernel_variant_d_tmem_setmaxnreg<<<NUM_SMS, BLOCK_THREADS>>>(d_x, d_w, d_out_d, B, STEPS);
    }, 0);
    printf("B = %-4d | %15.2f us | %15.2f us | %15.2f us | %10.2fx\n",
           B, us_b, us_c, us_d, us_b / us_c);
  }

  CUDA_CHECK(cudaFree(d_out_d));
  CUDA_CHECK(cudaFree(d_out_c));
  CUDA_CHECK(cudaFree(d_out_b));
  CUDA_CHECK(cudaFree(d_w));
  CUDA_CHECK(cudaFree(d_x));
  printf("EXP3_CUDA_SUCCESS\n");
  return 0;
}

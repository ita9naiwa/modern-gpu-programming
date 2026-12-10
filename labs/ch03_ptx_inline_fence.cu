// =============================================================================
// ch03_ptx_inline_fence.cu : Chapter 3, PTX / SASS / memory model, inline PTX
//
// [Goal]
//   Write the PTX instructions that hide behind one line of CUDA C++ with `asm volatile`, and learn why they are needed.
//     A. ld.global.nc          : read-only (non-coherent) load path           (sm_35+)
//     B. cp.async (+commit_group / wait_group) : asynchronous copy from global to shared memory     (sm_80+)
//     C. mbarrier.init / arrive.expect_tx / try_wait.parity
//        + cp.async.bulk(G2S, complete_tx)                                     (sm_90+)
//     D. fence.proxy.async     : orders generic proxy writes before async proxy (TMA/bulk) reads
//   The PTX spelling is taken as is from the CUTLASS headers:
//     cute/arch/copy_sm80.hpp   (cp.async.cg.shared.global.L2::128B, commit_group, wait_group)
//     cutlass/arch/barrier.h    (mbarrier.init/try_wait.parity/arrive.expect_tx,
//                                fence.proxy.async.shared::cta, fence.mbarrier_init.release.cluster)
//     cute/arch/copy_sm90_tma.hpp (cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes,
//                                cp.async.bulk.global.shared::cta.bulk_group, bulk commit/wait_group.read)
//
// [Build]
//   B300 (the primary GPU, sm_103a):  nvcc -O3 -arch=sm_103a -std=c++17 ch03_ptx_inline_fence.cu -o ch03 && ./ch03
//   H100 (sm_90):                     nvcc -O3 -arch=sm_90 -std=c++17 ch03_ptx_inline_fence.cu -o ch03
//   (An sm_90 binary fails to launch on B300, so build with sm_103a there.)
//   (Compile time vs run time: with -arch=sm_80, __CUDA_ARCH__ is 800, so the part C and D kernel bodies compile as empty.
//    The binary still launches on H100. Each kernel sets its ran flag to 1 when its body really runs. main reads the flag
//    and prints "SKIP (no code for this architecture in this binary)".
//    If the GPU itself is below sm_80 or sm_90, a run-time compute capability check skips the part.)
//
// [PTX / SASS dump method]   <- the key habit of this chapter
//   nvcc -arch=sm_103a -ptx ch03_ptx_inline_fence.cu -o ch03.ptx    # virtual ISA (PTX) text (B300)
//   nvcc -arch=sm_103a -cubin ch03_ptx_inline_fence.cu -o ch03.cubin
//   cuobjdump -sass ch03.cubin | less                                 # real machine code (SASS)
//   cuobjdump -ptx  ./ch03                                            # PTX embedded in the executable
//   -> LDG.E.128, LDGSTS (the SASS of cp.async), SYNCS.ARRIVE.TRANS64 / SYNCS.PHASECHK(mbarrier),
//     UBLKCP (bulk copy). Grep for these SASS names. (SASS names differ a little between CUDA versions.)
//
// [Expected output shape]
//   device: NVIDIA B300 SXM6 PC (sm_103)
//   [A] ld.global.nc     : max|err| = 0
//   [B] cp.async 2-stage : max|err| = 0
//   [C/D] bulk+mbarrier  : max|err| = 0
//   ALL CHECKS PASSED
//
// Needs a GPU. Verified on B300 (NVIDIA B300 SXM6, sm_103a, driver 580.178.04, CUDA 13.4 nvcc): it compiles, runs, and passes.
//    The measured output is in the section "Measured: this lab on NVIDIA B300" of chapter 3.
// =============================================================================
#include <cstdio>
#include <cstdint>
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

// Architecture guard: __CUDA_ARCH__ is defined only in the device compile pass.
// The host pass does not define it, so the kernel body is empty there. That is expected.
// (nvcc compiles the same file twice, once for the host and once for the device.)
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
#define LAB_SM80 1
#endif
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
#define LAB_SM90 1
#endif

// Converts a generic pointer to a 32-bit shared-window address. PTX `.shared` instructions need an offset in the
// shared state space, not a generic address (the same role as cute::cast_smem_ptr_to_uint).
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}

// -----------------------------------------------------------------------------
// A. ld.global.nc: states in PTX that nothing writes to this address during the kernel (read-only).
//    nc = non-coherent: the load takes the L1/texture path and can use the read-only data cache.
//    (With const __restrict__, the compiler may emit LDG.E.CONSTANT on its own. Here the PTX is written by hand.)
//    ".nc" is a promise from the GPU side: no thread writes this address while the kernel runs.
//    If the "memory" clobber is left out, the compiler assumes this asm does not touch memory.
//    It may then move the load past nearby stores. That is a compiler hint, separate from the hardware promise.
// -----------------------------------------------------------------------------
__device__ __forceinline__ float ld_nc_f32(const float* p) {
  float v;
  asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(v) : "l"(p));
  return v;
}

__global__ void k_ld_nc(const float* __restrict__ in, float* __restrict__ out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = ld_nc_f32(in + i) * 2.0f;
}

// -----------------------------------------------------------------------------
// B. cp.async (sm_80+, SASS: LDGSTS)
//    Copies global to shared memory asynchronously, without going through registers. The thread keeps working.
//    ✓ Lower register pressure (no temporary registers needed)   ✓ Overlaps loads with compute (software pipelining)
//    .cg = cache only in L2 (bypasses L1, 16 B only). .ca = also cache in L1 (4, 8, or 16 B).
//    L2::128B = L2 prefetch hint in 128 B units. The same spelling as CUTLASS.
//    commit_group: groups all cp.async copies issued so far into one "group".
//    wait_group N: waits until all groups except the most recent N are done. N=0 waits for all.
//    This kernel is a 2-stage pipeline. It keeps a prefetch of the next tile in flight while it consumes the current tile.
// -----------------------------------------------------------------------------
constexpr int TILE_F = 1024;            // floats per tile (4 KiB)
constexpr int THREADS = 256;            // 256 x 16 B = 4 KiB, so one cp.async per thread covers one tile

__device__ __forceinline__ void cp_async_16B(void* smem_dst, const void* gmem_src) {
  uint32_t d = smem_u32(smem_dst);
  asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], %2;\n"
               :: "r"(d), "l"(gmem_src), "n"(16)
               : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }

__global__ void k_cp_async_pipeline(const float* __restrict__ in, float* __restrict__ out, int tiles_per_block, int* ran) {
#if defined(LAB_SM80)
  if (blockIdx.x == 0 && threadIdx.x == 0) *ran = 1;               // Tells the host that this build contains the body
  __shared__ __align__(16) float smem[2][TILE_F];                 // double buffer
  const float* base_in = in + (size_t)blockIdx.x * tiles_per_block * TILE_F;
  float* base_out = out + (size_t)blockIdx.x * tiles_per_block * TILE_F;

  // Prologue: issue tile 0 into stage 0
  cp_async_16B(&smem[0][threadIdx.x * 4], base_in + threadIdx.x * 4);
  cp_async_commit();

  for (int t = 0; t < tiles_per_block; ++t) {
    int cur = t & 1, nxt = cur ^ 1;
    if (t + 1 < tiles_per_block) {                                // Prefetch the next tile
      cp_async_16B(&smem[nxt][threadIdx.x * 4], base_in + (size_t)(t + 1) * TILE_F + threadIdx.x * 4);
    }
    cp_async_commit();           // Commit an empty group on the last pass too, so wait_group<1> means the same thing on every pass.
    cp_async_wait<1>();          // All groups except the newest one (the prefetch just issued) are done, so the current tile has arrived
    __syncthreads();             // A block barrier is needed before reading smem that other threads wrote
    // Consume: reverse the order inside the tile, add 1, and write the result. This shows that the code uses the smem data.
    for (int j = threadIdx.x; j < TILE_F; j += THREADS) {
      base_out[(size_t)t * TILE_F + j] = smem[cur][TILE_F - 1 - j] + 1.0f;
    }
    __syncthreads();             // Makes sure every thread has read this stage before the next pass overwrites it
  }
#endif
}

// -----------------------------------------------------------------------------
// C. mbarrier + cp.async.bulk (sm_90+): the core of the Hopper async model (the step before TMA in ch07)
//    mbarrier = a 64-bit object in shared memory. It counts two things:
//      (1) arrival count  (2) expected transfer bytes (tx-count)
//    The phase flips when the arrival count and the tx-count both reach 0. Parity 0 or 1 tells the phases apart.
//    Flow: init(count=1) -> [thread 0] arrive.expect_tx(bytes) + issue the bulk copy
//          -> every thread spins on try_wait.parity(0). The copy completion (complete_tx) flips the phase.
//    If a thread only arrives first, the arrival count can reach 0 while the tx-count is still 0. The phase then
//    ends before the data arrives. So arrive and expect_tx are merged into one instruction (arrive.expect_tx),
//    and the same thread issues the bulk copy right away.
//    (PTX allows the tx-count to go negative. That is not forbidden. The reason above is the key point.)
// -----------------------------------------------------------------------------
__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%1], %0;\n" :: "r"(count), "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void fence_mbarrier_init() {
  // Makes the init result visible to other threads in the same cluster and to async units (CUTLASS fence_barrier_init).
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__device__ __forceinline__ void mbar_arrive_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%1], %0;\n"
               :: "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait_parity(uint64_t* bar, uint32_t parity) {
  uint32_t addr = smem_u32(bar);
  uint32_t ticks = 0x989680;   // Suspend-time hint for try_wait (same value as CUTLASS)
  // The asm has the same shape as CUTLASS ClusterBarrier::wait (cutlass/arch/barrier.h). The whole asm sits in one PTX { } block,
  // and the labels use fixed names (LAB_WAIT, DONE). A PTX label lives in its innermost { } block, so the labels do not clash
  // when this function is inlined many times in one kernel.
  // It does not depend on GCC-style unique label tokens. The code logic is the same as the verified Korean-edition lab.
  asm volatile(
      "{\n\t"
      ".reg .pred       P1; \n\t"
      "LAB_WAIT: \n\t"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, %2; \n\t"
      "@P1 bra DONE; \n\t"
      "bra     LAB_WAIT; \n\t"
      "DONE: \n\t"
      "}"
      :
      : "r"(addr), "r"(parity), "r"(ticks)
      : "memory");
}
__device__ __forceinline__ void bulk_g2s(void* smem_dst, const void* gmem_src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               :: "r"(smem_u32(smem_dst)), "l"(gmem_src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}

// D. fence.proxy.async: two "proxies" (memory access paths) do not see each other's writes automatically.
//    Normal ld/st use the generic proxy. cp.async.bulk and TMA use the async proxy.
//    After a generic write changes smem, the async proxy must read it and write it to global. The write must be visible
//    to the async proxy first. Use fence.proxy.async.shared::cta for that.
//    If you skip it, stale smem values can reach global. This is a data race that fails only sometimes, so it is very hard to find.
__device__ __forceinline__ void fence_proxy_async_smem() {
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
__device__ __forceinline__ void bulk_s2g(void* gmem_dst, const void* smem_src, uint32_t bytes) {
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;\n"
               :: "l"(gmem_dst), "r"(smem_u32(smem_src)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bulk_commit() { asm volatile("cp.async.bulk.commit_group;"); }
__device__ __forceinline__ void bulk_wait_read0() { asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory"); }

constexpr int BULK_F = 1024;                      // 4 KiB. The bulk copy size must be a multiple of 16 B.
constexpr int BULK_ITERS = 2;                     // Each block handles 2 tiles in a row with the same mbarrier, so the phase goes 0 -> 1 -> 2

__global__ void k_bulk_mbarrier(const float* __restrict__ in, float* __restrict__ out, int* ran) {
#if defined(LAB_SM90)
  if (blockIdx.x == 0 && threadIdx.x == 0) *ran = 1;
  __shared__ __align__(128) float tile[BULK_F];
  __shared__ __align__(8) uint64_t bar;
  const uint32_t bytes = BULK_F * sizeof(float);

  if (threadIdx.x == 0) {
    mbar_init(&bar, 1);                           // Arrival count = 1 (only thread 0 arrives)
    fence_mbarrier_init();
  }
  __syncthreads();                                // Use the barrier only after init is visible to all threads

  for (int it = 0; it < BULK_ITERS; ++it) {
    const float* g_in = in + ((size_t)blockIdx.x * BULK_ITERS + it) * BULK_F;
    float* g_out = out + ((size_t)blockIdx.x * BULK_ITERS + it) * BULK_F;

    if (threadIdx.x == 0) {
      mbar_arrive_expect_tx(&bar, bytes);         // Register one arrival and 4096 B of expected transfer
      bulk_g2s(tile, g_in, bytes, &bar);          // One thread issues the whole 4 KiB copy asynchronously (the 1D version of TMA)
    }
    // The same barrier is reused, so the parity to wait for flips on every pass: it = 0 -> 0, it = 1 -> 1.
    // If it = 1 used parity 0, phase 0 is already done, so try_wait returns true at once.
    // The read would then happen before the new data arrives, and old values would mix in (wrong result).
    // If it = 0 waited for parity 1, parity 1 is the previous phase for a freshly initialized barrier (phase 0), and PTX treats it as complete.
    // try_wait returns true at once, so the read happens before the data arrives (early pass, old values). This is not a hang. CUTLASS sm90_pipeline.hpp also starts the producer at phase 1 for the same reason.
    mbar_wait_parity(&bar, it & 1);               // Wait until phase it completes (data arrived). All threads spin.

    for (int j = threadIdx.x; j < BULK_F; j += blockDim.x) tile[j] += 1.0f;   // generic proxy write
    fence_proxy_async_smem();                     // ★ Make the generic write visible to the async proxy
    __syncthreads();                              // Issue the copy only after every thread finishes its fence and write

    if (threadIdx.x == 0) {
      bulk_s2g(g_out, tile, bytes);               // The async proxy reads smem and writes it to global
      bulk_commit();
      bulk_wait_read0();                          // Wait for the smem read to finish. Then the next pass can overwrite the tile safely (WAR hazard)
    }
  }
#endif
}

// ------------------------------- host ----------------------------------------
static double max_abs_err(const std::vector<float>& a, const std::vector<float>& b) {
  double m = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    // fmax(m, NaN) returns m: a NaN would be skipped and an all-NaN output would report error 0.
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return INFINITY;
    m = fmax(m, fabs((double)a[i] - b[i]));
  }
  return m;
}

int main() {
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  int cc = prop.major * 10 + prop.minor;
  printf("device: %s (sm_%d)\n", prop.name, cc);

  const int blocks = 64, tiles = 8;
  const size_t N = (size_t)blocks * tiles * TILE_F;
  std::vector<float> h(N), ref(N), got(N);
  for (size_t i = 0; i < N; ++i) h[i] = (float)(i % 977) * 0.5f;
  float *d_in, *d_out;
  CUDA_CHECK(cudaMalloc(&d_in, N * 4));
  CUDA_CHECK(cudaMalloc(&d_out, N * 4));
  CUDA_CHECK(cudaMemcpy(d_in, h.data(), N * 4, cudaMemcpyHostToDevice));
  bool ok = true;
  int* d_ran;                                  // Checks whether the kernel body really ran (whether the build contains the code)
  CUDA_CHECK(cudaMalloc(&d_ran, sizeof(int)));
  int h_ran = 0;

  // A
  k_ld_nc<<<(unsigned)((N + 255) / 256), 256>>>(d_in, d_out, (int)N);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaMemcpy(got.data(), d_out, N * 4, cudaMemcpyDeviceToHost));
  for (size_t i = 0; i < N; ++i) ref[i] = h[i] * 2.0f;
  double eA = max_abs_err(ref, got);
  printf("[A] ld.global.nc     : max|err| = %.3g\n", eA);
  ok &= (eA == 0.0);

  // B (sm_80+)
  if (cc >= 80) {
    CUDA_CHECK(cudaMemset(d_out, 0, N * 4));
    CUDA_CHECK(cudaMemset(d_ran, 0, sizeof(int)));
    k_cp_async_pipeline<<<blocks, THREADS>>>(d_in, d_out, tiles, d_ran);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(&h_ran, d_ran, sizeof(int), cudaMemcpyDeviceToHost));
    if (!h_ran) {
      printf("[B] SKIP (this binary was built for a target below sm_80, so the cp.async body is empty)\n");
    } else {
    CUDA_CHECK(cudaMemcpy(got.data(), d_out, N * 4, cudaMemcpyDeviceToHost));
    for (int b = 0; b < blocks; ++b)
      for (int t = 0; t < tiles; ++t)
        for (int j = 0; j < TILE_F; ++j) {
          size_t o = ((size_t)b * tiles + t) * TILE_F;
          ref[o + j] = h[o + TILE_F - 1 - j] + 1.0f;       // reversed order inside the tile, plus 1
        }
    double eB = max_abs_err(ref, got);
    printf("[B] cp.async 2-stage : max|err| = %.3g\n", eB);
    ok &= (eB == 0.0);
    }
  } else {
    printf("[B] SKIP (needs sm_80+)\n");
  }

  // C/D (sm_90+)
  if (cc >= 90) {
    CUDA_CHECK(cudaMemset(d_out, 0, N * 4));
    CUDA_CHECK(cudaMemset(d_ran, 0, sizeof(int)));
    k_bulk_mbarrier<<<(unsigned)(N / (BULK_F * BULK_ITERS)), 128>>>(d_in, d_out, d_ran);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(&h_ran, d_ran, sizeof(int), cudaMemcpyDeviceToHost));
    if (!h_ran) {
      printf("[C/D] SKIP (this binary was built for a target below sm_90, so the mbarrier/bulk body is empty: rebuild with -arch=sm_90)\n");
    } else {
    CUDA_CHECK(cudaMemcpy(got.data(), d_out, N * 4, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < N; ++i) ref[i] = h[i] + 1.0f;
    double eC = max_abs_err(ref, got);
    printf("[C/D] bulk+mbarrier  : max|err| = %.3g\n", eC);
    ok &= (eC == 0.0);
    }
  } else {
    printf("[C/D] SKIP (needs sm_90+; mbarrier expect_tx + cp.async.bulk)\n");
  }

  CUDA_CHECK(cudaFree(d_in));
  CUDA_CHECK(cudaFree(d_out));
  CUDA_CHECK(cudaFree(d_ran));
  printf(ok ? "ALL CHECKS PASSED\n" : "SOME CHECKS FAILED\n");
  return ok ? 0 : 1;
}

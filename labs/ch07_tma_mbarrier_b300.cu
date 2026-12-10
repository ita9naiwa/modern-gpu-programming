// ch07_tma_mbarrier_b300.cu -- the TMA + mbarrier producer/consumer pipeline of chapter 7 as a real kernel.
// Origin: written for this book from the PTX ISA (cp.async.bulk.tensor, mbarrier.expect_tx / try_wait.parity) and the
//         CUTLASS sm90 pipeline pattern (https://github.com/NVIDIA/cutlass tag v4.6.1, include/cutlass/pipeline/sm90_pipeline.hpp,
//         commit e05f953a5b3d38adc240df2ff928e0421c2abba3).  No CUTLASS header is needed: raw PTX only.
// Verified on B300 (sm_103a, CUDA 13.4 nvcc): see the B300 environment box of chapter 5.
//
// Build: nvcc -O3 -std=c++17 -arch=sm_103a ch07_tma_mbarrier_b300.cu -o ch07_b300     (no -lcuda: the driver entry point
//        cuTensorMapEncodeTiled is fetched with cudaGetDriverEntryPoint)
// Run:   ./ch07_b300 [N=8192]    -> last line ALL CHECKS PASSED
//
// What it does: a persistent grid (1 CTA per SM) streams an N x N bf16 matrix through shared memory with TMA
//   (64x64 tiles, 8 KiB, SWIZZLE_128B) and writes it back to a second matrix with ordinary 16-byte stores.
//   warp 0, lane 0  = producer: waits empty[s], mbarrier.arrive.expect_tx(full[s], 8192 B), issues cp.async.bulk.tensor.2d
//   warps 1..4      = consumers: wait full[s] (try_wait.parity), un-swizzle by hand (chunk ^ (row & 7)), store, arrive empty[s]
//   full[s]  : init count 1 (the producer's arrive) + transaction bytes;  empty[s]: init count 4 (one arrive per consumer warp)
//   The copy is bit-exact only if the TMA swizzle, the byte count of expect_tx and the phase parities are all right,
//   so the output matrix is compared with the input bit for bit.  Pipeline depth (STAGES) is swept to show what the ring buys.
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(2);} } while (0)

constexpr int TM = 64, TK = 64;                         // tile: 64 rows x 64 bf16 (128 B inner = one SWIZZLE_128B span)
constexpr int TILE_BYTES = TM * TK * 2;                 // 8192
constexpr int NCONS_WARPS = 4;

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, uint32_t cnt) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(cnt));
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) {   // producer arrival + announce bytes
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nWAIT_%=:\n"
               "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
               "@!p bra WAIT_%=;\n}" :: "r"(smem_u32(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ void tma_load_2d(void* dst, const CUtensorMap* map, uint64_t* bar, int x, int y) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
               :: "r"(smem_u32(dst)), "l"((uint64_t)map), "r"(smem_u32(bar)), "r"(x), "r"(y) : "memory");
}

template <int STAGES>
__global__ void __launch_bounds__(32 * (1 + NCONS_WARPS))
tma_copy(const __grid_constant__ CUtensorMap map, __nv_bfloat16* __restrict__ out, int N) {
  extern __shared__ uint8_t dsmem[];
  uint8_t* base = (uint8_t*)(((uintptr_t)dsmem + 1023) & ~(uintptr_t)1023);     // SWIZZLE_128B needs 1024 B alignment
  uint8_t* tiles = base;                                                         // STAGES x 8 KiB
  uint64_t* full = (uint64_t*)(base + STAGES * TILE_BYTES);
  uint64_t* empty = full + STAGES;
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (threadIdx.x == 0) {
    for (int s = 0; s < STAGES; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], NCONS_WARPS); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");           // make init visible to the async proxy
  }
  __syncthreads();
  const int tiles_n = N / TK, ntiles = (N / TM) * tiles_n;
  if (warp == 0) {
    if (lane == 0) {                                                             // ---- producer
      int i = 0;
      for (int t = blockIdx.x; t < ntiles; t += gridDim.x, ++i) {
        int s = i % STAGES; uint32_t ph = (i / STAGES) & 1;
        mbar_wait(&empty[s], ph ^ 1);                                            // first lap passes at once (parity trick)
        mbar_expect_tx(&full[s], TILE_BYTES);
        tma_load_2d(tiles + s * TILE_BYTES, &map, &full[s], (t % tiles_n) * TK, (t / tiles_n) * TM);
      }
    }
  } else {                                                                       // ---- consumers (128 threads)
    int tid = threadIdx.x - 32, i = 0;
    for (int t = blockIdx.x; t < ntiles; t += gridDim.x, ++i) {
      int s = i % STAGES; uint32_t ph = (i / STAGES) & 1;
      mbar_wait(&full[s], ph);
      const uint8_t* tile = tiles + s * TILE_BYTES;
      int ty = t / tiles_n, tx = t % tiles_n;
      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        int idx = tid + 128 * k, row = idx >> 3, chunk = idx & 7;
        uint4 v = *(const uint4*)(tile + row * 128 + ((chunk ^ (row & 7)) << 4));   // SWIZZLE_128B: 16 B chunk ^= row % 8
        *(uint4*)(out + (size_t)(ty * TM + row) * N + tx * TK + chunk * 8) = v;
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(&empty[s]);                                     // this warp is done with stage s
    }
  }
}

typedef CUresult (*EncodeFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                             const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                             CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

template <int S> static float run(const CUtensorMap& map, __nv_bfloat16* dout, int N, int sms, bool& ok) {
  size_t smem = S * TILE_BYTES + 2 * S * 8 + 1024;
  CK(cudaFuncSetAttribute(tma_copy<S>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
  auto go = [&] { tma_copy<S><<<sms, 32 * (1 + NCONS_WARPS), smem>>>(map, dout, N); };
  go(); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
  std::vector<float> ms; cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
  for (int t = 0; t < 9; ++t) { CK(cudaEventRecord(a)); go(); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
    float m; CK(cudaEventElapsedTime(&m, a, b)); ms.push_back(m); }
  std::sort(ms.begin(), ms.end());
  double bytes = 2.0 * N * N * 2;
  printf("  STAGES=%d  smem/CTA=%6.1f KiB  median %7.4f ms  min %7.4f  max %7.4f   %7.1f GB/s (read+write, median)\n",
         S, smem / 1024.0, ms[4], ms[0], ms[8], bytes / (ms[4] * 1e-3) / 1e9);
  ok = true; return ms[4];
}

int main(int argc, char** argv) {
  int N = argc > 1 ? atoi(argv[1]) : 8192;
  int dev; cudaDeviceProp p; CK(cudaGetDevice(&dev)); CK(cudaGetDeviceProperties(&p, dev));
  printf("device: %s cc %d.%d, %d SMs;  matrix %d x %d bf16 (%.1f MiB), tile %dx%d (%d B), persistent grid = %d CTAs\n",
         p.name, p.major, p.minor, p.multiProcessorCount, N, N, (double)N * N * 2 / 1048576, TM, TK, TILE_BYTES, p.multiProcessorCount);
  size_t n = (size_t)N * N;
  std::vector<uint16_t> h(n); uint32_t x = 12345;
  for (size_t i = 0; i < n; ++i) { x = x * 1664525u + 1013904223u; h[i] = (uint16_t)(x >> 16); }   // arbitrary bit patterns
  __nv_bfloat16 *din, *dout; CK(cudaMalloc(&din, n * 2)); CK(cudaMalloc(&dout, n * 2));
  CK(cudaMemcpy(din, h.data(), n * 2, cudaMemcpyHostToDevice));

  void* fn = nullptr; cudaDriverEntryPointQueryResult q;
  CK(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fn, cudaEnableDefault, &q));
  CUtensorMap map;
  cuuint64_t gdim[2] = {(cuuint64_t)N, (cuuint64_t)N}, gstride[1] = {(cuuint64_t)N * 2};
  cuuint32_t box[2] = {TK, TM}, es[2] = {1, 1};
  CUresult rc = ((EncodeFn)fn)(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, din, gdim, gstride, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                               CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (rc != CUDA_SUCCESS) { printf("cuTensorMapEncodeTiled failed: %d\n", (int)rc); return 2; }

  int fails = 0; bool ok;
  printf("\n[TMA + mbarrier ring] copy via smem, STAGES sweep, 1 warm-up + 9 timed launches each:\n");
  float t1 = 0, t4 = 0;
  std::vector<uint16_t> g(n);
  auto check = [&](const char* what) {
    CK(cudaMemcpy(g.data(), dout, n * 2, cudaMemcpyDeviceToHost));
    size_t bad = 0; for (size_t i = 0; i < n; ++i) bad += g[i] != h[i];
    printf("    bit-exact check after %s: %zu / %zu mismatching elements\n", what, bad, n); fails += bad != 0; };
  CK(cudaMemset(dout, 0, n * 2)); t1 = run<1>(map, dout, N, p.multiProcessorCount, ok); check("STAGES=1");
  CK(cudaMemset(dout, 0, n * 2)); run<2>(map, dout, N, p.multiProcessorCount, ok); check("STAGES=2");
  CK(cudaMemset(dout, 0, n * 2)); t4 = run<4>(map, dout, N, p.multiProcessorCount, ok); check("STAGES=4");
  CK(cudaMemset(dout, 0, n * 2)); run<8>(map, dout, N, p.multiProcessorCount, ok); check("STAGES=8");
  printf("  speed-up of STAGES=4 over STAGES=1 (median): x%.2f\n", t1 / t4);

  // reference: device-to-device cudaMemcpy of the same bytes
  { cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b)); std::vector<float> ms;
    CK(cudaMemcpy(dout, din, n * 2, cudaMemcpyDeviceToDevice));
    for (int t = 0; t < 9; ++t) { CK(cudaEventRecord(a)); CK(cudaMemcpyAsync(dout, din, n * 2, cudaMemcpyDeviceToDevice)); CK(cudaEventRecord(b));
      CK(cudaEventSynchronize(b)); float m; CK(cudaEventElapsedTime(&m, a, b)); ms.push_back(m); }
    std::sort(ms.begin(), ms.end());
    printf("  reference cudaMemcpy D2D same bytes: median %7.4f ms  min %7.4f  max %7.4f   %7.1f GB/s (read+write, median)\n",
           ms[4], ms[0], ms[8], 2.0 * n * 2 / (ms[4] * 1e-3) / 1e9); }

  if (fails) { printf("\n%d CHECK(S) FAILED\n", fails); return 1; }
  printf("\nALL CHECKS PASSED\n");
  return 0;
}

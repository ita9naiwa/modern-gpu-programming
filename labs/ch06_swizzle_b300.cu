// ch06_swizzle_b300.cu -- real kernels: plain vs padded vs XOR-swizzled shared memory, bank conflicts measured.
// Origin: written for this book (CuTe headers of https://github.com/NVIDIA/cutlass tag v4.6.1, commit
//         e05f953a5b3d38adc240df2ff928e0421c2abba3, are used only for the host-side Swizzle<B,M,S> cross-check).
// Verified on B300 (sm_103a, CUDA 13.4 nvcc): see the B300 environment box of chapter 5.
//
// Build: nvcc -O3 -std=c++17 -arch=sm_103a --expt-relaxed-constexpr -I$CUTLASS/include ch06_swizzle_b300.cu -o ch06_b300
//        (add -DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK if the pip nvcc and CCCL headers differ in minor version)
// Run:   ./ch06_b300             -> prints a table, last line ALL CHECKS PASSED
// Profile bank conflicts (ncu 2025.3, raw SMEM metrics):
//   ncu --metrics l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,\
//       l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum,l1tex__t_requests_pipe_lsu_mem_shared_op_ld.sum ./ch06_b300
//
// Experiment A  (the transpose of ch06 listing 1): 4096x4096 fp32, tile 32x32, block 32x8.
//     plain  tile[32][32]   column read = 32-way conflict
//     pad    tile[32][33]   the book's "+1 column": conflict free
//     swz    tile[32][32] with column index ^ row (a Swizzle<5,0,5> on word offsets): conflict free, no wasted word
// Experiment B  (ldmatrix.x4 of ch06 listing 2/14): a 128x64 half tile (row pitch 128 B), one warp, many repetitions.
//     none   : all 8 rows of a matrix start in banks 0-3          -> 8-way, 8 wavefronts per ldmatrix.x4 phase
//     swz333 : off ^ ((off & 0x1C0) >> 3)  = Swizzle<3,3,3>       -> 1 wavefront per phase
//     The loaded registers are compared with the fragment the PTX ISA defines, so the swizzle is proven transparent.
// Host check C: cute::Swizzle<3,3,3> / <3,4,3> reproduce the numbers quoted in the chapter (378, 756) and the hand formula.
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cute/tensor.hpp>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(2);} } while (0)

constexpr int TILE = 32, ROWS = 8;
enum Mode { PLAIN = 0, PAD = 1, SWZ = 2 };

// ---------------- Experiment A: transpose ---------------------------------------------------------
template <int MODE>
__device__ __forceinline__ int tidx(int r, int c) {
  if (MODE == PAD) return r * (TILE + 1) + c;
  if (MODE == SWZ) return r * TILE + (c ^ r);          // XOR the column (word) index with the row: bijection per row
  return r * TILE + c;
}
template <int MODE>
__global__ void transpose(float* __restrict__ o, const float* __restrict__ in, int width, int height) {
  __shared__ float tile[TILE * (TILE + 1)];
  int x = blockIdx.x * TILE + threadIdx.x, y = blockIdx.y * TILE + threadIdx.y;
  for (int j = 0; j < TILE; j += ROWS) tile[tidx<MODE>(threadIdx.y + j, threadIdx.x)] = in[(y + j) * width + x];
  __syncthreads();
  x = blockIdx.y * TILE + threadIdx.x; y = blockIdx.x * TILE + threadIdx.y;
  for (int j = 0; j < TILE; j += ROWS) o[(y + j) * height + x] = tile[tidx<MODE>(threadIdx.x, threadIdx.y + j)];
}
// pure shared-memory column-read loop (no global traffic in the loop): isolates the bank effect
template <int MODE>
__global__ void colread(float* out, int reps) {
  __shared__ float tile[TILE * (TILE + 1)];
  for (int j = 0; j < TILE; j += ROWS) tile[tidx<MODE>(threadIdx.y + j, threadIdx.x)] = (float)((threadIdx.y + j) * TILE + threadIdx.x);
  __syncthreads();
  float acc = 0.f;
  for (int r = 0; r < reps; ++r)
    for (int j = 0; j < TILE; j += ROWS) acc += tile[tidx<MODE>(threadIdx.x, (threadIdx.y + j + r) & (TILE - 1))];
  out[blockIdx.x * 256 + threadIdx.y * 32 + threadIdx.x] = acc;
}

// ---------------- Experiment B: ldmatrix.x4 -------------------------------------------------------
__device__ __forceinline__ int swz333(int off) { return off ^ ((off & 0x1C0) >> 3); }
template <bool SW>
__global__ void ldsm_kernel(const uint16_t* g, uint32_t* out, int reps) {
  __shared__ __align__(1024) uint16_t s[128 * 64];
  int lane = threadIdx.x;                            // one warp per block
  for (int i = lane; i < 128 * 64; i += 32) s[SW ? swz333(i) : i] = g[i];   // writes use the same function
  __syncwarp();
  int j = lane >> 3, i = lane & 7;
  int r = (j & 1) * 8 + i, c = (j >> 1) * 8;
  uint32_t r0 = 0, r1 = 0, r2 = 0, r3 = 0, x0, x1, x2, x3;
  for (int rep = 0; rep < reps; ++rep) {
    int k0 = (rep & 3) * 16;                          // walk the 4 k-slices of the 64-wide tile
    int off = (r + 16 * (rep & 7)) * 64 + k0 + c;     // 8 different 16-row blocks
    if (SW) off = swz333(off);
    uint32_t addr = (uint32_t)__cvta_generic_to_shared(s + off);
    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(x0), "=r"(x1), "=r"(x2), "=r"(x3) : "r"(addr));
    r0 ^= x0; r1 ^= x1; r2 ^= x2; r3 ^= x3;           // keep the loads alive; checksum compared with the host
  }
  uint32_t* o = out + (blockIdx.x * 32 + lane) * 4;   // each CTA writes its own 128 words (no two CTAs write the same word)
  o[0] = r0; o[1] = r1; o[2] = r2; o[3] = r3;
}

template <class F> static void time_ms(F f, int trials, std::vector<float>& ms) {
  cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
  f(); CK(cudaDeviceSynchronize());                   // warm-up
  for (int t = 0; t < trials; ++t) { CK(cudaEventRecord(a)); f(); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
    float m; CK(cudaEventElapsedTime(&m, a, b)); ms.push_back(m); }
  std::sort(ms.begin(), ms.end());
}
static void row(const char* name, std::vector<float>& ms, const char* extra) {
  printf("  %-22s median %8.4f ms   min %8.4f   max %8.4f   %s\n", name, ms[ms.size() / 2], ms.front(), ms.back(), extra);
}

int main() {
  int fails = 0, dev; cudaDeviceProp p; CK(cudaGetDevice(&dev)); CK(cudaGetDeviceProperties(&p, dev));
  printf("device: %s cc %d.%d, %d SMs\n", p.name, p.major, p.minor, p.multiProcessorCount);
  const int TRIALS = 7;

  // ---- A1: full transpose, correctness + bandwidth
  {
    const int W = 4096, H = 4096; size_t n = (size_t)W * H;
    std::vector<float> h(n), ref(n), got(n);
    for (size_t i = 0; i < n; ++i) h[i] = (float)(i % 9973);
    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) ref[(size_t)x * H + y] = h[(size_t)y * W + x];
    float *di, *dout; CK(cudaMalloc(&di, n * 4)); CK(cudaMalloc(&dout, n * 4));
    CK(cudaMemcpy(di, h.data(), n * 4, cudaMemcpyHostToDevice));
    dim3 grid(W / TILE, H / TILE), blk(TILE, ROWS);
    printf("\n[A] transpose %dx%d fp32 (%.1f MiB read + %.1f MiB written), tile 32x32, block 32x8, %d trials after 1 warm-up\n",
           W, H, n * 4 / 1048576.0, n * 4 / 1048576.0, TRIALS);
    const char* names[3] = {"plain  [32][32]", "pad    [32][33]", "swz    [32][32]^"};
    for (int m = 0; m < 3; ++m) {
      auto launch = [&] {
        if (m == 0) transpose<PLAIN><<<grid, blk>>>(dout, di, W, H);
        if (m == 1) transpose<PAD><<<grid, blk>>>(dout, di, W, H);
        if (m == 2) transpose<SWZ><<<grid, blk>>>(dout, di, W, H); };
      CK(cudaMemset(dout, 0, n * 4)); launch(); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
      CK(cudaMemcpy(got.data(), dout, n * 4, cudaMemcpyDeviceToHost));
      double me = 0; for (size_t i = 0; i < n; ++i) me = std::max(me, (double)fabsf(got[i] - ref[i]));
      std::vector<float> ms; time_ms(launch, TRIALS, ms);
      char ex[96]; snprintf(ex, sizeof ex, "max|err|=%g  %.0f GB/s (2*%zu B / median)", me, 2.0 * n * 4 / (ms[ms.size() / 2] * 1e-3) / 1e9, n * 4);
      row(names[m], ms, ex); fails += me != 0;
    }
    cudaFree(di); cudaFree(dout);
  }
  // ---- A2: shared-memory-only column read loop
  {
    const int reps = 4096, blocks = p.multiProcessorCount * 4;
    float* d; CK(cudaMalloc(&d, blocks * 256 * 4));
    printf("\n[A2] colread: %d blocks x 256 threads, each thread %d x 4 smem column reads (no global traffic in the loop)\n", blocks, reps);
    const char* names[3] = {"plain  [32][32]", "pad    [32][33]", "swz    [32][32]^"};
    double med[3];
    for (int m = 0; m < 3; ++m) {
      auto launch = [&] {
        if (m == 0) colread<PLAIN><<<blocks, dim3(32, 8)>>>(d, reps);
        if (m == 1) colread<PAD><<<blocks, dim3(32, 8)>>>(d, reps);
        if (m == 2) colread<SWZ><<<blocks, dim3(32, 8)>>>(d, reps); };
      std::vector<float> ms; time_ms(launch, TRIALS, ms); med[m] = ms[ms.size() / 2];
      char ex[64]; snprintf(ex, sizeof ex, "(x%.2f vs plain)", med[0] / ms[ms.size() / 2]); row(names[m], ms, m ? ex : "");
    }
    // result check: every variant must give the same per-thread sums as the plain layout (same data, same indices)
    std::vector<float> a(blocks * 256), b(blocks * 256); bool same = true;
    colread<PLAIN><<<blocks, dim3(32, 8)>>>(d, reps); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(a.data(), d, a.size() * 4, cudaMemcpyDeviceToHost));
    colread<PAD><<<blocks, dim3(32, 8)>>>(d, reps);   CK(cudaDeviceSynchronize()); CK(cudaMemcpy(b.data(), d, b.size() * 4, cudaMemcpyDeviceToHost)); same &= a == b;
    colread<SWZ><<<blocks, dim3(32, 8)>>>(d, reps);   CK(cudaDeviceSynchronize()); CK(cudaMemcpy(b.data(), d, b.size() * 4, cudaMemcpyDeviceToHost)); same &= a == b;
    printf("  colread results identical across layouts: %s\n", same ? "yes" : "NO"); fails += !same;
    cudaFree(d);
  }
  // ---- B: ldmatrix
  {
    std::vector<uint16_t> h(128 * 64); for (int i = 0; i < 128 * 64; ++i) h[i] = (uint16_t)(i * 7 + 3);
    uint16_t* dg; uint32_t* dout;
    const int reps = 1 << 16, blocks = p.multiProcessorCount * 8;
    CK(cudaMalloc(&dg, h.size() * 2)); CK(cudaMalloc(&dout, (size_t)blocks * 128 * 4));
    CK(cudaMemcpy(dg, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
    // expected: thread t, matrix m of nrep calls -> XOR of 32-bit words (row t/4, cols 2*(t%4), +1) of the 8x8 matrix m
    auto expected = [&](int nrep, uint32_t* e) {
      for (int i = 0; i < 128; ++i) e[i] = 0;
      for (int rep = 0; rep < nrep; ++rep) for (int t = 0; t < 32; ++t) for (int m = 0; m < 4; ++m) {
        int k0 = (rep & 3) * 16, rr = (m & 1) * 8 + (t / 4) + 16 * (rep & 7), cc = k0 + (m >> 1) * 8 + 2 * (t % 4);
        e[t * 4 + m] ^= (uint32_t)h[rr * 64 + cc] | ((uint32_t)h[rr * 64 + cc + 1] << 16);
      }
    };
    // Correctness: 9 calls (odd, and not a multiple of 8). With 2^16 calls every fragment XORs to zero, so that check could not fail.
    const int CHECK_REPS = 9;
    uint32_t exp9[128], got[128];
    expected(CHECK_REPS, exp9);
    printf("\n[B] ldmatrix.x4.m8n8.b16 on a 128x64 half tile (row pitch 128 B)\n");
    for (int sw = 0; sw < 2; ++sw) {
      if (sw) ldsm_kernel<true><<<1, 32>>>(dg, dout, CHECK_REPS); else ldsm_kernel<false><<<1, 32>>>(dg, dout, CHECK_REPS);
      CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
      CK(cudaMemcpy(got, dout, sizeof got, cudaMemcpyDeviceToHost));
      int bad = 0; for (int i = 0; i < 128; ++i) bad += got[i] != exp9[i];
      printf("  correctness %-15s %d ldmatrix calls: fragment mismatches=%d/128 words\n", sw ? "swz333" : "none", CHECK_REPS, bad);
      fails += bad != 0;
    }
    // Timing run
    printf("  timing: %d ldmatrix per warp, %d blocks x 1 warp\n", reps, blocks);
    double med[2];
    for (int sw = 0; sw < 2; ++sw) {
      auto launch = [&] { if (sw) ldsm_kernel<true><<<blocks, 32>>>(dg, dout, reps); else ldsm_kernel<false><<<blocks, 32>>>(dg, dout, reps); };
      std::vector<float> ms; time_ms(launch, TRIALS, ms); med[sw] = ms[ms.size() / 2];
      row(sw ? "ldmatrix swz333" : "ldmatrix none", ms, "");
    }
    printf("  ldmatrix none / swz333 time ratio = %.2f\n", med[0] / med[1]);
    cudaFree(dg); cudaFree(dout);
  }
  // ---- C: CuTe Swizzle cross-check (host)
  {
    using namespace cute;
    auto atom_80 = composition(Swizzle<3, 3, 3>{}, Layout<Shape<_8, _64>, Stride<_64, _1>>{});
    auto sA_80 = tile_to_shape(atom_80, Shape<_128, _64>{});
    int v = sA_80(5, 18);
    int byte_sw = Swizzle<3, 4, 3>{}(2 * 338);
    bool ok = v == 378 && byte_sw == 756, formula = true;
    for (int o = 0; o < 128 * 64; ++o) formula &= (Swizzle<3, 3, 3>{}(o) == (o ^ ((o & 0x1C0) >> 3)));
    printf("\n[C] CuTe: sA_80(5,18) = %d (chapter: 378), Swizzle<3,4,3>(2*338) = %d (chapter: 756), "
           "Swizzle<3,3,3> == hand formula on 8192 offsets: %s\n", v, byte_sw, formula ? "yes" : "NO");
    fails += !(ok && formula);
  }
  if (fails) { printf("\n%d CHECK(S) FAILED\n", fails); return 1; }
  printf("\nALL CHECKS PASSED\n");
  return 0;
}

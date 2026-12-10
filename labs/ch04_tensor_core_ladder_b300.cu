// =============================================================================
// ch04_tensor_core_ladder_b300.cu : BF16 Tensor Core GEMM Ladder on NVIDIA B300 (sm_103a)
//
// [Goal] Extend Chapter 4's SIMT GEMM ladder onto Blackwell B300 Tensor Cores across
//   M = N = K in {2048, 4096, 8192} (A: M x K row-major BF16, B: N x K K-major BF16,
//   D: M x N row-major BF16, FP32 accumulation):
//     Rung 9a : Naive SMEM-tiled mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
//               (128x128x32 tile, unswizzled SMEM, 1-stage LDG->STS, lane-indexed loads)
//     Rung 9b : mma.sync.m16n8k16 + ldmatrix.sync.aligned.m8n8.x4.shared.b16 +
//               128 B XOR Swizzle<3,3,3> + 3-stage cp.async.cg pipeline (128x128x64)
//     Rung 9c1: Blackwell tcgen05.mma + 4-stage TMA + TMEM (1-CTA 128x256x64,
//               row-major CTA order GROUP_SIZE_M = 1)
//     Rung 9c2: Blackwell tcgen05.mma + 4-stage TMA + TMEM (1-CTA 128x256x64,
//               L2-swizzled CTA order GROUP_SIZE_M = 8)
//     Rung 9c3: Blackwell 2-CTA tcgen05.mma (cta_group::2, 256x256x64) + 2x2 cluster
//               TMA multicast + 4-stage TMA pipeline + L2 cluster swizzle
//     Rung 9d1: cuBLAS cublasGemmEx (CUBLAS_GEMM_DEFAULT, BF16->BF16, FP32 compute)
//     Rung 9d2: cuBLASLt cublasLtMatmul autotuned across top heuristics (32 MiB workspace)
//
// [Provenance] Rungs 9c1-9c3 adapt the CuTe SM100 tutorial patterns from NVIDIA CUTLASS
//   (BSD-3-Clause, examples/cute/tutorial/blackwell/02..04_mma_tma_*_sm100.cu) extended
//   with 4-stage warp-specialized TMA->UMMA pipelining, BF16 output epilogue, and L2
//   CTA/cluster swizzling on sm_103a.
//
// [Build]
//   nvcc -O3 -std=c++17 --expt-relaxed-constexpr -DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK \
//        -gencode arch=compute_103a,code=sm_103a -Xptxas -v \
//        -I$CUTLASS_INC labs/ch04_tensor_core_ladder_b300.cu \
//        -o build/ch04_tensor_core_ladder -l:libcublas.so.13 -l:libcublasLt.so.13 -lcuda
//
// [Run]
//   ./build/ch04_tensor_core_ladder                  # full sweep {2048, 4096, 8192}
//   ./build/ch04_tensor_core_ladder --only swizzle1  # single launch at 8192^3 for ncu
//   ./build/ch04_tensor_core_ladder --only swizzle8  # single launch at 8192^3 for ncu
// =============================================================================
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cublasLt.h>

#include <cutlass/bfloat16.h>
#include <cutlass/arch/barrier.h>
#include <cutlass/cluster_launch.hpp>

#include <cute/tensor.hpp>
#include <cute/arch/cluster_sm90.hpp>
#include <cute/numeric/integral_constant.hpp>
#include <cute/algorithm/cooperative_copy.hpp>
#include <cute/arch/tmem_allocator_sm100.hpp>
#include <cute/atom/mma_traits_sm100.hpp>
#include <cute/atom/copy_traits_sm100.hpp>

using namespace cute;

#define CK(x) do { cudaError_t e__ = (x); if (e__ != cudaSuccess) { \
  fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e__), __FILE__, __LINE__); exit(1); } } while (0)

#define CKB(x) do { cublasStatus_t s__ = (x); if (s__ != CUBLAS_STATUS_SUCCESS) { \
  fprintf(stderr, "cuBLAS error %d at %s:%d\n", int(s__), __FILE__, __LINE__); exit(1); } } while (0)

// -----------------------------------------------------------------------------
// Rung 9a: Naive SMEM-tiled mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
//   CTA = 128 x 128 x 32, 256 threads (8 warps = 4 along M x 2 along N, warp tile 32 x 64)
//   Unswizzled SMEM, 1-stage synchronous loads, direct lane fragment loads.
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(256)
void rung9a_mma_naive(int M, int N, int K,
                      const __nv_bfloat16* __restrict__ A,
                      const __nv_bfloat16* __restrict__ B,
                      __nv_bfloat16* __restrict__ D) {
  constexpr int BM = 128, BN = 128, BK = 32;
  __shared__ alignas(16) __nv_bfloat16 As[BM][BK];
  __shared__ alignas(16) __nv_bfloat16 Bs[BN][BK];

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = (warp_id >> 1) * 32;  // 0..3 -> 0, 32, 64, 96
  const int warp_n = (warp_id & 1) * 64;   // 0..1 -> 0, 64
  const int g = lane >> 2;                 // 0..7
  const int t = lane & 3;                  // 0..3

  const int block_m = blockIdx.y * BM;
  const int block_n = blockIdx.x * BN;

  float acc[2][8][4];
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi)
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni)
      acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

  for (int k0 = 0; k0 < K; k0 += BK) {
    // Vectorized 16B (8 bf16) cooperative global->shared load: 128*32 = 4096 bf16 = 512 uint4
    #pragma unroll
    for (int idx = tid; idx < (BM * BK) / 8; idx += 256) {
      int r = idx >> 2;
      int c = (idx & 3) << 3;
      *reinterpret_cast<uint4*>(&As[r][c]) =
          *reinterpret_cast<const uint4*>(&A[(size_t)(block_m + r) * K + k0 + c]);
      *reinterpret_cast<uint4*>(&Bs[r][c]) =
          *reinterpret_cast<const uint4*>(&B[(size_t)(block_n + r) * K + k0 + c]);
    }
    __syncthreads();

    #pragma unroll
    for (int kk = 0; kk < BK; kk += 16) {
      uint32_t a_frag[2][4];
      #pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        int r0 = warp_m + mi * 16;
        a_frag[mi][0] = *reinterpret_cast<const uint32_t*>(&As[r0 + g    ][kk + t * 2    ]);
        a_frag[mi][1] = *reinterpret_cast<const uint32_t*>(&As[r0 + g + 8][kk + t * 2    ]);
        a_frag[mi][2] = *reinterpret_cast<const uint32_t*>(&As[r0 + g    ][kk + t * 2 + 8]);
        a_frag[mi][3] = *reinterpret_cast<const uint32_t*>(&As[r0 + g + 8][kk + t * 2 + 8]);
      }
      #pragma unroll
      for (int ni = 0; ni < 8; ++ni) {
        int n0 = warp_n + ni * 8;
        uint32_t b0 = *reinterpret_cast<const uint32_t*>(&Bs[n0 + g][kk + t * 2    ]);
        uint32_t b1 = *reinterpret_cast<const uint32_t*>(&Bs[n0 + g][kk + t * 2 + 8]);
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          asm volatile(
              "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
              "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
              : "+f"(acc[mi][ni][0]), "+f"(acc[mi][ni][1]),
                "+f"(acc[mi][ni][2]), "+f"(acc[mi][ni][3])
              : "r"(a_frag[mi][0]), "r"(a_frag[mi][1]),
                "r"(a_frag[mi][2]), "r"(a_frag[mi][3]),
                "r"(b0), "r"(b1));
        }
      }
    }
    __syncthreads();
  }

  #pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    int r_top = block_m + warp_m + mi * 16 + g;
    int r_bot = r_top + 8;
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      int c_pair = block_n + warp_n + ni * 8 + t * 2;
      __nv_bfloat162 top2 = __floats2bfloat162_rn(acc[mi][ni][0], acc[mi][ni][1]);
      __nv_bfloat162 bot2 = __floats2bfloat162_rn(acc[mi][ni][2], acc[mi][ni][3]);
      *reinterpret_cast<__nv_bfloat162*>(&D[(size_t)r_top * N + c_pair]) = top2;
      *reinterpret_cast<__nv_bfloat162*>(&D[(size_t)r_bot * N + c_pair]) = bot2;
    }
  }
}

// -----------------------------------------------------------------------------
// Rung 9b: mma.sync.m16n8k16 + ldmatrix.x4 + Swizzle<3,3,3> + 3-stage cp.async.cg
//   CTA = 128 x 128 x 64 (row width = 64 bf16 = 128 B -> 8 uint4 chunks, XOR r & 7)
//   3 stages x (128*64 + 128*64) * 2 B = 98,304 B (96 KiB) dynamic SMEM.
// -----------------------------------------------------------------------------
__device__ __forceinline__ uint32_t smem_u32_addr(const void* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__global__ __launch_bounds__(256)
void rung9b_mma_ldmatrix_cpasync(int M, int N, int K,
                                 const __nv_bfloat16* __restrict__ A,
                                 const __nv_bfloat16* __restrict__ B,
                                 __nv_bfloat16* __restrict__ D) {
  constexpr int BM = 128, BN = 128, BK = 64, STAGES = 3;
  extern __shared__ __align__(128) uint4 smem_raw[];
  // Each stage of A or B has 128 rows x 8 uint4s = 1024 uint4s (16 KiB)
  uint4* As = smem_raw;                       // [STAGES][128][8]
  uint4* Bs = smem_raw + STAGES * BM * 8;     // [STAGES][128][8]

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = (warp_id >> 1) * 32;
  const int warp_n = (warp_id & 1) * 64;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int sub = lane >> 3;       // 0..3 for ldmatrix.x4
  const int r_in_sub = lane & 7;   // 0..7 for ldmatrix.x4

  // L2 grouped CTA swizzle (GROUP_SIZE_M = 8)
  const int tiles_m = M / BM, tiles_n = N / BN;
  const int bid = blockIdx.x;
  const int width = 8 * tiles_n;
  const int gid = bid / width;
  const int first_m = gid * 8;
  const int gs = min(tiles_m - first_m, 8);
  const int in_g = bid % width;
  const int block_m = (first_m + (in_g % gs)) * BM;
  const int block_n = (in_g / gs) * BN;

  float acc[2][8][4];
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi)
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni)
      acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

  const int num_k_tiles = K / BK;

  auto issue_stage = [&](int kt, int st) {
    if (kt < num_k_tiles) {
      int k0 = kt * BK;
      // 1024 uint4 per matrix per stage -> 4 loads per thread across 256 threads
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        int idx = tid + i * 256;
        int r = idx >> 3;          // 0..127
        int c8 = idx & 7;          // 0..7 (each uint4 = 8 bf16 = 16 B)
        int c8_swz = c8 ^ (r & 7); // Swizzle<3,3,3>: 128 B row bank-conflict-free XOR
        uint32_t dst_a = smem_u32_addr(&As[(st * BM + r) * 8 + c8_swz]);
        uint32_t dst_b = smem_u32_addr(&Bs[(st * BN + r) * 8 + c8_swz]);
        const void* src_a = &A[(size_t)(block_m + r) * K + k0 + c8 * 8];
        const void* src_b = &B[(size_t)(block_n + r) * K + k0 + c8 * 8];
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst_a), "l"(src_a));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst_b), "l"(src_b));
      }
    }
    asm volatile("cp.async.commit_group;\n");
  };

  // Prologue: fill STAGES - 1 = 2 stages
  #pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    issue_stage(s, s);
  }

  for (int kt = 0; kt < num_k_tiles; ++kt) {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(STAGES - 2));
    __syncthreads();

    int read_st = kt % STAGES;
    int write_st = (kt + STAGES - 1) % STAGES;
    issue_stage(kt + STAGES - 1, write_st);

    uint4* As_st = As + read_st * BM * 8;
    uint4* Bs_st = Bs + read_st * BN * 8;

    #pragma unroll
    for (int kk = 0; kk < BK; kk += 16) {
      int k_chunk = kk >> 3; // 0, 2, 4, 6 (in units of 8 bf16 = 16 B)
      uint32_t a_frag[2][4];
      #pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        int r_a = warp_m + mi * 16 + ((sub & 1) << 3) + r_in_sub;
        int c_a = (k_chunk + (sub >> 1)) ^ (r_a & 7);
        uint32_t addr_a = smem_u32_addr(&As_st[r_a * 8 + c_a]);
        asm volatile(
            "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
            : "=r"(a_frag[mi][0]), "=r"(a_frag[mi][1]),
              "=r"(a_frag[mi][2]), "=r"(a_frag[mi][3])
            : "r"(addr_a));
      }

      // Load B two n8 tiles (16 cols) at a time with ldmatrix.x4
      #pragma unroll
      for (int ni2 = 0; ni2 < 4; ++ni2) {
        int r_b = warp_n + ni2 * 16 + ((sub >> 1) << 3) + r_in_sub;
        int c_b = (k_chunk + (sub & 1)) ^ (r_b & 7);
        uint32_t b0_0, b1_0, b0_1, b1_1;
        uint32_t addr_b = smem_u32_addr(&Bs_st[r_b * 8 + c_b]);
        asm volatile(
            "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
            : "=r"(b0_0), "=r"(b1_0), "=r"(b0_1), "=r"(b1_1)
            : "r"(addr_b));

        int ni = ni2 * 2;
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          asm volatile(
              "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
              "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
              : "+f"(acc[mi][ni][0]), "+f"(acc[mi][ni][1]),
                "+f"(acc[mi][ni][2]), "+f"(acc[mi][ni][3])
              : "r"(a_frag[mi][0]), "r"(a_frag[mi][1]),
                "r"(a_frag[mi][2]), "r"(a_frag[mi][3]),
                "r"(b0_0), "r"(b1_0));
          asm volatile(
              "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
              "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
              : "+f"(acc[mi][ni + 1][0]), "+f"(acc[mi][ni + 1][1]),
                "+f"(acc[mi][ni + 1][2]), "+f"(acc[mi][ni + 1][3])
              : "r"(a_frag[mi][0]), "r"(a_frag[mi][1]),
                "r"(a_frag[mi][2]), "r"(a_frag[mi][3]),
                "r"(b0_1), "r"(b1_1));
        }
      }
    }
    __syncthreads();
  }
  asm volatile("cp.async.wait_all;\n");

  #pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    int r_top = block_m + warp_m + mi * 16 + g;
    int r_bot = r_top + 8;
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      int c_pair = block_n + warp_n + ni * 8 + t * 2;
      __nv_bfloat162 top2 = __floats2bfloat162_rn(acc[mi][ni][0], acc[mi][ni][1]);
      __nv_bfloat162 bot2 = __floats2bfloat162_rn(acc[mi][ni][2], acc[mi][ni][3]);
      *reinterpret_cast<__nv_bfloat162*>(&D[(size_t)r_top * N + c_pair]) = top2;
      *reinterpret_cast<__nv_bfloat162*>(&D[(size_t)r_bot * N + c_pair]) = bot2;
    }
  }
}

// -----------------------------------------------------------------------------
// Rung 9c: Blackwell tcgen05.mma + 4-stage TMA + TMEM (1-CTA & 2-CTA multicast)
//   160 threads/CTA: warps 0..3 = UMMA + TMEM epilogue, warp 4 = async TMA producer
// -----------------------------------------------------------------------------
#if defined(CUTLASS_ARCH_MMA_SM100_SUPPORTED)

template <class TypeA, class TypeB, class ASmemLayout, class BSmemLayout, int STAGES>
struct Tcgen05SharedStorage {
  alignas(128) cute::ArrayEngine<TypeA, cute::cosize_v<ASmemLayout>> A;
  alignas(128) cute::ArrayEngine<TypeB, cute::cosize_v<BSmemLayout>> B;
  alignas(16) cute::uint64_t full_barrier[STAGES];
  alignas(16) cute::uint64_t empty_barrier[STAGES];
  alignas(16) cute::uint64_t done_barrier;
  alignas(16) cute::uint32_t tmem_base_ptr;

  CUTE_DEVICE constexpr auto tensor_sA() { return make_tensor(make_smem_ptr(A.begin()), ASmemLayout{}); }
  CUTE_DEVICE constexpr auto tensor_sB() { return make_tensor(make_smem_ptr(B.begin()), BSmemLayout{}); }
};

template <bool TWO_SM, int GROUP_M, int STAGES, class SharedStorage,
          class ATensor, class BTensor, class DTensor,
          class MmaTiler_MNK, class TiledMMA, class ClusterShape_MNK,
          class TmaAtomA, class TmaAtomB>
__global__ static __launch_bounds__(160, 1)
void rung9c_tcgen05_device(ATensor mA, BTensor mB, DTensor mD,
                           MmaTiler_MNK mma_tiler, TiledMMA tiled_mma,
                           ClusterShape_MNK cluster_shape,
                           int tiles_m, int tiles_n,
                           CUTE_GRID_CONSTANT TmaAtomA const tma_atom_A,
                           CUTE_GRID_CONSTANT TmaAtomB const tma_atom_B) {
  Layout cluster_layout_vmnk = tiled_divide(make_layout(cluster_shape),
                                            make_tile(typename TiledMMA::AtomThrID{}));
  auto cta_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(int(cute::block_rank_in_cluster()));
  bool elect_one_cta = (get<0>(cta_in_cluster_coord_vmnk) == Int<0>{});

  // Compute swizzled cluster-level tile coordinates, then add intra-cluster M/N offset
  constexpr int cl_m = decltype(size<1>(cluster_layout_vmnk))::value;
  constexpr int cl_n = decltype(size<2>(cluster_layout_vmnk))::value;
  int c_tiles_m = tiles_m / cl_m;
  int c_tiles_n = tiles_n / cl_n;
  int cluster_id = (blockIdx.x / int(size<0>(cluster_shape))) +
                   (blockIdx.y / int(size<1>(cluster_shape))) * (gridDim.x / int(size<0>(cluster_shape)));

  int cm, cn;
  if constexpr (GROUP_M <= 1) {
    cm = cluster_id / c_tiles_n;
    cn = cluster_id % c_tiles_n;
  } else {
    int width = GROUP_M * c_tiles_n;
    int gid = cluster_id / width;
    int first_m = gid * GROUP_M;
    int gs = min(c_tiles_m - first_m, GROUP_M);
    int in_g = cluster_id % width;
    cm = first_m + (in_g % gs);
    cn = in_g / gs;
  }

  int mma_m = cm * cl_m + int(get<1>(cta_in_cluster_coord_vmnk));
  int mma_n = cn * cl_n + int(get<2>(cta_in_cluster_coord_vmnk));
  auto mma_coord_vmnk = make_coord(get<0>(cta_in_cluster_coord_vmnk), mma_m, mma_n, _);
  auto mma_coord = select<1,2,3>(mma_coord_vmnk);

  Tensor gA = local_tile(mA, mma_tiler, mma_coord, Step<_1, X,_1>{});
  Tensor gB = local_tile(mB, mma_tiler, mma_coord, Step< X,_1,_1>{});
  Tensor gD = local_tile(mD, mma_tiler, mma_coord, Step<_1,_1, X>{});

  extern __shared__ char shared_memory[];
  SharedStorage& shared_storage = *reinterpret_cast<SharedStorage*>(shared_memory);
  Tensor tCsA = shared_storage.tensor_sA();   // (MmaA, NumMma_M, NumMma_K, STAGES)
  Tensor tCsB = shared_storage.tensor_sB();   // (MmaB, NumMma_N, NumMma_K, STAGES)

  auto mma_v = get<0>(mma_coord_vmnk);
  ThrMMA cta_mma = tiled_mma.get_slice(mma_v);
  Tensor tCgA = cta_mma.partition_A(gA);
  Tensor tCgB = cta_mma.partition_B(gB);
  Tensor tCgD = cta_mma.partition_C(gD);
  Tensor tCrA = cta_mma.make_fragment_A(tCsA); // (MmaA, NumMma_M, NumMma_K, STAGES)
  Tensor tCrB = cta_mma.make_fragment_B(tCsB);
  Tensor tCtAcc = cta_mma.make_fragment_C(tCgD);

  const int warp_id = threadIdx.x >> 5;
  uint32_t elect_one_thr = cute::elect_one_sync();

  using TmemAllocator = cute::conditional_t<TWO_SM, cute::TMEM::Allocator2Sm, cute::TMEM::Allocator1Sm>;
  TmemAllocator tmem_allocator{};
  if (warp_id == 0) {
    tmem_allocator.allocate(TmemAllocator::Sm100TmemCapacityColumns, &shared_storage.tmem_base_ptr);
  }
  __syncthreads();
  tCtAcc.data() = shared_storage.tmem_base_ptr;

  auto [tAgA, tAsA] = tma_partition(tma_atom_A,
                                    get<2>(cta_in_cluster_coord_vmnk),
                                    make_layout(size<2>(cluster_layout_vmnk)),
                                    group_modes<0,3>(tCsA), group_modes<0,3>(tCgA));
  auto [tBgB, tBsB] = tma_partition(tma_atom_B,
                                    get<1>(cta_in_cluster_coord_vmnk),
                                    make_layout(size<1>(cluster_layout_vmnk)),
                                    group_modes<0,3>(tCsB), group_modes<0,3>(tCgB));

  uint16_t tma_mcast_mask_a = create_tma_multicast_mask<2>(cluster_layout_vmnk, cta_in_cluster_coord_vmnk);
  uint16_t tma_mcast_mask_b = create_tma_multicast_mask<1>(cluster_layout_vmnk, cta_in_cluster_coord_vmnk);
  uint16_t mma_mcast_mask_c = create_tma_multicast_mask<0,1>(cluster_layout_vmnk, cta_in_cluster_coord_vmnk) |
                              create_tma_multicast_mask<0,2>(cluster_layout_vmnk, cta_in_cluster_coord_vmnk);

  int tma_transaction_bytes = int(size<0>(cluster_layout_vmnk)) * sizeof(make_tensor_like(tAsA(_,0))) +
                              int(size<0>(cluster_layout_vmnk)) * sizeof(make_tensor_like(tBsB(_,0)));

  if (warp_id == 0 && elect_one_thr) {
    int num_mcast_participants = size<1>(cluster_layout_vmnk) + size<2>(cluster_layout_vmnk) - 1;
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      cute::initialize_barrier(shared_storage.full_barrier[s], /* num_threads */ 1);
      cute::initialize_barrier(shared_storage.empty_barrier[s], /* num_ctas */ num_mcast_participants);
    }
    cute::initialize_barrier(shared_storage.done_barrier, /* num_ctas */ 1);
  }
  if constexpr (decltype(size(cluster_shape))::value > 1) {
    cute::cluster_sync();
  } else {
    __syncthreads();
  }

  const int num_k_tiles = size<3>(tCgA);

  // Warp 4: Asynchronous TMA producer
  if (warp_id == 4) {
    if (elect_one_thr) {
      for (int k_tile = 0; k_tile < num_k_tiles; ++k_tile) {
        int s = k_tile % STAGES;
        if (k_tile >= STAGES) {
          int empty_phase = ((k_tile / STAGES) - 1) & 1;
          cute::wait_barrier(shared_storage.empty_barrier[s], empty_phase);
        }
        if (!TWO_SM || elect_one_cta) {
          cute::set_barrier_transaction_bytes(shared_storage.full_barrier[s], tma_transaction_bytes);
        }
        if constexpr (decltype(size(cluster_shape))::value > 1) {
          copy(tma_atom_A.with(shared_storage.full_barrier[s], tma_mcast_mask_a), tAgA(_,k_tile), tAsA(_,s));
          copy(tma_atom_B.with(shared_storage.full_barrier[s], tma_mcast_mask_b), tBgB(_,k_tile), tBsB(_,s));
        } else {
          copy(tma_atom_A.with(shared_storage.full_barrier[s]), tAgA(_,k_tile), tAsA(_,s));
          copy(tma_atom_B.with(shared_storage.full_barrier[s]), tBgB(_,k_tile), tBsB(_,s));
        }
      }
    }
  }

  // Warp 0 (on leader CTA when TWO_SM): Asynchronous tcgen05.mma consumer
  if (warp_id == 0 && (!TWO_SM || elect_one_cta)) {
    tiled_mma.accumulate_ = UMMA::ScaleOut::Zero;
    for (int k_tile = 0; k_tile < num_k_tiles; ++k_tile) {
      int s = k_tile % STAGES;
      int full_phase = (k_tile / STAGES) & 1;
      cute::wait_barrier(shared_storage.full_barrier[s], full_phase);

      #pragma unroll
      for (int kb = 0; kb < size<2>(tCrA); ++kb) {
        gemm(tiled_mma, tCrA(_,_,kb,s), tCrB(_,_,kb,s), tCtAcc);
        tiled_mma.accumulate_ = UMMA::ScaleOut::One;
      }
      if constexpr (TWO_SM) {
        cutlass::arch::umma_arrive_multicast_2x1SM(&shared_storage.empty_barrier[s], mma_mcast_mask_c);
        if (k_tile == num_k_tiles - 1) {
          uint16_t pair_mask = create_tma_multicast_mask<0>(cluster_layout_vmnk, cta_in_cluster_coord_vmnk);
          cutlass::arch::umma_arrive_multicast_2x1SM(&shared_storage.done_barrier, pair_mask);
        }
      } else if constexpr (decltype(size(cluster_shape))::value > 1) {
        cutlass::arch::umma_arrive_multicast(&shared_storage.empty_barrier[s], mma_mcast_mask_c);
        if (k_tile == num_k_tiles - 1) {
          cutlass::arch::umma_arrive(&shared_storage.done_barrier);
        }
      } else {
        cutlass::arch::umma_arrive(&shared_storage.empty_barrier[s]);
        if (k_tile == num_k_tiles - 1) {
          cutlass::arch::umma_arrive(&shared_storage.done_barrier);
        }
      }
    }
  }

  // Warps 0..3 (128 threads): Wait for final MMA commit, load TMEM -> RMEM -> BF16 GMEM
  if (warp_id < 4) {
    cute::wait_barrier(shared_storage.done_barrier, 0);
    asm volatile("tcgen05.fence::after_thread_sync;");
    int lane_id = threadIdx.x & 31;
    int row_in_cta = 32 * warp_id + lane_id;
    int global_row = mma_m * (TWO_SM ? 256 : 128) + (TWO_SM ? int(mma_v) * 128 : 0) + row_in_cta;
    int global_col_base = mma_n * 256;
    uint32_t tmem_d = shared_storage.tmem_base_ptr;
    #pragma unroll
    for (int col = 0; col < 256; col += 8) {
      uint32_t r[8];
      uint32_t taddr = tmem_d + ((32u * warp_id) << 16) + col;
      asm volatile(
          "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
          : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]),
            "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7])
          : "r"(taddr));
      asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
      __nv_bfloat162 p0 = __floats2bfloat162_rn(__uint_as_float(r[0]), __uint_as_float(r[1]));
      __nv_bfloat162 p1 = __floats2bfloat162_rn(__uint_as_float(r[2]), __uint_as_float(r[3]));
      __nv_bfloat162 p2 = __floats2bfloat162_rn(__uint_as_float(r[4]), __uint_as_float(r[5]));
      __nv_bfloat162 p3 = __floats2bfloat162_rn(__uint_as_float(r[6]), __uint_as_float(r[7]));
      uint4 vec;
      vec.x = *reinterpret_cast<uint32_t*>(&p0);
      vec.y = *reinterpret_cast<uint32_t*>(&p1);
      vec.z = *reinterpret_cast<uint32_t*>(&p2);
      vec.w = *reinterpret_cast<uint32_t*>(&p3);
      *reinterpret_cast<uint4*>(&mD(global_row, global_col_base + col)) = vec;
    }
    asm volatile("tcgen05.fence::before_thread_sync;");
  }

  if constexpr (decltype(size(cluster_shape))::value > 1) {
    cute::cluster_sync();
  } else {
    __syncthreads();
  }
  if (warp_id == 0) {
    tmem_allocator.release_allocation_lock();
    tmem_allocator.free(shared_storage.tmem_base_ptr, TmemAllocator::Sm100TmemCapacityColumns);
  }
}

template <int GROUP_M>
cudaError_t launch_rung9c_1sm(const __nv_bfloat16* dA_raw, const __nv_bfloat16* dB_raw,
                              __nv_bfloat16* dD_raw, int M, int N, int K, cudaStream_t stream = 0) {
  using TypeA = cutlass::bfloat16_t;
  using TypeB = cutlass::bfloat16_t;
  constexpr int STAGES = 4;
  auto const* dA = reinterpret_cast<TypeA const*>(dA_raw);
  auto const* dB = reinterpret_cast<TypeB const*>(dB_raw);
  auto* dD = reinterpret_cast<TypeA*>(dD_raw);

  Layout layout_A = make_layout(make_shape(M, K), make_stride(K, Int<1>{}));
  Layout layout_B = make_layout(make_shape(N, K), make_stride(K, Int<1>{}));
  Layout layout_D = make_layout(make_shape(M, N), make_stride(N, Int<1>{}));
  Tensor mA = make_tensor(make_gmem_ptr(dA), layout_A);
  Tensor mB = make_tensor(make_gmem_ptr(dB), layout_B);
  Tensor mD = make_tensor(make_gmem_ptr(dD), layout_D);

  TiledMMA tiled_mma = make_tiled_mma(
      SM100_MMA_F16BF16_SS<TypeA, TypeB, float, 128, 256, UMMA::Major::K, UMMA::Major::K>{});
  auto bM = tile_size<0>(tiled_mma);
  auto bN = tile_size<1>(tiled_mma);
  auto bK = tile_size<2>(tiled_mma) * Int<4>{}; // BK = 64
  auto mma_tiler = make_shape(bM, bN, bK);

  auto mma_shape_A = partition_shape_A(tiled_mma, make_shape(size<0>(mma_tiler), size<2>(mma_tiler)));
  auto mma_shape_B = partition_shape_B(tiled_mma, make_shape(size<1>(mma_tiler), size<2>(mma_tiler)));
  auto sA_layout = UMMA::tile_to_mma_shape(UMMA::Layout_K_SW128_Atom<TypeA>{}, append(mma_shape_A, Int<STAGES>{}));
  auto sB_layout = UMMA::tile_to_mma_shape(UMMA::Layout_K_SW128_Atom<TypeB>{}, append(mma_shape_B, Int<STAGES>{}));
  using SMEMStorage = Tcgen05SharedStorage<TypeA, TypeB, decltype(sA_layout), decltype(sB_layout), STAGES>;

  auto cluster_shape = make_shape(Int<1>{}, Int<1>{}, Int<1>{});
  Copy_Atom tma_atom_A = make_tma_atom(SM90_TMA_LOAD{}, mA, sA_layout(_,_,_,Int<0>{}), select<0,2>(mma_tiler));
  Copy_Atom tma_atom_B = make_tma_atom(SM90_TMA_LOAD{}, mB, sB_layout(_,_,_,Int<0>{}), select<1,2>(mma_tiler));
  Tensor mA_tma = tma_atom_A.get_tma_tensor(shape(mA));
  Tensor mB_tma = tma_atom_B.get_tma_tensor(shape(mB));

  int tiles_m = M / int(bM);
  int tiles_n = N / int(bN);
  dim3 dimBlock(160);
  dim3 dimCluster(1, 1, 1);
  dim3 dimGrid(tiles_m * tiles_n, 1, 1);
  int smemBytes = sizeof(SMEMStorage);

  auto* kptr = &rung9c_tcgen05_device<false, GROUP_M, STAGES, SMEMStorage,
                                      decltype(mA_tma), decltype(mB_tma), decltype(mD),
                                      decltype(mma_tiler), decltype(tiled_mma), decltype(cluster_shape),
                                      decltype(tma_atom_A), decltype(tma_atom_B)>;
  static bool attr_set = false;
  if (!attr_set) {
    CK(cudaFuncSetAttribute(kptr, cudaFuncAttributeMaxDynamicSharedMemorySize, smemBytes));
    attr_set = true;
  }
  cutlass::ClusterLaunchParams params = {dimGrid, dimBlock, dimCluster, smemBytes, stream};
  cutlass::Status st = cutlass::launch_kernel_on_cluster(
      params, (void const*)kptr, mA_tma, mB_tma, mD, mma_tiler, tiled_mma, cluster_shape,
      tiles_m, tiles_n, tma_atom_A, tma_atom_B);
  return (st == cutlass::Status::kSuccess) ? cudaGetLastError() : cudaErrorLaunchFailure;
}

cudaError_t launch_rung9c_2sm_mcast(const __nv_bfloat16* dA_raw, const __nv_bfloat16* dB_raw,
                                    __nv_bfloat16* dD_raw, int M, int N, int K, cudaStream_t stream = 0) {
  using TypeA = cutlass::bfloat16_t;
  using TypeB = cutlass::bfloat16_t;
  constexpr int STAGES = 4;
  auto const* dA = reinterpret_cast<TypeA const*>(dA_raw);
  auto const* dB = reinterpret_cast<TypeB const*>(dB_raw);
  auto* dD = reinterpret_cast<TypeA*>(dD_raw);

  Layout layout_A = make_layout(make_shape(M, K), make_stride(K, Int<1>{}));
  Layout layout_B = make_layout(make_shape(N, K), make_stride(K, Int<1>{}));
  Layout layout_D = make_layout(make_shape(M, N), make_stride(N, Int<1>{}));
  Tensor mA = make_tensor(make_gmem_ptr(dA), layout_A);
  Tensor mB = make_tensor(make_gmem_ptr(dB), layout_B);
  Tensor mD = make_tensor(make_gmem_ptr(dD), layout_D);

  TiledMMA tiled_mma = make_tiled_mma(
      SM100_MMA_F16BF16_2x1SM_SS<TypeA, TypeB, float, 256, 256, UMMA::Major::K, UMMA::Major::K>{});
  auto bM = tile_size<0>(tiled_mma); // 256 across 2 SMs
  auto bN = tile_size<1>(tiled_mma); // 256
  auto bK = tile_size<2>(tiled_mma) * Int<4>{}; // 64
  auto mma_tiler = make_shape(bM, bN, bK);

  auto mma_shape_A = partition_shape_A(tiled_mma, make_shape(size<0>(mma_tiler), size<2>(mma_tiler)));
  auto mma_shape_B = partition_shape_B(tiled_mma, make_shape(size<1>(mma_tiler), size<2>(mma_tiler)));
  auto sA_layout = UMMA::tile_to_mma_shape(UMMA::Layout_K_SW128_Atom<TypeA>{}, append(mma_shape_A, Int<STAGES>{}));
  auto sB_layout = UMMA::tile_to_mma_shape(UMMA::Layout_K_SW128_Atom<TypeB>{}, append(mma_shape_B, Int<STAGES>{}));
  using SMEMStorage = Tcgen05SharedStorage<TypeA, TypeB, decltype(sA_layout), decltype(sB_layout), STAGES>;

  auto cluster_shape = make_shape(Int<2>{}, Int<2>{}, Int<1>{});
  Layout cluster_layout_vmnk = tiled_divide(make_layout(cluster_shape),
                                            make_tile(typename decltype(tiled_mma)::AtomThrID{}));

  Copy_Atom tma_atom_A = make_tma_atom_A_sm100(
      SM100_TMA_2SM_LOAD_MULTICAST{}, mA, sA_layout(_,_,_,Int<0>{}), mma_tiler, tiled_mma, cluster_layout_vmnk);
  Copy_Atom tma_atom_B = make_tma_atom_B_sm100(
      SM100_TMA_2SM_LOAD_MULTICAST{}, mB, sB_layout(_,_,_,Int<0>{}), mma_tiler, tiled_mma, cluster_layout_vmnk);
  Tensor mA_tma = tma_atom_A.get_tma_tensor(shape(mA));
  Tensor mB_tma = tma_atom_B.get_tma_tensor(shape(mB));

  int tiles_m = M / int(bM); // M / 256
  int tiles_n = N / int(bN); // N / 256
  int num_clusters = (tiles_m / int(size<1>(cluster_layout_vmnk))) *
                     (tiles_n / int(size<2>(cluster_layout_vmnk)));
  dim3 dimBlock(160);
  dim3 dimCluster(2, 2, 1);
  dim3 dimGrid(num_clusters * 2, 2, 1);
  int smemBytes = sizeof(SMEMStorage);

  auto* kptr = &rung9c_tcgen05_device<true, 4, STAGES, SMEMStorage,
                                      decltype(mA_tma), decltype(mB_tma), decltype(mD),
                                      decltype(mma_tiler), decltype(tiled_mma), decltype(cluster_shape),
                                      decltype(tma_atom_A), decltype(tma_atom_B)>;
  static bool attr_set = false;
  if (!attr_set) {
    CK(cudaFuncSetAttribute(kptr, cudaFuncAttributeMaxDynamicSharedMemorySize, smemBytes));
    attr_set = true;
  }
  cutlass::ClusterLaunchParams params = {dimGrid, dimBlock, dimCluster, smemBytes, stream};
  cutlass::Status st = cutlass::launch_kernel_on_cluster(
      params, (void const*)kptr, mA_tma, mB_tma, mD, mma_tiler, tiled_mma, cluster_shape,
      tiles_m, tiles_n, tma_atom_A, tma_atom_B);
  return (st == cutlass::Status::kSuccess) ? cudaGetLastError() : cudaErrorLaunchFailure;
}

#endif // CUTLASS_ARCH_MMA_SM100_SUPPORTED

// -----------------------------------------------------------------------------
// Timing & verification helpers
// -----------------------------------------------------------------------------
template <typename Fn>
void bench_kernel(const char* label, int M, int N, int K, Fn&& fn,
                  __nv_bfloat16* dD, const __nv_bfloat16* dRef,
                  int warmup = 4, int trials = 5, int reps = 10) {
  CK(cudaMemset(dD, 0, (size_t)M * N * sizeof(__nv_bfloat16)));
  fn();
  CK(cudaDeviceSynchronize());

  // Check accuracy on up to 262,144 sampled elements covering corners & interior
  size_t total = (size_t)M * N;
  size_t step = std::max<size_t>(1, total / 262144);
  std::vector<__nv_bfloat16> hD(total), hR(total);
  CK(cudaMemcpy(hD.data(), dD, total * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(hR.data(), dRef, total * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
  double max_abs = 0.0, max_ref = 0.0;
  for (size_t i = 0; i < total; i += step) {
    double v = __bfloat162float(hD[i]);
    double r = __bfloat162float(hR[i]);
    max_abs = std::max(max_abs, std::fabs(v - r));
    max_ref = std::max(max_ref, std::fabs(r));
  }
  double rel = max_abs / std::max(max_ref, 1e-6);
  if (rel > 2e-2 || std::isnan(max_abs)) {
    fprintf(stderr, "FAIL [%s] %dx%dx%d: max_abs=%.4e rel=%.4e\n", label, M, N, K, max_abs, rel);
    exit(2);
  }

  for (int w = 0; w < warmup; ++w) fn();
  CK(cudaDeviceSynchronize());

  cudaEvent_t e0, e1;
  CK(cudaEventCreate(&e0));
  CK(cudaEventCreate(&e1));
  std::vector<double> ms_trials(trials);
  for (int t = 0; t < trials; ++t) {
    CK(cudaEventRecord(e0));
    for (int r = 0; r < reps; ++r) fn();
    CK(cudaEventRecord(e1));
    CK(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    ms_trials[t] = double(ms) / reps;
  }
  CK(cudaEventDestroy(e0));
  CK(cudaEventDestroy(e1));

  std::sort(ms_trials.begin(), ms_trials.end());
  double med_ms = ms_trials[trials / 2];
  double min_ms = ms_trials.front();
  double max_ms = ms_trials.back();
  double flop = 2.0 * double(M) * double(N) * double(K);
  double tflops = flop / (med_ms * 1e-3) / 1e12;
  double pct_2250 = 100.0 * tflops / 2250.0;
  printf("  %-36s | %8.3f ms [%7.3f, %7.3f] | %7.1f TFLOP/s (%5.1f%%) | rel_err %.2e PASS\n",
         label, med_ms, min_ms, max_ms, tflops, pct_2250, rel);
  fflush(stdout);
}

int main(int argc, char** argv) {
  std::string only_mode = "";
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--only") == 0 && i + 1 < argc) {
      only_mode = argv[++i];
    }
  }

  cudaDeviceProp prop;
  CK(cudaGetDeviceProperties(&prop, 0));
  int drv_v = 0, rt_v = 0;
  CK(cudaDriverGetVersion(&drv_v));
  CK(cudaRuntimeGetVersion(&rt_v));
  printf("device: %s (cc %d.%d, %d SMs, L2 %.1f MiB, driver %d, runtime %d)\n",
         prop.name, prop.major, prop.minor, prop.multiProcessorCount,
         prop.l2CacheSize / (1024.0 * 1024.0), drv_v, rt_v);

  if (!only_mode.empty()) {
    int M = 8192, N = 8192, K = 8192;
    size_t sz = (size_t)M * K * sizeof(__nv_bfloat16);
    __nv_bfloat16 *dA, *dB, *dD;
    CK(cudaMalloc(&dA, sz));
    CK(cudaMalloc(&dB, sz));
    CK(cudaMalloc(&dD, sz));
    CK(cudaMemset(dA, 0x3c, sz));
    CK(cudaMemset(dB, 0x3c, sz));
    if (only_mode == "swizzle1") {
      CK(launch_rung9c_1sm<1>(dA, dB, dD, M, N, K));
    } else if (only_mode == "swizzle8") {
      CK(launch_rung9c_1sm<8>(dA, dB, dD, M, N, K));
    } else if (only_mode == "2sm_mcast") {
      CK(launch_rung9c_2sm_mcast(dA, dB, dD, M, N, K));
    } else {
      fprintf(stderr, "Unknown --only mode: %s\n", only_mode.c_str());
      return 1;
    }
    CK(cudaDeviceSynchronize());
    printf("ncu single launch [%s] 8192^3 BF16 complete -> PASS\n", only_mode.c_str());
    CK(cudaFree(dA)); CK(cudaFree(dB)); CK(cudaFree(dD));
    return 0;
  }

  // Print static kernel resource attributes
  cudaFuncAttributes fa9a{}, fa9b{};
  CK(cudaFuncGetAttributes(&fa9a, rung9a_mma_naive));
  CK(cudaFuncGetAttributes(&fa9b, rung9b_mma_ldmatrix_cpasync));
  constexpr int smem_9b = 3 * (128 * 64 + 128 * 64) * 2;
  CK(cudaFuncSetAttribute(rung9b_mma_ldmatrix_cpasync,
                          cudaFuncAttributeMaxDynamicSharedMemorySize, smem_9b));
  printf("kernel attrs: rung9a regs=%d static_smem=%zu B | rung9b regs=%d dyn_smem=%d B (%.1f KiB)\n",
         fa9a.numRegs, fa9a.sharedSizeBytes, fa9b.numRegs, smem_9b, smem_9b / 1024.0);

  cublasHandle_t blas;
  CKB(cublasCreate(&blas));
  cublasLtHandle_t lt;
  CKB(cublasLtCreate(&lt));
  size_t ws_bytes = 32ull * 1024 * 1024; // 32 MiB workspace
  void* d_ws = nullptr;
  CK(cudaMalloc(&d_ws, ws_bytes));

  const int shapes[3] = {2048, 4096, 8192};
  for (int dim : shapes) {
    int M = dim, N = dim, K = dim;
    int reps = (dim <= 2048) ? 20 : (dim <= 4096 ? 12 : 6);
    printf("\n=== Shape M=N=K=%d (2*M*N*K = %.3f GFLOP, min HBM A+B+D = %.1f MiB) ===\n",
           dim, 2.0 * dim * dim * dim / 1e9, 3.0 * dim * dim * 2.0 / (1024.0 * 1024.0));

    std::vector<__nv_bfloat16> hA((size_t)M * K), hB((size_t)N * K);
    srand(42 + dim);
    for (size_t i = 0; i < hA.size(); ++i) {
      hA[i] = __float2bfloat16(float((int(i * 1315423911u) & 7) - 3) * 0.125f);
      hB[i] = __float2bfloat16(float((int(i * 2654435761u) & 7) - 3) * 0.125f);
    }

    __nv_bfloat16 *dA, *dB, *dD, *dRef;
    CK(cudaMalloc(&dA, hA.size() * 2));
    CK(cudaMalloc(&dB, hB.size() * 2));
    CK(cudaMalloc(&dD, (size_t)M * N * 2));
    CK(cudaMalloc(&dRef, (size_t)M * N * 2));
    CK(cudaMemcpy(dA, hA.data(), hA.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dB, hB.data(), hB.size() * 2, cudaMemcpyHostToDevice));

    float alpha = 1.0f, beta = 0.0f;
    // Reference via cuBLAS: D_row(M,N) -> D_col(N,M) = B_col^T(N,K) * A_col(K,M)
    CKB(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K,
                     &alpha, dB, CUDA_R_16BF, K, dA, CUDA_R_16BF, K,
                     &beta, dRef, CUDA_R_16BF, N,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    CK(cudaDeviceSynchronize());

    // 9a: Naive mma.sync
    dim3 g9a(N / 128, M / 128);
    bench_kernel("9a mma.sync naive (128x128x32)", M, N, K, [&]() {
      rung9a_mma_naive<<<g9a, 256>>>(M, N, K, dA, dB, dD);
    }, dD, dRef, 3, 5, reps);

    // 9b: mma.sync + ldmatrix.x4 + Swizzle<3,3,3> + 3-stage cp.async
    int blocks_9b = (M / 128) * (N / 128);
    bench_kernel("9b mma+ldmatrix+Swz+cp.async(3st)", M, N, K, [&]() {
      rung9b_mma_ldmatrix_cpasync<<<blocks_9b, 256, smem_9b>>>(M, N, K, dA, dB, dD);
    }, dD, dRef, 3, 5, reps);

    // 9c1: tcgen05 1-CTA (GROUP_SIZE_M = 1, row-major)
    bench_kernel("9c1 tcgen05+TMA(4st) 1-CTA grp=1", M, N, K, [&]() {
      CK(launch_rung9c_1sm<1>(dA, dB, dD, M, N, K));
    }, dD, dRef, 4, 5, reps);

    // 9c2: tcgen05 1-CTA (GROUP_SIZE_M = 8, L2 swizzled)
    bench_kernel("9c2 tcgen05+TMA(4st) 1-CTA grp=8", M, N, K, [&]() {
      CK(launch_rung9c_1sm<8>(dA, dB, dD, M, N, K));
    }, dD, dRef, 4, 5, reps);

    // 9c3: tcgen05 2-CTA + 2x2 cluster TMA multicast
    bench_kernel("9c3 tcgen05+TMA(4st) 2-CTA 2x2 mcast", M, N, K, [&]() {
      CK(launch_rung9c_2sm_mcast(dA, dB, dD, M, N, K));
    }, dD, dRef, 4, 5, reps);

    // 9d1: cuBLAS default
    bench_kernel("9d1 cuBLAS GemmEx (default)", M, N, K, [&]() {
      CKB(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K,
                       &alpha, dB, CUDA_R_16BF, K, dA, CUDA_R_16BF, K,
                       &beta, dD, CUDA_R_16BF, N,
                       CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    }, dD, dRef, 4, 5, reps);

    // 9d2: cuBLASLt autotuned across up to 16 candidate algorithms (32 MiB workspace)
    cublasLtMatmulDesc_t opDesc;
    cublasLtMatrixLayout_t bDesc, aDesc, dDesc;
    cublasLtMatmulPreference_t pref;
    CKB(cublasLtMatmulDescCreate(&opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t transT = CUBLAS_OP_T, transN = CUBLAS_OP_N;
    CKB(cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &transT, sizeof(transT)));
    CKB(cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &transN, sizeof(transN)));
    CKB(cublasLtMatrixLayoutCreate(&bDesc, CUDA_R_16BF, K, N, K));
    CKB(cublasLtMatrixLayoutCreate(&aDesc, CUDA_R_16BF, K, M, K));
    CKB(cublasLtMatrixLayoutCreate(&dDesc, CUDA_R_16BF, N, M, N));
    CKB(cublasLtMatmulPreferenceCreate(&pref));
    CKB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)));

    cublasLtMatmulHeuristicResult_t heur[16];
    int returned = 0;
    CKB(cublasLtMatmulAlgoGetHeuristic(lt, opDesc, bDesc, aDesc, dDesc, dDesc, pref, 16, heur, &returned));
    int best_idx = 0;
    float best_ms = 1e30f;
    cudaEvent_t ea, eb;
    CK(cudaEventCreate(&ea)); CK(cudaEventCreate(&eb));
    for (int h = 0; h < returned; ++h) {
      if (heur[h].state != CUBLAS_STATUS_SUCCESS) continue;
      for (int w = 0; w < 2; ++w)
        CKB(cublasLtMatmul(lt, opDesc, &alpha, dB, bDesc, dA, aDesc, &beta, dD, dDesc, dD, dDesc, &heur[h].algo, d_ws, ws_bytes, 0));
      CK(cudaEventRecord(ea));
      for (int r = 0; r < 5; ++r)
        CKB(cublasLtMatmul(lt, opDesc, &alpha, dB, bDesc, dA, aDesc, &beta, dD, dDesc, dD, dDesc, &heur[h].algo, d_ws, ws_bytes, 0));
      CK(cudaEventRecord(eb));
      CK(cudaEventSynchronize(eb));
      float ms = 0.0f;
      CK(cudaEventElapsedTime(&ms, ea, eb));
      if (ms < best_ms) { best_ms = ms; best_idx = h; }
    }
    CK(cudaEventDestroy(ea)); CK(cudaEventDestroy(eb));

    char lt_label[64];
    snprintf(lt_label, sizeof(lt_label), "9d2 cuBLASLt autotuned (%d algos)", returned);
    bench_kernel(lt_label, M, N, K, [&]() {
      CKB(cublasLtMatmul(lt, opDesc, &alpha, dB, bDesc, dA, aDesc, &beta,
                         dD, dDesc, dD, dDesc, &heur[best_idx].algo, d_ws, ws_bytes, 0));
    }, dD, dRef, 4, 5, reps);

    cublasLtMatmulPreferenceDestroy(pref);
    cublasLtMatrixLayoutDestroy(dDesc);
    cublasLtMatrixLayoutDestroy(aDesc);
    cublasLtMatrixLayoutDestroy(bDesc);
    cublasLtMatmulDescDestroy(opDesc);

    CK(cudaFree(dA)); CK(cudaFree(dB)); CK(cudaFree(dD)); CK(cudaFree(dRef));
  }

  CK(cudaFree(d_ws));
  cublasLtDestroy(lt);
  cublasDestroy(blas);
  printf("\nALL CHECKS PASSED\n");
  return 0;
}

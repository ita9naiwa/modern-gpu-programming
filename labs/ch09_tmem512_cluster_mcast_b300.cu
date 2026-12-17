// =============================================================================
// ch09_tmem512_cluster_mcast_b300.cu : 512-Column TMEM, Cluster Occupancy,
//   DSMEM Latency/Bandwidth, and 1x1..4x4 TMA Multicast GEMM on B300 (sm_103a)
//
// [Goal] Empirical B300 verification for Chapter 8 (cluster barriers) and Chapter 9
//   (sections 3, 5, 8):
//   [Part 1] Allocate nCols in {32, 64, 128, 256, 512} via tcgen05.alloc on
//            sm_103a, write & read-verify unique bit patterns across all
//            128 lanes x nCols (up to 262,144 B = 256.0 KiB per SM), and measure
//            hardware co-resident CTAs/SM for 128-thread vs 512-thread CTAs.
//   [Part 2] Query cudaOccupancyMaxActiveClusters for cluster sizes 1, 2, 4, 8, 16
//            (portable vs cudaFuncAttributeNonPortableClusterSizeAllowed), and
//            measure DSMEM (mapa.shared::cluster) dependent load latency (cycles/ns)
//            and aggregate peer-SMEM read bandwidth (TB/s) across 148 SMs.
//   [Part 3] Benchmark 8192^3 BF16 tcgen05 + 4-stage TMA GEMM across cluster shapes
//            1x1 (1-CTA), 2x1 (2-CTA UMMA), 2x2 (1-CTA mcast), 2x2 (2-CTA mcast),
//            4x2 (2-CTA mcast, cluster=8), and 4x4 (2-CTA mcast, non-portable
//            cluster=16), printing hardware multicast masks and supporting
//            --only <mode> for Nsight Compute L2->SMEM traffic verification.
//
// [Provenance] Part 3 adapts CuTe SM100 tutorial patterns from NVIDIA CUTLASS
//   (BSD-3-Clause, examples/cute/tutorial/blackwell/03..04_mma_tma_*_sm100.cu).
//
// [Build]
//   nvcc -O3 -std=c++17 --expt-relaxed-constexpr -DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK \
//        -gencode arch=compute_103a,code=sm_103a -Xptxas -v \
//        -I$CUTLASS_INC labs/ch09_tmem512_cluster_mcast_b300.cu \
//        -o build/ch09_tmem512_cluster_mcast -l:libcublas.so.13 -lcuda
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

#define CK(...) do { cudaError_t e__ = (__VA_ARGS__); if (e__ != cudaSuccess) { \
  fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e__), __FILE__, __LINE__); exit(1); } } while (0)

#define CKB(x) do { cublasStatus_t s__ = (x); if (s__ != CUBLAS_STATUS_SUCCESS) { \
  fprintf(stderr, "cuBLAS error %d at %s:%d\n", int(s__), __FILE__, __LINE__); exit(1); } } while (0)

// =============================================================================
// Part 1: Full 512-Column (256.0 KiB) TMEM Bit-Pattern & Co-Residency Probe
// =============================================================================
template <int BLOCK_THREADS, int NCOLS>
__global__ __launch_bounds__(BLOCK_THREADS)
void tmem_verify_and_occupancy_kernel(int* __restrict__ active_on_sm,
                                      int* __restrict__ peak_on_sm,
                                      unsigned long long* __restrict__ bad_count,
                                      uint64_t hold_cycles) {
  __shared__ uint32_t smem_tmem_addr;
  const int warp_id = threadIdx.x >> 5;
  const int lane_id = threadIdx.x & 31;

  if (warp_id == 0) {
    uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(&smem_tmem_addr));
    asm volatile(
        "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n"
        :: "r"(smem_ptr), "r"(uint32_t(NCOLS)));
    // Release the SM allocation permit immediately so co-resident CTAs on the
    // same SM can allocate remaining TMEM columns concurrently.
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;\n");
  }
  __syncthreads();
  uint32_t tbase = smem_tmem_addr;

  // Record co-resident TMEM-holding CTAs on this SM while holding TMEM for hold_cycles
  uint32_t smid = 0;
  if (threadIdx.x == 0) {
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    int cur = atomicAdd(&active_on_sm[smid], 1) + 1;
    atomicMax(&peak_on_sm[smid], cur);
  }

  // Warps 0..3 write unique 32-bit patterns across all 128 lanes x NCOLS columns
  if (warp_id < 4) {
    asm volatile("tcgen05.fence::after_thread_sync;");
    uint32_t row = uint32_t(32 * warp_id + lane_id);
    for (int col = 0; col < NCOLS; col += 8) {
      uint32_t v[8];
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        v[i] = 0xA5000000u ^ (uint32_t(blockIdx.x & 0xFF) << 16) ^ (row << 9) ^ uint32_t(col + i);
      }
      uint32_t taddr = tbase + ((32u * warp_id) << 16) + uint32_t(col);
      asm volatile(
          "tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};\n"
          :: "r"(taddr),
             "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]),
             "r"(v[4]), "r"(v[5]), "r"(v[6]), "r"(v[7]));
      asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
    }
  }

  // Hold TMEM window so all simultaneously fitting CTAs overlap on the SM
  uint64_t t0 = clock64();
  while (clock64() - t0 < hold_cycles) {
    asm volatile("" ::: "memory");
  }
  __syncthreads();

  // Read back and verify every single 32-bit word across 128 lanes x NCOLS
  unsigned int local_bad = 0;
  if (warp_id < 4) {
    asm volatile("tcgen05.fence::after_thread_sync;");
    uint32_t row = uint32_t(32 * warp_id + lane_id);
    for (int col = 0; col < NCOLS; col += 8) {
      uint32_t r[8];
      uint32_t taddr = tbase + ((32u * warp_id) << 16) + uint32_t(col);
      asm volatile(
          "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
          : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]),
            "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7])
          : "r"(taddr));
      asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        uint32_t exp_v = 0xA5000000u ^ (uint32_t(blockIdx.x & 0xFF) << 16) ^ (row << 9) ^ uint32_t(col + i);
        if (r[i] != exp_v) ++local_bad;
      }
    }
    asm volatile("tcgen05.fence::before_thread_sync;");
  }
  if (local_bad > 0) {
    atomicAdd(bad_count, (unsigned long long)local_bad);
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    atomicSub(&active_on_sm[smid], 1);
  }
  __syncthreads();
  if (warp_id == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\n"
                 :: "r"(tbase), "r"(uint32_t(NCOLS)));
  }
}

template <int BLOCK_THREADS, int NCOLS>
void run_tmem_case(int num_sms, int* d_active, int* d_peak, unsigned long long* d_bad) {
  int api_blocks_per_sm = 0;
  auto* kptr = &tmem_verify_and_occupancy_kernel<BLOCK_THREADS, NCOLS>;
  CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&api_blocks_per_sm, kptr, BLOCK_THREADS, 0));
  int max_thread_ctas = 2048 / BLOCK_THREADS;
  int grid = num_sms * std::max(api_blocks_per_sm, max_thread_ctas);
  CK(cudaMemset(d_active, 0, num_sms * sizeof(int)));
  CK(cudaMemset(d_peak, 0, num_sms * sizeof(int)));
  CK(cudaMemset(d_bad, 0, sizeof(unsigned long long)));

  // 400,000 cycles (~200 us) ensures every co-resident CTA enters TMEM simultaneously
  kptr<<<grid, BLOCK_THREADS>>>(d_active, d_peak, d_bad, 400000ull);
  CK(cudaDeviceSynchronize());

  std::vector<int> h_peak(num_sms);
  unsigned long long h_bad = 0;
  CK(cudaMemcpy(h_peak.data(), d_peak, num_sms * sizeof(int), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(&h_bad, d_bad, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
  int max_co = *std::max_element(h_peak.begin(), h_peak.end());
  int min_co = *std::min_element(h_peak.begin(), h_peak.end());
  double kib = (128.0 * NCOLS * 4.0) / 1024.0;
  int warps_active = max_co * (BLOCK_THREADS / 32);
  double occ_pct = 100.0 * warps_active / 64.0;
  printf("  threads=%3d | nCols=%3d (%5.1f KiB/CTA) | API max_cta/SM=%2d | HW TMEM co-resident CTA/SM=%2d (min %2d) | active warps/SM=%2d (%5.1f%%) | bad=%llu %s\n",
         BLOCK_THREADS, NCOLS, kib, api_blocks_per_sm, max_co, min_co, warps_active, occ_pct,
         h_bad, (h_bad == 0) ? "PASS" : "FAIL");
  if (h_bad != 0) exit(2);
}

// =============================================================================
// Part 2: Cluster Occupancy & DSMEM (mapa.shared::cluster) Latency + Bandwidth
// =============================================================================
__global__ __launch_bounds__(256)
void dummy_cluster_probe_kernel(uint32_t* out) {
  __shared__ uint32_t s[1024]; // 4 KiB static SMEM
  s[threadIdx.x] = cute::block_rank_in_cluster();
  cute::cluster_sync();
  if (threadIdx.x == 0 && blockIdx.x == 0) *out = s[0];
}

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(128)
void dsmem_latency_kernel(uint64_t* out_cycles, uint32_t* out_sink, int iters) {
  __shared__ uint32_t ring[1024];
  uint32_t rank = cute::block_rank_in_cluster();
  uint32_t peer = rank ^ 1u;
  for (int i = threadIdx.x; i < 1024; i += blockDim.x) {
    ring[i] = uint32_t((i * 17 + 1) & 1023);
  }
  cute::cluster_sync();

  if (rank == 0 && threadIdx.x == 0) {
    uint32_t local_base = static_cast<uint32_t>(__cvta_generic_to_shared(&ring[0]));
    uint32_t peer_base = 0;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n"
                 : "=r"(peer_base) : "r"(local_base), "r"(peer));
    uint32_t idx = 0;
    // Warmup
    for (int i = 0; i < 256; ++i) {
      uint32_t addr = peer_base + idx * 4u;
      asm volatile("ld.shared::cluster.u32 %0, [%1];\n" : "=r"(idx) : "r"(addr));
    }
    uint64_t c0 = clock64();
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
      uint32_t addr = peer_base + idx * 4u;
      asm volatile("ld.shared::cluster.u32 %0, [%1];\n" : "=r"(idx) : "r"(addr));
    }
    uint64_t c1 = clock64();
    *out_cycles = c1 - c0;
    *out_sink = idx;
  }
  cute::cluster_sync();
}

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(512)
void dsmem_bandwidth_kernel(uint64_t* out_cycles, uint32_t* out_sink, int loops) {
  extern __shared__ __align__(128) uint4 dsmem_buf[]; // 2048 uint4 = 32 KiB/CTA
  uint32_t rank = cute::block_rank_in_cluster();
  uint32_t peer = rank ^ 1u;
  for (int i = threadIdx.x; i < 2048; i += blockDim.x) {
    dsmem_buf[i] = make_uint4(i, i + 1, i + 2, rank);
  }
  cute::cluster_sync();

  uint32_t local_base = static_cast<uint32_t>(__cvta_generic_to_shared(dsmem_buf));
  uint32_t peer_base = 0;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n"
               : "=r"(peer_base) : "r"(local_base), "r"(peer));

  uint32_t acc = 0;
  uint64_t c0 = clock64();
  for (int l = 0; l < loops; ++l) {
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
      uint32_t idx = (threadIdx.x + u * 64 + l * 32) & 2047u;
      uint32_t addr = peer_base + idx * 16u;
      uint32_t x, y, z, w;
      asm volatile("ld.shared::cluster.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                   : "=r"(x), "=r"(y), "=r"(z), "=r"(w) : "r"(addr));
      acc ^= (x + y + z + w);
    }
  }
  uint64_t c1 = clock64();
  if (acc == 0xdeadbeefu) *out_sink = acc;
  if (threadIdx.x == 0 && blockIdx.x == 0) *out_cycles = (c1 - c0);
  cute::cluster_sync();
}

// =============================================================================
// Part 3: Cluster TMA Multicast GEMM Sweep (1x1, 2x1, 2x2, 4x2, 4x4) on 8192^3
// =============================================================================
#if defined(CUTLASS_ARCH_MMA_SM100_SUPPORTED)

template <class TypeA, class TypeB, class ASmemLayout, class BSmemLayout, int STAGES>
struct McastSharedStorage {
  alignas(128) cute::ArrayEngine<TypeA, cute::cosize_v<ASmemLayout>> A;
  alignas(128) cute::ArrayEngine<TypeB, cute::cosize_v<BSmemLayout>> B;
  alignas(16) cute::uint64_t full_barrier[STAGES];
  alignas(16) cute::uint64_t empty_barrier[STAGES];
  alignas(16) cute::uint64_t done_barrier;
  alignas(16) cute::uint32_t tmem_base_ptr;

  CUTE_DEVICE constexpr auto tensor_sA() { return make_tensor(make_smem_ptr(A.begin()), ASmemLayout{}); }
  CUTE_DEVICE constexpr auto tensor_sB() { return make_tensor(make_smem_ptr(B.begin()), BSmemLayout{}); }
};

template <bool TWO_SM, int STAGES, class SharedStorage,
          class ATensor, class BTensor, class DTensor,
          class MmaTiler_MNK, class TiledMMA, class ClusterShape_MNK,
          class TmaAtomA, class TmaAtomB>
__global__ static __launch_bounds__(160, 1)
void cluster_mcast_gemm_device(ATensor mA, BTensor mB, DTensor mD,
                               MmaTiler_MNK mma_tiler, TiledMMA tiled_mma,
                               ClusterShape_MNK cluster_shape,
                               int tiles_m, int tiles_n,
                               uint32_t* mask_log, // [3]: mask_a, mask_b, mask_c for rank 0
                               CUTE_GRID_CONSTANT TmaAtomA const tma_atom_A,
                               CUTE_GRID_CONSTANT TmaAtomB const tma_atom_B) {
  Layout cluster_layout_vmnk = tiled_divide(make_layout(cluster_shape),
                                            make_tile(typename TiledMMA::AtomThrID{}));
  auto cta_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(int(cute::block_rank_in_cluster()));
  bool elect_one_cta = (get<0>(cta_in_cluster_coord_vmnk) == Int<0>{});

  constexpr int cl_m = decltype(size<1>(cluster_layout_vmnk))::value;
  constexpr int cl_n = decltype(size<2>(cluster_layout_vmnk))::value;
  int c_tiles_m = tiles_m / cl_m;
  int c_tiles_n = tiles_n / cl_n;
  int cluster_id = (blockIdx.x / int(size<0>(cluster_shape))) +
                   (blockIdx.y / int(size<1>(cluster_shape))) * (gridDim.x / int(size<0>(cluster_shape)));

  // Grouped cluster L2 swizzle (group = 4)
  constexpr int GRP = 4;
  int width = GRP * c_tiles_n;
  int gid = cluster_id / width;
  int first_m = gid * GRP;
  int gs = min(c_tiles_m - first_m, GRP);
  int in_g = cluster_id % width;
  int cm = first_m + (in_g % gs);
  int cn = in_g / gs;

  int mma_m = cm * cl_m + int(get<1>(cta_in_cluster_coord_vmnk));
  int mma_n = cn * cl_n + int(get<2>(cta_in_cluster_coord_vmnk));
  auto mma_coord_vmnk = make_coord(get<0>(cta_in_cluster_coord_vmnk), mma_m, mma_n, _);
  auto mma_coord = select<1,2,3>(mma_coord_vmnk);

  Tensor gA = local_tile(mA, mma_tiler, mma_coord, Step<_1, X,_1>{});
  Tensor gB = local_tile(mB, mma_tiler, mma_coord, Step< X,_1,_1>{});
  Tensor gD = local_tile(mD, mma_tiler, mma_coord, Step<_1,_1, X>{});

  extern __shared__ char shared_memory[];
  SharedStorage& shared_storage = *reinterpret_cast<SharedStorage*>(shared_memory);
  Tensor tCsA = shared_storage.tensor_sA();
  Tensor tCsB = shared_storage.tensor_sB();

  auto mma_v = get<0>(mma_coord_vmnk);
  ThrMMA cta_mma = tiled_mma.get_slice(mma_v);
  Tensor tCgA = cta_mma.partition_A(gA);
  Tensor tCgB = cta_mma.partition_B(gB);
  Tensor tCgD = cta_mma.partition_C(gD);
  Tensor tCrA = cta_mma.make_fragment_A(tCsA);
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

  if (mask_log && blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
    mask_log[0] = tma_mcast_mask_a;
    mask_log[1] = tma_mcast_mask_b;
    mask_log[2] = mma_mcast_mask_c;
  }

  int tma_transaction_bytes = int(size<0>(cluster_layout_vmnk)) * sizeof(make_tensor_like(tAsA(_,0))) +
                              int(size<0>(cluster_layout_vmnk)) * sizeof(make_tensor_like(tBsB(_,0)));

  if (warp_id == 0 && elect_one_thr) {
    int num_mcast_participants = size<1>(cluster_layout_vmnk) + size<2>(cluster_layout_vmnk) - 1;
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      cute::initialize_barrier(shared_storage.full_barrier[s], 1);
      cute::initialize_barrier(shared_storage.empty_barrier[s], num_mcast_participants);
    }
    cute::initialize_barrier(shared_storage.done_barrier, 1);
  }
  if constexpr (decltype(size(cluster_shape))::value > 1) {
    cute::cluster_sync();
  } else {
    __syncthreads();
  }

  const int num_k_tiles = size<3>(tCgA);

  if (warp_id == 4 && elect_one_thr) {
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
        if (k_tile == num_k_tiles - 1) cutlass::arch::umma_arrive(&shared_storage.done_barrier);
      } else {
        cutlass::arch::umma_arrive(&shared_storage.empty_barrier[s]);
        if (k_tile == num_k_tiles - 1) cutlass::arch::umma_arrive(&shared_storage.done_barrier);
      }
    }
  }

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
      uint4 vec{
        *reinterpret_cast<uint32_t*>(&p0),
        *reinterpret_cast<uint32_t*>(&p1),
        *reinterpret_cast<uint32_t*>(&p2),
        *reinterpret_cast<uint32_t*>(&p3)
      };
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

template <bool TWO_SM, int CM, int CN>
cudaError_t launch_cluster_gemm(const __nv_bfloat16* dA_raw, const __nv_bfloat16* dB_raw,
                                __nv_bfloat16* dD_raw, int M, int N, int K, uint32_t* d_masks = nullptr) {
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

  using MmaOp = cute::conditional_t<
      TWO_SM,
      SM100_MMA_F16BF16_2x1SM_SS<TypeA, TypeB, float, 256, 256, UMMA::Major::K, UMMA::Major::K>,
      SM100_MMA_F16BF16_SS<TypeA, TypeB, float, 128, 256, UMMA::Major::K, UMMA::Major::K>>;
  TiledMMA tiled_mma = make_tiled_mma(MmaOp{});
  auto bM = tile_size<0>(tiled_mma);
  auto bN = tile_size<1>(tiled_mma);
  auto bK = tile_size<2>(tiled_mma) * Int<4>{};
  auto mma_tiler = make_shape(bM, bN, bK);

  auto mma_shape_A = partition_shape_A(tiled_mma, make_shape(size<0>(mma_tiler), size<2>(mma_tiler)));
  auto mma_shape_B = partition_shape_B(tiled_mma, make_shape(size<1>(mma_tiler), size<2>(mma_tiler)));
  auto sA_layout = UMMA::tile_to_mma_shape(UMMA::Layout_K_SW128_Atom<TypeA>{}, append(mma_shape_A, Int<STAGES>{}));
  auto sB_layout = UMMA::tile_to_mma_shape(UMMA::Layout_K_SW128_Atom<TypeB>{}, append(mma_shape_B, Int<STAGES>{}));
  using SMEMStorage = McastSharedStorage<TypeA, TypeB, decltype(sA_layout), decltype(sB_layout), STAGES>;

  auto cluster_shape = make_shape(Int<CM>{}, Int<CN>{}, Int<1>{});
  Layout cluster_layout_vmnk = tiled_divide(make_layout(cluster_shape),
                                            make_tile(typename decltype(tiled_mma)::AtomThrID{}));

  auto make_atoms_and_launch = [&](auto tma_atom_A, auto tma_atom_B) -> cudaError_t {
    Tensor mA_tma = tma_atom_A.get_tma_tensor(shape(mA));
    Tensor mB_tma = tma_atom_B.get_tma_tensor(shape(mB));
    int tiles_m = M / int(bM);
    int tiles_n = N / int(bN);
    int num_clusters = (tiles_m / int(size<1>(cluster_layout_vmnk))) *
                       (tiles_n / int(size<2>(cluster_layout_vmnk)));
    dim3 dimBlock(160);
    dim3 dimCluster(CM, CN, 1);
    dim3 dimGrid(num_clusters * CM, CN, 1);
    int smemBytes = sizeof(SMEMStorage);

    auto* kptr = &cluster_mcast_gemm_device<TWO_SM, STAGES, SMEMStorage,
                                            decltype(mA_tma), decltype(mB_tma), decltype(mD),
                                            decltype(mma_tiler), decltype(tiled_mma), decltype(cluster_shape),
                                            decltype(tma_atom_A), decltype(tma_atom_B)>;
    CK(cudaFuncSetAttribute(kptr, cudaFuncAttributeMaxDynamicSharedMemorySize, smemBytes));
    if constexpr (CM * CN > 8) {
      CK(cudaFuncSetAttribute(kptr, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
    }
    cutlass::ClusterLaunchParams params = {dimGrid, dimBlock, dimCluster, smemBytes};
    cutlass::Status st = cutlass::launch_kernel_on_cluster(
        params, (void const*)kptr, mA_tma, mB_tma, mD, mma_tiler, tiled_mma, cluster_shape,
        tiles_m, tiles_n, d_masks, tma_atom_A, tma_atom_B);
    return (st == cutlass::Status::kSuccess) ? cudaGetLastError() : cudaErrorLaunchFailure;
  };

  if constexpr (!TWO_SM && CM == 1 && CN == 1) {
    Copy_Atom tma_A = make_tma_atom(SM90_TMA_LOAD{}, mA, sA_layout(_,_,_,Int<0>{}), select<0,2>(mma_tiler));
    Copy_Atom tma_B = make_tma_atom(SM90_TMA_LOAD{}, mB, sB_layout(_,_,_,Int<0>{}), select<1,2>(mma_tiler));
    return make_atoms_and_launch(tma_A, tma_B);
  } else if constexpr (!TWO_SM) {
    Copy_Atom tma_A = make_tma_atom(SM90_TMA_LOAD_MULTICAST{}, mA, sA_layout(_,_,_,Int<0>{}),
                                    select<0,2>(mma_tiler), size<2>(cluster_layout_vmnk));
    Copy_Atom tma_B = make_tma_atom(SM90_TMA_LOAD_MULTICAST{}, mB, sB_layout(_,_,_,Int<0>{}),
                                    select<1,2>(mma_tiler), size<1>(cluster_layout_vmnk));
    return make_atoms_and_launch(tma_A, tma_B);
  } else if constexpr (CM == 2 && CN == 1) {
    Copy_Atom tma_A = make_tma_atom_A_sm100(SM100_TMA_2SM_LOAD{}, mA, sA_layout(_,_,_,Int<0>{}), mma_tiler, tiled_mma, cluster_layout_vmnk);
    Copy_Atom tma_B = make_tma_atom_B_sm100(SM100_TMA_2SM_LOAD{}, mB, sB_layout(_,_,_,Int<0>{}), mma_tiler, tiled_mma, cluster_layout_vmnk);
    return make_atoms_and_launch(tma_A, tma_B);
  } else {
    Copy_Atom tma_A = make_tma_atom_A_sm100(SM100_TMA_2SM_LOAD_MULTICAST{}, mA, sA_layout(_,_,_,Int<0>{}), mma_tiler, tiled_mma, cluster_layout_vmnk);
    Copy_Atom tma_B = make_tma_atom_B_sm100(SM100_TMA_2SM_LOAD_MULTICAST{}, mB, sB_layout(_,_,_,Int<0>{}), mma_tiler, tiled_mma, cluster_layout_vmnk);
    return make_atoms_and_launch(tma_A, tma_B);
  }
}

#endif // CUTLASS_ARCH_MMA_SM100_SUPPORTED

int main(int argc, char** argv) {
  std::string only_mode = "";
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--only") == 0 && i + 1 < argc) only_mode = argv[++i];
  }

  cudaDeviceProp prop;
  CK(cudaGetDeviceProperties(&prop, 0));
  int clock_khz = 0;
  CK(cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, 0));
  printf("device: %s (cc %d.%d, %d SMs, max SM clock %.3f GHz, L2 %.1f MiB)\n",
         prop.name, prop.major, prop.minor, prop.multiProcessorCount,
         clock_khz * 1e-6, prop.l2CacheSize / (1024.0 * 1024.0));

  if (!only_mode.empty()) {
    int M = 8192, N = 8192, K = 8192;
    size_t sz = (size_t)M * K * sizeof(__nv_bfloat16);
    __nv_bfloat16 *dA, *dB, *dD;
    CK(cudaMalloc(&dA, sz)); CK(cudaMalloc(&dB, sz)); CK(cudaMalloc(&dD, sz));
    CK(cudaMemset(dA, 0x3c, sz)); CK(cudaMemset(dB, 0x3c, sz));
    if (only_mode == "mcast_1x1") CK(launch_cluster_gemm<false, 1, 1>(dA, dB, dD, M, N, K));
    else if (only_mode == "mcast_2x1_2sm") CK(launch_cluster_gemm<true, 2, 1>(dA, dB, dD, M, N, K));
    else if (only_mode == "mcast_2x2_1sm") CK(launch_cluster_gemm<false, 2, 2>(dA, dB, dD, M, N, K));
    else if (only_mode == "mcast_2x2_2sm") CK(launch_cluster_gemm<true, 2, 2>(dA, dB, dD, M, N, K));
    else if (only_mode == "mcast_4x2_2sm") CK(launch_cluster_gemm<true, 4, 2>(dA, dB, dD, M, N, K));
    else if (only_mode == "mcast_4x4_2sm") CK(launch_cluster_gemm<true, 4, 4>(dA, dB, dD, M, N, K));
    else { fprintf(stderr, "Unknown --only %s\n", only_mode.c_str()); return 1; }
    CK(cudaDeviceSynchronize());
    printf("ncu single launch [%s] 8192^3 BF16 complete -> PASS\n", only_mode.c_str());
    CK(cudaFree(dA)); CK(cudaFree(dB)); CK(cudaFree(dD));
    return 0;
  }

  // ---------------- Part 1: TMEM 32..512 cols & Co-Residency ----------------
  printf("\n=== [Part 1] SM103 TMEM Full 512-Col (256.0 KiB) Verification & Occupancy Cliff ===\n");
  int num_sms = prop.multiProcessorCount;
  int *d_active, *d_peak;
  unsigned long long *d_bad;
  CK(cudaMalloc(&d_active, num_sms * sizeof(int)));
  CK(cudaMalloc(&d_peak, num_sms * sizeof(int)));
  CK(cudaMalloc(&d_bad, sizeof(unsigned long long)));

  run_tmem_case<128,  32>(num_sms, d_active, d_peak, d_bad);
  run_tmem_case<128,  64>(num_sms, d_active, d_peak, d_bad);
  run_tmem_case<128, 128>(num_sms, d_active, d_peak, d_bad);
  run_tmem_case<128, 256>(num_sms, d_active, d_peak, d_bad);
  run_tmem_case<128, 512>(num_sms, d_active, d_peak, d_bad);

  run_tmem_case<512,  32>(num_sms, d_active, d_peak, d_bad);
  run_tmem_case<512,  64>(num_sms, d_active, d_peak, d_bad);
  run_tmem_case<512, 128>(num_sms, d_active, d_peak, d_bad);
  run_tmem_case<512, 256>(num_sms, d_active, d_peak, d_bad);
  run_tmem_case<512, 512>(num_sms, d_active, d_peak, d_bad);

  CK(cudaFree(d_active)); CK(cudaFree(d_peak)); CK(cudaFree(d_bad));

  // ---------------- Part 2: Cluster Occupancy & DSMEM ----------------
  printf("\n=== [Part 2a] cudaOccupancyMaxActiveClusters on B300 (256 threads, 4 KiB SMEM/CTA) ===\n");
  uint32_t* d_sink32 = nullptr;
  uint64_t* d_cycles = nullptr;
  CK(cudaMalloc(&d_sink32, 4 * sizeof(uint32_t)));
  CK(cudaMalloc(&d_cycles, sizeof(uint64_t)));

  int c_dims[][2] = {{1,1}, {2,1}, {2,2}, {4,2}, {4,4}, {8,4}};
  for (auto& cd : c_dims) {
    int csz = cd[0] * cd[1];
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(cd[0] * 64, cd[1] * 64, 1);
    cfg.blockDim = dim3(256, 1, 1);
    cfg.dynamicSmemBytes = 0;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim.x = cd[0];
    attr.val.clusterDim.y = cd[1];
    attr.val.clusterDim.z = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;

    CK(cudaFuncSetAttribute(dummy_cluster_probe_kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 0));
    int act_portable = 0;
    cudaError_t ep = cudaOccupancyMaxActiveClusters(&act_portable, dummy_cluster_probe_kernel, &cfg);
    if (ep != cudaSuccess) { cudaGetLastError(); act_portable = 0; }

    CK(cudaFuncSetAttribute(dummy_cluster_probe_kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
    int act_nonport = 0;
    cudaError_t en = cudaOccupancyMaxActiveClusters(&act_nonport, dummy_cluster_probe_kernel, &cfg);
    if (en != cudaSuccess) { cudaGetLastError(); act_nonport = 0; }

    printf("  cluster %dx%d (%2d CTAs) | portable max_clusters=%4d (%4d CTAs) | non-portable max_clusters=%4d (%4d CTAs)\n",
           cd[0], cd[1], csz, act_portable, act_portable * csz, act_nonport, act_nonport * csz);
  }

  printf("\n=== [Part 2b] DSMEM (mapa.shared::cluster) Latency & Aggregate Bandwidth ===\n");
  const int lat_iters = 65536;
  cudaEvent_t e0, e1;
  CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  std::vector<double> lat_cyc, lat_ns;
  for (int t = 0; t < 7; ++t) {
    CK(cudaEventRecord(e0));
    dsmem_latency_kernel<<<2, 128>>>(d_cycles, d_sink32, lat_iters);
    CK(cudaEventRecord(e1));
    CK(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    uint64_t cyc = 0;
    CK(cudaMemcpy(&cyc, d_cycles, sizeof(uint64_t), cudaMemcpyDeviceToHost));
    if (t >= 2) {
      lat_cyc.push_back(double(cyc) / lat_iters);
      lat_ns.push_back((double(ms) * 1e6) / lat_iters);
    }
  }
  std::sort(lat_cyc.begin(), lat_cyc.end());
  std::sort(lat_ns.begin(), lat_ns.end());
  printf("  DSMEM peer ld.shared::cluster.u32 latency: median %.1f cycles [%.1f, %.1f], %.2f ns [%.2f, %.2f]\n",
         lat_cyc[2], lat_cyc.front(), lat_cyc.back(), lat_ns[2], lat_ns.front(), lat_ns.back());

  int smem_bw_bytes = 2048 * sizeof(uint4); // 32 KiB
  CK(cudaFuncSetAttribute(dsmem_bandwidth_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bw_bytes));
  const int bw_loops = 4096;
  int bw_grid = num_sms - (num_sms % 2); // 148 CTAs = 74 2-CTA clusters
  double bytes_per_launch = double(bw_grid) * 512.0 * double(bw_loops) * 8.0 * 16.0;
  std::vector<double> dsmem_tbs, dsmem_b_clk;
  for (int t = 0; t < 7; ++t) {
    CK(cudaEventRecord(e0));
    dsmem_bandwidth_kernel<<<bw_grid, 512, smem_bw_bytes>>>(d_cycles, d_sink32, bw_loops);
    CK(cudaEventRecord(e1));
    CK(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    uint64_t cyc = 0;
    CK(cudaMemcpy(&cyc, d_cycles, sizeof(uint64_t), cudaMemcpyDeviceToHost));
    if (t >= 2) {
      dsmem_tbs.push_back(bytes_per_launch / (double(ms) * 1e-3) / 1e12);
      dsmem_b_clk.push_back((512.0 * bw_loops * 8.0 * 16.0) / double(cyc));
    }
  }
  std::sort(dsmem_tbs.begin(), dsmem_tbs.end());
  std::sort(dsmem_b_clk.begin(), dsmem_b_clk.end());
  printf("  DSMEM peer ld.shared::cluster.v4.u32 (%d CTAs): median %.2f TB/s [%.2f, %.2f], %.1f B/clk/SM\n",
         bw_grid, dsmem_tbs[2], dsmem_tbs.front(), dsmem_tbs.back(), dsmem_b_clk[2]);

  // ---------------- Part 3: 8192^3 BF16 Cluster Multicast Sweep ----------------
  printf("\n=== [Part 3] 8192^3 BF16 tcgen05 + TMA Multicast Cluster Sweep ===\n");
  const int M = 8192, N = 8192, K = 8192;
  std::vector<__nv_bfloat16> hA((size_t)M * K), hB((size_t)N * K);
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

  cublasHandle_t blas;
  CKB(cublasCreate(&blas));
  float alpha = 1.0f, beta = 0.0f;
  CKB(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K,
                   &alpha, dB, CUDA_R_16BF, K, dA, CUDA_R_16BF, K,
                   &beta, dRef, CUDA_R_16BF, N,
                   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
  CK(cudaDeviceSynchronize());

  std::vector<__nv_bfloat16> hRef((size_t)M * N), hOut((size_t)M * N);
  CK(cudaMemcpy(hRef.data(), dRef, hRef.size() * 2, cudaMemcpyDeviceToHost));

  auto run_mcast_cfg = [&](const char* name, auto launcher) {
    CK(cudaMemset(dD, 0, (size_t)M * N * 2));
    CK(cudaMemset(d_sink32, 0, 4 * sizeof(uint32_t)));
    CK(launcher(d_sink32));
    CK(cudaDeviceSynchronize());
    uint32_t masks[3] = {0, 0, 0};
    CK(cudaMemcpy(masks, d_sink32, 3 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hOut.data(), dD, hOut.size() * 2, cudaMemcpyDeviceToHost));

    double max_abs = 0.0, max_r = 0.0;
    size_t step = (size_t)M * N / 262144;
    for (size_t i = 0; i < (size_t)M * N; i += step) {
      double v = __bfloat162float(hOut[i]);
      double r = __bfloat162float(hRef[i]);
      max_abs = std::max(max_abs, std::fabs(v - r));
      max_r = std::max(max_r, std::fabs(r));
    }
    double rel = max_abs / std::max(max_r, 1e-6);
    if (rel > 2e-2) {
      fprintf(stderr, "FAIL %s rel=%.4e\n", name, rel);
      exit(2);
    }

    for (int w = 0; w < 3; ++w) CK(launcher(nullptr));
    CK(cudaDeviceSynchronize());
    std::vector<double> ms_v(5);
    for (int t = 0; t < 5; ++t) {
      CK(cudaEventRecord(e0));
      for (int r = 0; r < 6; ++r) CK(launcher(nullptr));
      CK(cudaEventRecord(e1));
      CK(cudaEventSynchronize(e1));
      float ms = 0.0f;
      CK(cudaEventElapsedTime(&ms, e0, e1));
      ms_v[t] = double(ms) / 6.0;
    }
    std::sort(ms_v.begin(), ms_v.end());
    double med_ms = ms_v[2];
    double tflops = (2.0 * double(M) * double(N) * double(K)) / (med_ms * 1e-3) / 1e12;
    printf("  %-26s | masks A=0x%04x B=0x%04x C=0x%04x | %6.3f ms [%6.3f, %6.3f] | %7.1f TFLOP/s (%5.1f%%) | rel %.2e PASS\n",
           name, masks[0], masks[1], masks[2], med_ms, ms_v.front(), ms_v.back(),
           tflops, 100.0 * tflops / 2250.0, rel);
    fflush(stdout);
  };

  run_mcast_cfg("1x1 (1-CTA, no mcast)",    [&](uint32_t* m) { return launch_cluster_gemm<false, 1, 1>(dA, dB, dD, M, N, K, m); });
  run_mcast_cfg("2x1 (2-CTA UMMA)",         [&](uint32_t* m) { return launch_cluster_gemm<true,  2, 1>(dA, dB, dD, M, N, K, m); });
  run_mcast_cfg("2x2 (1-CTA mcast, c=4)",   [&](uint32_t* m) { return launch_cluster_gemm<false, 2, 2>(dA, dB, dD, M, N, K, m); });
  run_mcast_cfg("2x2 (2-CTA mcast, c=4)",   [&](uint32_t* m) { return launch_cluster_gemm<true,  2, 2>(dA, dB, dD, M, N, K, m); });
  run_mcast_cfg("4x2 (2-CTA mcast, c=8)",   [&](uint32_t* m) { return launch_cluster_gemm<true,  4, 2>(dA, dB, dD, M, N, K, m); });
  run_mcast_cfg("4x4 (2-CTA mcast, c=16*)", [&](uint32_t* m) { return launch_cluster_gemm<true,  4, 4>(dA, dB, dD, M, N, K, m); });

  cublasDestroy(blas);
  CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
  CK(cudaFree(dA)); CK(cudaFree(dB)); CK(cudaFree(dD)); CK(cudaFree(dRef));
  CK(cudaFree(d_sink32)); CK(cudaFree(d_cycles));
  printf("\nALL CHECKS PASSED\n");
  return 0;
}

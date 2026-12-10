// exp1_clc_vs_schedulers_b300.cu
// Chapter 16 Experiment 1: Five Tile Schedulers on Blackwell B300 (SM103)
//   (0) Non-Persistent (1 CTA per output tile, prologue/TMEM setup per tile)
//   (1) Static Persistent (grid = 148 CTAs, strided static tile assignment)
//   (2) Atomic Dynamic Queue (grid = 148 CTAs, global atomicAdd counter + reset)
//   (3) Blackwell Hardware CLC 1-CTA (full logical grid, clusterlaunchcontrol.try_cancel.async...b128)
//   (4) Blackwell Hardware CLC 2x1 Cluster (2-CTA multicast UGETNEXTWORKID.BROADCAST)
//   (5) Two-Phase Persistent Stream-K (148 CTAs, even K-iteration splitting + turnstile deterministic fixup)
//
// Workloads:
//   (A) Wave quantization sweep: T in {148, 160, 296, 308} output tiles of 128x256x64 BF16 at K = 8192
//   (B) Ragged-K grouped GEMM: 512 tiles of 128x256 with K_i skewed in [256, 8192]
//   (C) Busy-SM contention & mid-GEMM preemption: T = 592 tiles (M = 4736, N = 4096, K = 8192)
//       while a high-priority CUDA stream holds 28 of 148 SMs (and mid-GEMM preemption turnaround).
//
// Compile (SM103 native SASS):
//   nvcc -O3 -std=c++17 --expt-relaxed-constexpr -DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK \
//        -gencode arch=compute_103a,code=sm_103a -Xptxas -v \
//        -I$CUTLASS/include -I$CUTLASS/tools/util/include \
//        labs/ch16/exp1_clc_vs_schedulers_b300.cu -o labs/ch16/build/exp1_clc_vs_schedulers_b300 -lcuda -lcublas

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>
#include <numeric>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>

#include <cutlass/half.h>
#include <cutlass/arch/barrier.h>
#include <cutlass/cluster_launch.hpp>

#include <cute/tensor.hpp>
#include <cute/arch/cluster_sm90.hpp>
#include <cute/arch/tmem_allocator_sm100.hpp>
#include <cute/atom/mma_traits_sm100.hpp>
#include <cute/atom/copy_traits_sm100.hpp>

using namespace cute;

#define CUDA_CHECK(expr)                                                                 \
  do {                                                                                   \
    cudaError_t _err = (expr);                                                           \
    if (_err != cudaSuccess) {                                                           \
      fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,                   \
              cudaGetErrorString(_err));                                                 \
      std::exit(1);                                                                      \
    }                                                                                    \
  } while (0)

static constexpr int TILE_M = 128;
static constexpr int TILE_N = 256;
static constexpr int TILE_K = 64;
static constexpr int STAGES = 3;
static constexpr int NUM_SMS = 148;

enum SchedMode {
  SCHED_NON_PERSISTENT = 0,
  SCHED_STATIC_PERSISTENT = 1,
  SCHED_ATOMIC_QUEUE = 2,
  SCHED_CLC_1CTA = 3,
  SCHED_CLC_2CTA = 4,
};

template <class TypeA, class TypeB, class ASmemLayout, class BSmemLayout>
struct ClcGemmSharedStorage {
  alignas(128) cute::ArrayEngine<TypeA, cute::cosize_v<ASmemLayout>> A;
  alignas(128) cute::ArrayEngine<TypeB, cute::cosize_v<BSmemLayout>> B;
  alignas(16) uint64_t full_mbar[STAGES];
  alignas(16) uint64_t empty_mbar[STAGES];
  alignas(16) uint64_t mma_done_mbar;
  alignas(16) uint64_t clc_mbar;
  alignas(16) uint4 clc_resp;
  alignas(16) uint32_t tmem_base_ptr;
  uint32_t shared_next_tile;

  CUTE_DEVICE constexpr auto tensor_sA() { return make_tensor(make_smem_ptr(A.begin()), ASmemLayout{}); }
  CUTE_DEVICE constexpr auto tensor_sB() { return make_tensor(make_smem_ptr(B.begin()), BSmemLayout{}); }
};

// Issue async Blackwell CLC cancel into `clc_resp` tracked by `clc_mbar` (16 B tx).
// For 1x1x1 cluster: single-CTA try_cancel; for >1 CTA cluster: multicast::cluster::all.
template <bool CLUSTER_MCAST>
__device__ __forceinline__ void clc_expect_tx_local(uint64_t* clc_mbar_ptr) {
  uint32_t mbar_smem = static_cast<uint32_t>(__cvta_generic_to_shared(clc_mbar_ptr));
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 16;\n\t"
               :: "r"(mbar_smem) : "memory");
}

template <bool CLUSTER_MCAST>
__device__ __forceinline__ void clc_issue_try_cancel(uint4* clc_resp_ptr, uint64_t* clc_mbar_ptr) {
  uint32_t resp_smem = static_cast<uint32_t>(__cvta_generic_to_shared(clc_resp_ptr));
  uint32_t mbar_smem = static_cast<uint32_t>(__cvta_generic_to_shared(clc_mbar_ptr));
  if constexpr (CLUSTER_MCAST) {
    asm volatile(
        "clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.multicast::cluster::all.b128 [%1], [%0];\n\t"
        :
        : "r"(mbar_smem), "r"(resp_smem)
        : "memory");
  } else {
    asm volatile(
        "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 16;\n\t"
        "clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 [%1], [%0];\n\t"
        :
        : "r"(mbar_smem), "r"(resp_smem)
        : "memory");
  }
}

// Wait on `clc_mbar` parity, decode 128-bit response obeying PTX ISA 9.5 UB Rule 1 (@p_ok guard)
// and fence.proxy.async.shared::cta before reusing `clc_resp`.
__device__ __forceinline__ bool clc_wait_and_decode(
    uint4* clc_resp_ptr,
    uint64_t* clc_mbar_ptr,
    int& clc_phase,
    int cluster_rank_x,
    int& out_tile_idx) {
  uint32_t resp_smem = static_cast<uint32_t>(__cvta_generic_to_shared(clc_resp_ptr));
  uint32_t mbar_smem = static_cast<uint32_t>(__cvta_generic_to_shared(clc_mbar_ptr));
  uint32_t pred_ok = 0, cx = 0, cy = 0, cz = 0;
  if (cy == 0x7fffffff || cz == 0x7fffffff) return false;
  asm volatile(
      "{\n\t"
      ".reg .pred p_done, p_ok;\n\t"
      ".reg .b128 resp;\n\t"
      ".reg .b32 dummy;\n\t"
      "CLC_WAIT_LOOP:\n\t"
      "mbarrier.try_wait.parity.shared::cta.b64 p_done, [%4], %6, 1000000;\n\t"
      "@!p_done bra CLC_WAIT_LOOP;\n\t"
      "ld.shared.b128 resp, [%5];\n\t"
      "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p_ok, resp;\n\t"
      "selp.u32 %0, 1, 0, p_ok;\n\t"
      "@p_ok clusterlaunchcontrol.query_cancel.get_first_ctaid.v4.b32.b128 {%1, %2, %3, dummy}, resp;\n\t"
      "fence.proxy.async.shared::cta;\n\t"
      "}\n\t"
      : "=r"(pred_ok), "=r"(cx), "=r"(cy), "=r"(cz)
      : "r"(mbar_smem), "r"(resp_smem), "r"(clc_phase)
      : "memory");
  clc_phase ^= 1;
  if (!pred_ok) return false;
  out_tile_idx = static_cast<int>(cx) + cluster_rank_x;
  return true;
}

#if defined(CUTLASS_ARCH_MMA_SM100_SUPPORTED)

// Unified BF16 128x256x64 TMA + tcgen05.mma + TMEM kernel parameterized by scheduler mode.
// Also supports optional per-tile `k_tiles_per_output` array for Ragged-K benchmarking!
template <int MODE, class SharedStorage, class ATensor, class BTensor, class DTensor,
          class MmaTiler_MNK, class TiledMMA, class TmaAtomA, class TmaAtomB>
__global__ __launch_bounds__(160, 1)
void gemm_bf16_sched_kernel(
    ATensor mA, BTensor mB, DTensor mD,
    MmaTiler_MNK mma_tiler, TiledMMA tiled_mma,
    int tiles_m, int tiles_n, int default_k_tiles,
    const int* __restrict__ ragged_k_tiles,
    uint32_t* __restrict__ atomic_queue_counter,
    CUTE_GRID_CONSTANT TmaAtomA const tma_atom_A,
    CUTE_GRID_CONSTANT TmaAtomB const tma_atom_B) {
  extern __shared__ char smem_buf[];
  SharedStorage& ss = *reinterpret_cast<SharedStorage*>(smem_buf);
  Tensor tCsA = ss.tensor_sA();
  Tensor tCsB = ss.tensor_sB();

  const int warp_id = threadIdx.x >> 5;
  const int lane_id = threadIdx.x & 31;
  uint32_t elect_thr = cute::elect_one_sync();
  const int total_tiles = tiles_m * tiles_n;

  int cluster_rank_x = 0;
  if constexpr (MODE == SCHED_CLC_2CTA) {
    cluster_rank_x = int(cute::block_rank_in_cluster());
  }

  // Allocate TMEM once per persistent CTA! (Non-persistent pays this on every tile)
  using TmemAllocator = cute::TMEM::Allocator1Sm;
  TmemAllocator tmem_alloc{};
  if (warp_id == 0) {
    tmem_alloc.allocate(TmemAllocator::Sm100TmemCapacityColumns, &ss.tmem_base_ptr);
  }
  if (warp_id == 0 && elect_thr) {
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      cute::initialize_barrier(ss.full_mbar[s], 1);
      cute::initialize_barrier(ss.empty_mbar[s], 1);
    }
    cute::initialize_barrier(ss.mma_done_mbar, 1);
    cute::initialize_barrier(ss.clc_mbar, 1);
  }
  if constexpr (MODE == SCHED_CLC_2CTA) {
    cute::cluster_sync();
  } else {
    __syncthreads();
  }

  ThrMMA cta_mma = tiled_mma.get_slice(Int<0>{});
  Tensor tCrA = cta_mma.make_fragment_A(tCsA);
  Tensor tCrB = cta_mma.make_fragment_B(tCsB);

  int prod_iter = 0;
  int cons_stage = 0, cons_phase = 0;
  int done_phase = 0;
  int clc_phase = 0;

  int cur_tile = static_cast<int>(blockIdx.x);
  bool has_work = (cur_tile < total_tiles);

  while (has_work) {
    int tm = cur_tile / tiles_n;
    int tn = cur_tile % tiles_n;
    int num_k_tiles = (ragged_k_tiles != nullptr) ? ragged_k_tiles[cur_tile] : default_k_tiles;

    auto mma_coord = make_coord(tm, tn, _);
    Tensor gA = local_tile(mA, mma_tiler, mma_coord, Step<_1, X, _1>{});
    Tensor gB = local_tile(mB, mma_tiler, mma_coord, Step<X, _1, _1>{});
    Tensor gD = local_tile(mD, mma_tiler, mma_coord, Step<_1, _1, X>{});

    Tensor tCgA = cta_mma.partition_A(gA);
    Tensor tCgB = cta_mma.partition_B(gB);
    Tensor tCgD = cta_mma.partition_C(gD);
    Tensor tCtAcc = cta_mma.make_fragment_C(tCgD);
    tCtAcc.data() = ss.tmem_base_ptr;

    auto [tAgA, tAsA] = tma_partition(tma_atom_A, Int<0>{}, Layout<_1>{},
                                      group_modes<0, 3>(tCsA), group_modes<0, 3>(tCgA));
    auto [tBgB, tBsB] = tma_partition(tma_atom_B, Int<0>{}, Layout<_1>{},
                                      group_modes<0, 3>(tCsB), group_modes<0, 3>(tCgB));
    constexpr int tx_bytes = TILE_M * TILE_K * sizeof(cutlass::bfloat16_t) +
                             TILE_N * TILE_K * sizeof(cutlass::bfloat16_t);

    // Issue CLC fetch asynchronously AFTER starting tile setup (CLC throttling pattern)
    if constexpr (MODE == SCHED_CLC_1CTA) {
      if (warp_id == 4 && elect_thr) {
        clc_issue_try_cancel<false>(&ss.clc_resp, &ss.clc_mbar);
      }
    } else if constexpr (MODE == SCHED_CLC_2CTA) {
      if (warp_id == 4 && elect_thr) {
        clc_expect_tx_local<true>(&ss.clc_mbar);
        if (cluster_rank_x == 0) {
          clc_issue_try_cancel<true>(&ss.clc_resp, &ss.clc_mbar);
        }
      }
    }

    // Warp 4: TMA Producer
    if (warp_id == 4 && elect_thr) {
      for (int kt = 0; kt < num_k_tiles; ++kt) {
        int s = prod_iter % STAGES;
        if (prod_iter >= STAGES) {
          int empty_phase = ((prod_iter / STAGES) - 1) & 1;
          cute::wait_barrier(ss.empty_mbar[s], empty_phase);
        }
        cute::set_barrier_transaction_bytes(ss.full_mbar[s], tx_bytes);
        copy(tma_atom_A.with(ss.full_mbar[s]), tAgA(_, kt), tAsA(_, s));
        copy(tma_atom_B.with(ss.full_mbar[s]), tBgB(_, kt), tBsB(_, s));
        prod_iter++;
      }
    }

    // Warp 0: UMMA Consumer
    if (warp_id == 0) {
      tiled_mma.accumulate_ = UMMA::ScaleOut::Zero;
      for (int kt = 0; kt < num_k_tiles; ++kt) {
        cute::wait_barrier(ss.full_mbar[cons_stage], cons_phase);
        #pragma unroll
        for (int kb = 0; kb < size<2>(tCrA); ++kb) {
          gemm(tiled_mma, tCrA(_, _, kb, cons_stage), tCrB(_, _, kb, cons_stage), tCtAcc);
          tiled_mma.accumulate_ = UMMA::ScaleOut::One;
        }
        cutlass::arch::umma_arrive(&ss.empty_mbar[cons_stage]);
        if (kt == num_k_tiles - 1) {
          cutlass::arch::umma_arrive(&ss.mma_done_mbar);
        }
        cons_stage++;
        if (cons_stage == STAGES) {
          cons_stage = 0;
          cons_phase ^= 1;
        }
      }
    }

    // Warps 0..3: Epilogue TMEM -> RMEM -> BF16 GMEM
    if (warp_id < 4) {
      cute::wait_barrier(ss.mma_done_mbar, done_phase);
      done_phase ^= 1;
      asm volatile("tcgen05.fence::after_thread_sync;");
      int row_in_cta = 32 * warp_id + lane_id;
      int global_row = tm * TILE_M + row_in_cta;
      int global_col_base = tn * TILE_N;
      uint32_t tmem_d = ss.tmem_base_ptr;
      #pragma unroll
      for (int col = 0; col < TILE_N; col += 8) {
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

    // Advance scheduler to next tile
    if constexpr (MODE == SCHED_NON_PERSISTENT) {
      has_work = false;
    } else if constexpr (MODE == SCHED_STATIC_PERSISTENT) {
      __syncthreads();
      cur_tile += gridDim.x;
      has_work = (cur_tile < total_tiles);
    } else if constexpr (MODE == SCHED_ATOMIC_QUEUE) {
      if (threadIdx.x == 0) {
        ss.shared_next_tile = atomicAdd(atomic_queue_counter, 1u);
      }
      __syncthreads();
      cur_tile = static_cast<int>(ss.shared_next_tile);
      has_work = (cur_tile < total_tiles);
    } else if constexpr (MODE == SCHED_CLC_1CTA) {
      if (threadIdx.x == 0) {
        int next_t = total_tiles;
        bool ok = clc_wait_and_decode(&ss.clc_resp, &ss.clc_mbar, clc_phase, 0, next_t);
        ss.shared_next_tile = ok ? static_cast<uint32_t>(next_t) : 0xFFFFFFFFu;
      }
      __syncthreads();
      cur_tile = static_cast<int>(ss.shared_next_tile);
      has_work = (ss.shared_next_tile != 0xFFFFFFFFu) && (cur_tile < total_tiles);
    } else if constexpr (MODE == SCHED_CLC_2CTA) {
      if (threadIdx.x == 0) {
        int next_t = total_tiles;
        bool ok = clc_wait_and_decode(&ss.clc_resp, &ss.clc_mbar, clc_phase, cluster_rank_x, next_t);
        ss.shared_next_tile = ok ? static_cast<uint32_t>(next_t) : 0xFFFFFFFFu;
      }
      cute::cluster_sync();
      cur_tile = static_cast<int>(ss.shared_next_tile);
      has_work = (ss.shared_next_tile != 0xFFFFFFFFu) && (cur_tile < total_tiles);
    }
  }

  if constexpr (MODE == SCHED_CLC_2CTA) {
    cute::cluster_sync();
  } else {
    __syncthreads();
  }
  if (warp_id == 0) {
    tmem_alloc.release_allocation_lock();
    tmem_alloc.free(ss.tmem_base_ptr, TmemAllocator::Sm100TmemCapacityColumns);
  }
}

// Persistent Two-Phase Stream-K Kernel (148 CTAs):
//   Splits total_work = total_tiles * num_k_tiles evenly across 148 SMs, using deterministic
//   turnstile partial-accumulator reduction in L2 workspace for tiles spanning SM boundaries.
template <class SharedStorage, class ATensor, class BTensor, class DTensor,
          class MmaTiler_MNK, class TiledMMA, class TmaAtomA, class TmaAtomB>
__global__ __launch_bounds__(160, 1)
void gemm_bf16_stream_k_kernel(
    ATensor mA, BTensor mB, DTensor mD,
    float* __restrict__ sk_partial_ws,
    uint32_t* __restrict__ sk_locks,
    MmaTiler_MNK mma_tiler, TiledMMA tiled_mma,
    int tiles_m, int tiles_n, int num_k_tiles,
    CUTE_GRID_CONSTANT TmaAtomA const tma_atom_A,
    CUTE_GRID_CONSTANT TmaAtomB const tma_atom_B) {
  extern __shared__ char smem_buf[];
  SharedStorage& ss = *reinterpret_cast<SharedStorage*>(smem_buf);
  Tensor tCsA = ss.tensor_sA();
  Tensor tCsB = ss.tensor_sB();

  const int warp_id = threadIdx.x >> 5;
  const int lane_id = threadIdx.x & 31;
  uint32_t elect_thr = cute::elect_one_sync();
  const int total_tiles = tiles_m * tiles_n;

  // Two-phase Stream-K partition:
  // Full waves run whole data-parallel tiles; remainder tiles (< 148) split K evenly across all 148 CTAs!
  int full_waves = total_tiles / gridDim.x;
  int rem_tiles = total_tiles % gridDim.x;
  int dp_tiles = full_waves * gridDim.x;

  using TmemAllocator = cute::TMEM::Allocator1Sm;
  TmemAllocator tmem_alloc{};
  if (warp_id == 0) {
    tmem_alloc.allocate(TmemAllocator::Sm100TmemCapacityColumns, &ss.tmem_base_ptr);
  }
  if (warp_id == 0 && elect_thr) {
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      cute::initialize_barrier(ss.full_mbar[s], 1);
      cute::initialize_barrier(ss.empty_mbar[s], 1);
    }
    cute::initialize_barrier(ss.mma_done_mbar, 1);
  }
  __syncthreads();

  ThrMMA cta_mma = tiled_mma.get_slice(Int<0>{});
  Tensor tCrA = cta_mma.make_fragment_A(tCsA);
  Tensor tCrB = cta_mma.make_fragment_B(tCsB);

  int prod_iter = 0;
  int cons_stage = 0, cons_phase = 0;
  int done_phase = 0;

  auto run_slice = [&](int tile_id, int k_beg, int k_end, int sk_slot, int slice_ord, bool is_last_slice) {
    if (k_beg >= k_end) return;
    int tm = tile_id / tiles_n;
    int tn = tile_id % tiles_n;
    auto mma_coord = make_coord(tm, tn, _);
    Tensor gA = local_tile(mA, mma_tiler, mma_coord, Step<_1, X, _1>{});
    Tensor gB = local_tile(mB, mma_tiler, mma_coord, Step<X, _1, _1>{});
    Tensor gD = local_tile(mD, mma_tiler, mma_coord, Step<_1, _1, X>{});

    Tensor tCgA = cta_mma.partition_A(gA);
    Tensor tCgB = cta_mma.partition_B(gB);
    Tensor tCgD = cta_mma.partition_C(gD);
    Tensor tCtAcc = cta_mma.make_fragment_C(tCgD);
    tCtAcc.data() = ss.tmem_base_ptr;

    auto [tAgA, tAsA] = tma_partition(tma_atom_A, Int<0>{}, Layout<_1>{},
                                      group_modes<0, 3>(tCsA), group_modes<0, 3>(tCgA));
    auto [tBgB, tBsB] = tma_partition(tma_atom_B, Int<0>{}, Layout<_1>{},
                                      group_modes<0, 3>(tCsB), group_modes<0, 3>(tCgB));
    constexpr int tx_bytes = TILE_M * TILE_K * sizeof(cutlass::bfloat16_t) +
                             TILE_N * TILE_K * sizeof(cutlass::bfloat16_t);

    if (warp_id == 4 && elect_thr) {
      for (int kt = k_beg; kt < k_end; ++kt) {
        int s = prod_iter % STAGES;
        if (prod_iter >= STAGES) {
          int empty_phase = ((prod_iter / STAGES) - 1) & 1;
          cute::wait_barrier(ss.empty_mbar[s], empty_phase);
        }
        cute::set_barrier_transaction_bytes(ss.full_mbar[s], tx_bytes);
        copy(tma_atom_A.with(ss.full_mbar[s]), tAgA(_, kt), tAsA(_, s));
        copy(tma_atom_B.with(ss.full_mbar[s]), tBgB(_, kt), tBsB(_, s));
        prod_iter++;
      }
    }

    if (warp_id == 0) {
      tiled_mma.accumulate_ = UMMA::ScaleOut::Zero;
      for (int kt = k_beg; kt < k_end; ++kt) {
        cute::wait_barrier(ss.full_mbar[cons_stage], cons_phase);
        #pragma unroll
        for (int kb = 0; kb < size<2>(tCrA); ++kb) {
          gemm(tiled_mma, tCrA(_, _, kb, cons_stage), tCrB(_, _, kb, cons_stage), tCtAcc);
          tiled_mma.accumulate_ = UMMA::ScaleOut::One;
        }
        cutlass::arch::umma_arrive(&ss.empty_mbar[cons_stage]);
        if (kt == k_end - 1) {
          cutlass::arch::umma_arrive(&ss.mma_done_mbar);
        }
        cons_stage++;
        if (cons_stage == STAGES) {
          cons_stage = 0;
          cons_phase ^= 1;
        }
      }
    }

    if (warp_id < 4) {
      cute::wait_barrier(ss.mma_done_mbar, done_phase);
      done_phase ^= 1;
      asm volatile("tcgen05.fence::after_thread_sync;");
      int row_in_cta = 32 * warp_id + lane_id;
      int global_row = tm * TILE_M + row_in_cta;
      int global_col_base = tn * TILE_N;
      uint32_t tmem_d = ss.tmem_base_ptr;

      if (sk_slot < 0) {
        // Whole data-parallel tile -> direct BF16 GMEM write
        #pragma unroll
        for (int col = 0; col < TILE_N; col += 8) {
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
      } else {
        // Parallel Stream-K partial-store / single-reducer deterministic fixup in L2 workspace:
        // Every non-last CTA writes its FP32 partial to `sk_partial_ws[blockIdx.x]` with zero
        // waiting and signals `sk_locks[sk_slot]`. Only the single `is_last_slice` CTA for
        // `sk_slot` waits until all `num_peers = slice_ord` peers have signaled, then sums
        // `sk_partial_ws[c0 .. blockIdx.x - 1]` in deterministic order + its own TMEM tile.
        if (!is_last_slice) {
          float* my_ws = sk_partial_ws + static_cast<size_t>(blockIdx.x) * (TILE_M * TILE_N);
          #pragma unroll
          for (int col = 0; col < TILE_N; col += 8) {
            uint32_t r[8];
            uint32_t taddr = tmem_d + ((32u * warp_id) << 16) + col;
            asm volatile(
                "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
                : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]),
                  "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7])
                : "r"(taddr));
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            float* ws_row = my_ws + row_in_cta * TILE_N + col;
            *reinterpret_cast<float4*>(ws_row) = make_float4(
                __uint_as_float(r[0]), __uint_as_float(r[1]), __uint_as_float(r[2]), __uint_as_float(r[3]));
            *reinterpret_cast<float4*>(ws_row + 4) = make_float4(
                __uint_as_float(r[4]), __uint_as_float(r[5]), __uint_as_float(r[6]), __uint_as_float(r[7]));
          }
          asm volatile("bar.sync 1, 128;");
          if (warp_id == 0 && lane_id == 0) {
            asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(sk_locks + sk_slot) : "memory");
          }
        } else {
          int num_peers = slice_ord;
          int c0 = int(blockIdx.x) - num_peers;
          if (num_peers > 0) {
            if (warp_id == 0 && lane_id == 0) {
              uint32_t v = 0;
              do {
                asm volatile("ld.global.acquire.gpu.u32 %0, [%1];" : "=r"(v) : "l"(sk_locks + sk_slot));
                if (v != static_cast<uint32_t>(num_peers)) {
                  asm volatile("nanosleep.u32 20;");
                }
              } while (v != static_cast<uint32_t>(num_peers));
            }
            asm volatile("bar.sync 1, 128;");
          }
          #pragma unroll
          for (int col = 0; col < TILE_N; col += 8) {
            uint32_t r[8];
            uint32_t taddr = tmem_d + ((32u * warp_id) << 16) + col;
            asm volatile(
                "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
                : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]),
                  "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7])
                : "r"(taddr));
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            float acc[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = 0.0f;
            for (int p = c0; p < int(blockIdx.x); ++p) {
              const float* p_row = sk_partial_ws + static_cast<size_t>(p) * (TILE_M * TILE_N) + row_in_cta * TILE_N + col;
              float4 prev0 = *reinterpret_cast<const float4*>(p_row);
              float4 prev1 = *reinterpret_cast<const float4*>(p_row + 4);
              acc[0] += prev0.x; acc[1] += prev0.y; acc[2] += prev0.z; acc[3] += prev0.w;
              acc[4] += prev1.x; acc[5] += prev1.y; acc[6] += prev1.z; acc[7] += prev1.w;
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] += __uint_as_float(r[i]);
            __nv_bfloat162 p0 = __floats2bfloat162_rn(acc[0], acc[1]);
            __nv_bfloat162 p1 = __floats2bfloat162_rn(acc[2], acc[3]);
            __nv_bfloat162 p2 = __floats2bfloat162_rn(acc[4], acc[5]);
            __nv_bfloat162 p3 = __floats2bfloat162_rn(acc[6], acc[7]);
            uint4 vec{
              *reinterpret_cast<uint32_t*>(&p0),
              *reinterpret_cast<uint32_t*>(&p1),
              *reinterpret_cast<uint32_t*>(&p2),
              *reinterpret_cast<uint32_t*>(&p3)
            };
            *reinterpret_cast<uint4*>(&mD(global_row, global_col_base + col)) = vec;
          }
        }
      }
      asm volatile("tcgen05.fence::before_thread_sync;");
    }
    __syncthreads();
  };

  // Phase 1: Full data-parallel waves
  for (int t = blockIdx.x; t < dp_tiles; t += gridDim.x) {
    run_slice(t, 0, num_k_tiles, -1, 0, true);
  }

  // Phase 2: Stream-K remainder split evenly across all 148 SMs
  if (rem_tiles > 0) {
    int sk_total_iters = rem_tiles * num_k_tiles;
    int iters_beg = (sk_total_iters * int(blockIdx.x)) / int(gridDim.x);
    int iters_end = (sk_total_iters * int(blockIdx.x + 1)) / int(gridDim.x);
    if (iters_beg < iters_end) {
      // A CTA with rem_tiles < gridDim.x touches at most 2 remainder tiles:
      // slice 0 (possibly `is_last`) and slice 1 (always `!is_last`, `k_beg == 0`).
      // Run slice 1 FIRST so every non-last partial is published before any CTA waits!
      int sk_slot0 = iters_beg / num_k_tiles;
      int k_beg0 = iters_beg % num_k_tiles;
      int k_end0 = min(num_k_tiles, k_beg0 + (iters_end - iters_beg));
      int next_cur = iters_beg + (k_end0 - k_beg0);

      if (next_cur < iters_end) {
        int sk_slot1 = next_cur / num_k_tiles;
        int k_beg1 = next_cur % num_k_tiles;
        int k_end1 = min(num_k_tiles, k_beg1 + (iters_end - next_cur));
        int tile_iter_start1 = sk_slot1 * num_k_tiles;
        int c0_1 = (tile_iter_start1 * int(gridDim.x)) / sk_total_iters;
        while (((sk_total_iters * (c0_1 + 1)) / int(gridDim.x)) <= tile_iter_start1) c0_1++;
        int slice_ord1 = int(blockIdx.x) - c0_1;
        bool is_last1 = (k_end1 == num_k_tiles);
        run_slice(dp_tiles + sk_slot1, k_beg1, k_end1, sk_slot1, slice_ord1, is_last1);
      }

      int tile_iter_start0 = sk_slot0 * num_k_tiles;
      int c0_0 = (tile_iter_start0 * int(gridDim.x)) / sk_total_iters;
      while (((sk_total_iters * (c0_0 + 1)) / int(gridDim.x)) <= tile_iter_start0) c0_0++;
      int slice_ord0 = int(blockIdx.x) - c0_0;
      bool is_last0 = (k_end0 == num_k_tiles);
      run_slice(dp_tiles + sk_slot0, k_beg0, k_end0, sk_slot0, slice_ord0, is_last0);
    }
  }

  if (warp_id == 0) {
    tmem_alloc.release_allocation_lock();
    tmem_alloc.free(ss.tmem_base_ptr, TmemAllocator::Sm100TmemCapacityColumns);
  }
}

#endif  // CUTLASS_ARCH_MMA_SM100_SUPPORTED

// Blocker kernel holding `busy_sms` SMs (160 threads + large dynamic SMEM = 1 CTA/SM) for `target_ns`
// using `globaltimer` (or early release flag).
__global__ __launch_bounds__(160, 1)
void sm_blocker_kernel(uint64_t duration_ns, uint64_t* started_flag, uint64_t* finished_ts) {
  extern __shared__ uint32_t blocker_smem[];
  if (threadIdx.x == 0 && blockIdx.x == 0 && started_flag != nullptr) {
    asm volatile("st.release.gpu.global.u64 [%0], 1;" :: "l"(started_flag) : "memory");
  }
  uint64_t t0 = 0, now = 0;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  do {
    asm volatile("nanosleep.u32 200;");
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
  } while (now - t0 < duration_ns);
  if (threadIdx.x == 0) {
    blocker_smem[0] = static_cast<uint32_t>(now);
    if (finished_ts != nullptr && blockIdx.x == 0) {
      finished_ts[0] = now;
    }
  }
}

struct BenchStats {
  double median_us;
  double p99_us;
  double tflops;
};

template <int MODE>
cudaError_t launch_sched_gemm(
    cutlass::bfloat16_t const* dA,
    cutlass::bfloat16_t const* dB,
    cutlass::bfloat16_t* dD,
    int M, int N, int K,
    const int* d_ragged_k,
    uint32_t* d_atomic_ctr,
    cudaStream_t stream) {
  using TypeA = cutlass::bfloat16_t;
  using TypeB = cutlass::bfloat16_t;
  using TypeAcc = float;

  Layout layout_A = make_layout(make_shape(M, K), make_stride(K, Int<1>{}));
  Layout layout_B = make_layout(make_shape(N, K), make_stride(K, Int<1>{}));
  Layout layout_D = make_layout(make_shape(M, N), make_stride(N, Int<1>{}));
  Tensor mA = make_tensor(make_gmem_ptr(dA), layout_A);
  Tensor mB = make_tensor(make_gmem_ptr(dB), layout_B);
  Tensor mD = make_tensor(make_gmem_ptr(dD), layout_D);

  TiledMMA tiled_mma = make_tiled_mma(
      SM100_MMA_F16BF16_SS<TypeA, TypeB, TypeAcc, TILE_M, TILE_N, UMMA::Major::K, UMMA::Major::K>{});
  auto bM = tile_size<0>(tiled_mma);
  auto bN = tile_size<1>(tiled_mma);
  auto bK = tile_size<2>(tiled_mma) * Int<4>{};
  auto mma_tiler = make_shape(bM, bN, bK);

  auto mma_shape_A = partition_shape_A(tiled_mma, make_shape(size<0>(mma_tiler), size<2>(mma_tiler)));
  auto mma_shape_B = partition_shape_B(tiled_mma, make_shape(size<1>(mma_tiler), size<2>(mma_tiler)));
  auto sA_layout = UMMA::tile_to_mma_shape(UMMA::Layout_K_SW128_Atom<TypeA>{}, append(mma_shape_A, Int<STAGES>{}));
  auto sB_layout = UMMA::tile_to_mma_shape(UMMA::Layout_K_SW128_Atom<TypeB>{}, append(mma_shape_B, Int<STAGES>{}));
  using ASmemLayout = decltype(sA_layout);
  using BSmemLayout = decltype(sB_layout);
  using Storage = ClcGemmSharedStorage<TypeA, TypeB, ASmemLayout, BSmemLayout>;

  Copy_Atom tma_A = make_tma_atom(SM90_TMA_LOAD{}, mA, sA_layout(_, _, _, Int<0>{}), select<0, 2>(mma_tiler));
  Copy_Atom tma_B = make_tma_atom(SM90_TMA_LOAD{}, mB, sB_layout(_, _, _, Int<0>{}), select<1, 2>(mma_tiler));
  Tensor mA_tma = tma_A.get_tma_tensor(shape(mA));
  Tensor mB_tma = tma_B.get_tma_tensor(shape(mB));

  int tiles_m = M / TILE_M;
  int tiles_n = N / TILE_N;
  int total_tiles = tiles_m * tiles_n;
  int default_k_tiles = K / TILE_K;
  size_t smem_bytes = sizeof(Storage);

  auto* kptr = &gemm_bf16_sched_kernel<MODE, Storage, decltype(mA_tma), decltype(mB_tma), decltype(mD),
                                      decltype(mma_tiler), decltype(tiled_mma),
                                      decltype(tma_A), decltype(tma_B)>;
  CUDA_CHECK(cudaFuncSetAttribute(kptr, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem_bytes)));

  if constexpr (MODE == SCHED_ATOMIC_QUEUE) {
    CUDA_CHECK(cudaMemsetAsync(d_atomic_ctr, 0, sizeof(uint32_t), stream));
  }

  int grid_x = total_tiles;
  if constexpr (MODE == SCHED_STATIC_PERSISTENT || MODE == SCHED_ATOMIC_QUEUE) {
    grid_x = std::min(NUM_SMS, total_tiles);
  }

  if constexpr (MODE == SCHED_CLC_2CTA) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(grid_x, 1, 1);
    cfg.blockDim = dim3(160, 1, 1);
    cfg.dynamicSmemBytes = smem_bytes;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim = {2, 1, 1};
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    return cudaLaunchKernelEx(&cfg, kptr, mA_tma, mB_tma, mD, mma_tiler, tiled_mma,
                              tiles_m, tiles_n, default_k_tiles, d_ragged_k,
                              d_atomic_ctr, tma_A, tma_B);
  } else {
    kptr<<<dim3(grid_x, 1, 1), dim3(160, 1, 1), smem_bytes, stream>>>(
        mA_tma, mB_tma, mD, mma_tiler, tiled_mma,
        tiles_m, tiles_n, default_k_tiles, d_ragged_k,
        d_atomic_ctr, tma_A, tma_B);
    return cudaGetLastError();
  }
}

cudaError_t launch_stream_k_gemm(
    cutlass::bfloat16_t const* dA,
    cutlass::bfloat16_t const* dB,
    cutlass::bfloat16_t* dD,
    float* d_sk_ws,
    uint32_t* d_sk_locks,
    int M, int N, int K,
    cudaStream_t stream) {
  using TypeA = cutlass::bfloat16_t;
  using TypeB = cutlass::bfloat16_t;
  using TypeAcc = float;

  Layout layout_A = make_layout(make_shape(M, K), make_stride(K, Int<1>{}));
  Layout layout_B = make_layout(make_shape(N, K), make_stride(K, Int<1>{}));
  Layout layout_D = make_layout(make_shape(M, N), make_stride(N, Int<1>{}));
  Tensor mA = make_tensor(make_gmem_ptr(dA), layout_A);
  Tensor mB = make_tensor(make_gmem_ptr(dB), layout_B);
  Tensor mD = make_tensor(make_gmem_ptr(dD), layout_D);

  TiledMMA tiled_mma = make_tiled_mma(
      SM100_MMA_F16BF16_SS<TypeA, TypeB, TypeAcc, TILE_M, TILE_N, UMMA::Major::K, UMMA::Major::K>{});
  auto bM = tile_size<0>(tiled_mma);
  auto bN = tile_size<1>(tiled_mma);
  auto bK = tile_size<2>(tiled_mma) * Int<4>{};
  auto mma_tiler = make_shape(bM, bN, bK);

  auto mma_shape_A = partition_shape_A(tiled_mma, make_shape(size<0>(mma_tiler), size<2>(mma_tiler)));
  auto mma_shape_B = partition_shape_B(tiled_mma, make_shape(size<1>(mma_tiler), size<2>(mma_tiler)));
  auto sA_layout = UMMA::tile_to_mma_shape(UMMA::Layout_K_SW128_Atom<TypeA>{}, append(mma_shape_A, Int<STAGES>{}));
  auto sB_layout = UMMA::tile_to_mma_shape(UMMA::Layout_K_SW128_Atom<TypeB>{}, append(mma_shape_B, Int<STAGES>{}));
  using ASmemLayout = decltype(sA_layout);
  using BSmemLayout = decltype(sB_layout);
  using Storage = ClcGemmSharedStorage<TypeA, TypeB, ASmemLayout, BSmemLayout>;

  Copy_Atom tma_A = make_tma_atom(SM90_TMA_LOAD{}, mA, sA_layout(_, _, _, Int<0>{}), select<0, 2>(mma_tiler));
  Copy_Atom tma_B = make_tma_atom(SM90_TMA_LOAD{}, mB, sB_layout(_, _, _, Int<0>{}), select<1, 2>(mma_tiler));
  Tensor mA_tma = tma_A.get_tma_tensor(shape(mA));
  Tensor mB_tma = tma_B.get_tma_tensor(shape(mB));

  int tiles_m = M / TILE_M;
  int tiles_n = N / TILE_N;
  int rem_tiles = (tiles_m * tiles_n) % NUM_SMS;
  if (rem_tiles > 0) {
    CUDA_CHECK(cudaMemsetAsync(d_sk_locks, 0, rem_tiles * sizeof(uint32_t), stream));
  }

  size_t smem_bytes = sizeof(Storage);
  auto* kptr = &gemm_bf16_stream_k_kernel<Storage, decltype(mA_tma), decltype(mB_tma), decltype(mD),
                                         decltype(mma_tiler), decltype(tiled_mma),
                                         decltype(tma_A), decltype(tma_B)>;
  CUDA_CHECK(cudaFuncSetAttribute(kptr, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem_bytes)));
  kptr<<<dim3(NUM_SMS, 1, 1), dim3(160, 1, 1), smem_bytes, stream>>>(
      mA_tma, mB_tma, mD, d_sk_ws, d_sk_locks, mma_tiler, tiled_mma, tiles_m, tiles_n, K / TILE_K, tma_A, tma_B);
  return cudaGetLastError();
}

template <typename Fn>
BenchStats time_fn(Fn&& fn, double flops, cudaStream_t stream, int warmup = 15, int iters = 60) {
  for (int i = 0; i < warmup; ++i) fn();
  CUDA_CHECK(cudaStreamSynchronize(stream));

  std::vector<float> times_us(iters);
  cudaEvent_t ev0, ev1;
  CUDA_CHECK(cudaEventCreate(&ev0));
  CUDA_CHECK(cudaEventCreate(&ev1));
  for (int i = 0; i < iters; ++i) {
    CUDA_CHECK(cudaEventRecord(ev0, stream));
    fn();
    CUDA_CHECK(cudaEventRecord(ev1, stream));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    times_us[i] = ms * 1000.0f;
  }
  CUDA_CHECK(cudaEventDestroy(ev0));
  CUDA_CHECK(cudaEventDestroy(ev1));

  std::sort(times_us.begin(), times_us.end());
  double med = times_us[iters / 2];
  double p99 = times_us[std::min(iters - 1, int(0.99 * iters))];
  double tflops = (flops / (med * 1e-6)) / 1e12;
  return {med, p99, tflops};
}

int main() {
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  printf("=== Chapter 16 Experiment 1: Tile Schedulers & CLC on %s (SM %d.%d, %d SMs) ===\n",
         prop.name, prop.major, prop.minor, prop.multiProcessorCount);

  // Max dimensions across all sweeps: M=8192, N=8192, K=8192
  const int MAX_M = 8192, MAX_N = 4096, MAX_K = 8192;
  size_t elemA = size_t(MAX_M) * MAX_K;
  size_t elemB = size_t(MAX_N) * MAX_K;
  size_t elemD = size_t(MAX_M) * MAX_N;

  cutlass::bfloat16_t *dA = nullptr, *dB = nullptr, *dD = nullptr, *dRef = nullptr;
  CUDA_CHECK(cudaMalloc(&dA, elemA * sizeof(cutlass::bfloat16_t)));
  CUDA_CHECK(cudaMalloc(&dB, elemB * sizeof(cutlass::bfloat16_t)));
  CUDA_CHECK(cudaMalloc(&dD, elemD * sizeof(cutlass::bfloat16_t)));
  CUDA_CHECK(cudaMalloc(&dRef, elemD * sizeof(cutlass::bfloat16_t)));

  // Deterministic pseudo-random BF16 initialization in [-0.5, 0.5]
  std::vector<uint16_t> hA(elemA), hB(elemB);
  for (size_t i = 0; i < elemA; ++i) {
    float v = ((int((i * 1315423911ULL) & 0xFF) - 128) / 256.0f);
    __nv_bfloat16 bf = __float2bfloat16(v);
    hA[i] = *reinterpret_cast<uint16_t*>(&bf);
  }
  for (size_t i = 0; i < elemB; ++i) {
    float v = ((int((i * 2654435761ULL) & 0xFF) - 128) / 256.0f);
    __nv_bfloat16 bf = __float2bfloat16(v);
    hB[i] = *reinterpret_cast<uint16_t*>(&bf);
  }
  CUDA_CHECK(cudaMemcpy(dA, hA.data(), elemA * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dB, hB.data(), elemB * 2, cudaMemcpyHostToDevice));

  uint32_t *d_atomic_ctr = nullptr, *d_sk_locks = nullptr;
  float *d_sk_ws = nullptr;
  CUDA_CHECK(cudaMalloc(&d_atomic_ctr, 16 * sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&d_sk_locks, NUM_SMS * sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&d_sk_ws, size_t(NUM_SMS) * TILE_M * TILE_N * sizeof(float)));

  cublasHandle_t cublas;
  cublasCreate(&cublas);

  // Verify numerical accuracy on T=160 (M=2560, N=2048, K=8192) against cuBLAS
  {
    int M = 2560, N = 2048, K = 8192;
    float alpha = 1.0f, beta = 0.0f;
    // Row-major D[M,N] = A[M,K] * B[N,K]^T -> col-major D^T[N,M] = B^T[K,N]^T * A^T[K,M]
    cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                 N, M, K, &alpha,
                 dB, CUDA_R_16BF, K,
                 dA, CUDA_R_16BF, K,
                 &beta, dRef, CUDA_R_16BF, N,
                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> hRef(size_t(M) * N), hOut(size_t(M) * N);
    CUDA_CHECK(cudaMemcpy(hRef.data(), dRef, size_t(M) * N * 2, cudaMemcpyDeviceToHost));

    auto verify = [&](const char* name, auto launcher) {
      CUDA_CHECK(cudaMemset(dD, 0, size_t(M) * N * 2));
      CUDA_CHECK(launcher());
      CUDA_CHECK(cudaDeviceSynchronize());
      CUDA_CHECK(cudaMemcpy(hOut.data(), dD, size_t(M) * N * 2, cudaMemcpyDeviceToHost));
      double max_err = 0.0;
      for (size_t i = 0; i < hRef.size(); ++i) {
        double d = std::abs(double(__bfloat162float(hOut[i])) - double(__bfloat162float(hRef[i])));
        if (d > max_err) max_err = d;
      }
      printf("  [Verify M=%d,N=%d,K=%d] %-20s max_abs_err = %.5f %s\n",
             M, N, K, name, max_err, (max_err < 0.05) ? "PASS" : "FAIL");
      if (max_err >= 0.05) std::exit(2);
    };

    verify("Non-Persistent", [&]() { return launch_sched_gemm<SCHED_NON_PERSISTENT>(dA, dB, dD, M, N, K, nullptr, d_atomic_ctr, 0); });
    verify("Static-Persistent", [&]() { return launch_sched_gemm<SCHED_STATIC_PERSISTENT>(dA, dB, dD, M, N, K, nullptr, d_atomic_ctr, 0); });
    verify("Atomic-Queue", [&]() { return launch_sched_gemm<SCHED_ATOMIC_QUEUE>(dA, dB, dD, M, N, K, nullptr, d_atomic_ctr, 0); });
    verify("CLC-1CTA", [&]() { return launch_sched_gemm<SCHED_CLC_1CTA>(dA, dB, dD, M, N, K, nullptr, d_atomic_ctr, 0); });
    verify("CLC-2x1-Cluster", [&]() { return launch_sched_gemm<SCHED_CLC_2CTA>(dA, dB, dD, M, N, K, nullptr, d_atomic_ctr, 0); });
    verify("Stream-K-TwoPhase", [&]() { return launch_stream_k_gemm(dA, dB, dD, d_sk_ws, d_sk_locks, M, N, K, 0); });
    // Determinism check on Stream-K: two runs must be 0-byte bit-identical!
    std::vector<uint16_t> run1(size_t(M) * N), run2(size_t(M) * N);
    CUDA_CHECK(launch_stream_k_gemm(dA, dB, dD, d_sk_ws, d_sk_locks, M, N, K, 0));
    CUDA_CHECK(cudaMemcpy(run1.data(), dD, run1.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(launch_stream_k_gemm(dA, dB, dD, d_sk_ws, d_sk_locks, M, N, K, 0));
    CUDA_CHECK(cudaMemcpy(run2.data(), dD, run2.size() * 2, cudaMemcpyDeviceToHost));
    size_t diff_words = 0;
    for (size_t i = 0; i < run1.size(); ++i) if (run1[i] != run2[i]) diff_words++;
    printf("  [Verify Determinism] Stream-K bit-exact check across repeats: diff_words = %zu (%s)\n",
           diff_words, diff_words == 0 ? "PASS" : "FAIL");
    if (diff_words != 0) std::exit(2);
  }

  // =========================================================================
  // Part A: Wave Quantization Sweep (T in {148, 160, 296, 308}, K = 8192)
  //   148 tiles = 37 x 4  (M=4736, N=1024)
  //   160 tiles = 20 x 8  (M=2560, N=2048)  [Worked Example 1!]
  //   296 tiles = 37 x 8  (M=4736, N=2048)
  //   308 tiles = 28 x 11 -> use 44 x 7 -> N multiple of 256: 44*128=5632, 7*256=1792 -> 44x7 = 308 (even grid_x=308 for 2-CTA!)
  // =========================================================================
  printf("\n--- Part A: Homogeneous Wave-Quantization Sweep (128x256x64 BF16 tiles, K=8192) ---\n");
  printf("%-7s %-14s %-18s | %9s %9s %9s\n", "Tiles", "Shape(MxNxK)", "Scheduler", "Med(us)", "p99(us)", "TFLOP/s");
  struct ShapeCase { int tiles; int M; int N; int K; };
  std::vector<ShapeCase> casesA = {
    {148, 37 * 128, 4 * 256, 8192},
    {160, 20 * 128, 8 * 256, 8192},
    {296, 37 * 128, 8 * 256, 8192},
    {308, 44 * 128, 7 * 256, 8192},
  };
  for (auto c : casesA) {
    double flops = 2.0 * double(c.M) * double(c.N) * double(c.K);
    char shape_str[32];
    snprintf(shape_str, sizeof(shape_str), "%dx%dx%d", c.M, c.N, c.K);

    auto b_np = time_fn([&]() { launch_sched_gemm<SCHED_NON_PERSISTENT>(dA, dB, dD, c.M, c.N, c.K, nullptr, d_atomic_ctr, 0); }, flops, 0);
    auto b_sp = time_fn([&]() { launch_sched_gemm<SCHED_STATIC_PERSISTENT>(dA, dB, dD, c.M, c.N, c.K, nullptr, d_atomic_ctr, 0); }, flops, 0);
    auto b_aq = time_fn([&]() { launch_sched_gemm<SCHED_ATOMIC_QUEUE>(dA, dB, dD, c.M, c.N, c.K, nullptr, d_atomic_ctr, 0); }, flops, 0);
    auto b_c1 = time_fn([&]() { launch_sched_gemm<SCHED_CLC_1CTA>(dA, dB, dD, c.M, c.N, c.K, nullptr, d_atomic_ctr, 0); }, flops, 0);
    auto b_c2 = time_fn([&]() { launch_sched_gemm<SCHED_CLC_2CTA>(dA, dB, dD, c.M, c.N, c.K, nullptr, d_atomic_ctr, 0); }, flops, 0);
    auto b_sk = time_fn([&]() { launch_stream_k_gemm(dA, dB, dD, d_sk_ws, d_sk_locks, c.M, c.N, c.K, 0); }, flops, 0);
    auto b_cb = time_fn([&]() {
      float alpha = 1.0f, beta = 0.0f;
      cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, c.N, c.M, c.K, &alpha,
                   dB, CUDA_R_16BF, c.K, dA, CUDA_R_16BF, c.K, &beta, dD, CUDA_R_16BF, c.N,
                   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    }, flops, 0);

    printf("%-7d %-14s %-18s | %9.2f %9.2f %9.1f\n", c.tiles, shape_str, "Non-Persistent", b_np.median_us, b_np.p99_us, b_np.tflops);
    printf("%-7d %-14s %-18s | %9.2f %9.2f %9.1f\n", c.tiles, shape_str, "Static-Persistent", b_sp.median_us, b_sp.p99_us, b_sp.tflops);
    printf("%-7d %-14s %-18s | %9.2f %9.2f %9.1f\n", c.tiles, shape_str, "Atomic-Queue", b_aq.median_us, b_aq.p99_us, b_aq.tflops);
    printf("%-7d %-14s %-18s | %9.2f %9.2f %9.1f\n", c.tiles, shape_str, "CLC-1CTA", b_c1.median_us, b_c1.p99_us, b_c1.tflops);
    printf("%-7d %-14s %-18s | %9.2f %9.2f %9.1f\n", c.tiles, shape_str, "CLC-2x1-Cluster", b_c2.median_us, b_c2.p99_us, b_c2.tflops);
    printf("%-7d %-14s %-18s | %9.2f %9.2f %9.1f\n", c.tiles, shape_str, "Stream-K-TwoPhase", b_sk.median_us, b_sk.p99_us, b_sk.tflops);
    printf("%-7d %-14s %-18s | %9.2f %9.2f %9.1f\n", c.tiles, shape_str, "cuBLAS-Ref", b_cb.median_us, b_cb.p99_us, b_cb.tflops);
  }

  // =========================================================================
  // Part B: Ragged-K Skew Across 512 Output Tiles (32 x 16 -> M=4096, N=4096)
  //   Concentrate heavy K=8192 tiles onto residue classes mod 148 so Static Persistent suffers skew
  //   (mirroring skewed MoE / variable-length attention buckets), while CLC dynamically steals!
  // =========================================================================
  printf("\n--- Part B: Ragged-K Skew (512 tiles of 128x256, K_i in [256, 8192]) ---\n");
  {
    int M = 4096, N = 4096, K_max = 8192;
    int total_tiles = (M / TILE_M) * (N / TILE_N);  // 32 * 16 = 512
    std::vector<int> h_ktiles(total_tiles);
    double ragged_flops = 0.0;
    for (int t = 0; t < total_tiles; ++t) {
      // Heavy cluster on first 36 CTA slots mod 148 (K=8192 -> 128 k_tiles), light elsewhere (256..1536 -> 4..24 k_tiles)
      int kt = ((t % NUM_SMS) < 36) ? 128 : (4 + 4 * ((t * 7) % 6));
      h_ktiles[t] = kt;
      ragged_flops += 2.0 * double(TILE_M) * double(TILE_N) * double(kt * TILE_K);
    }
    int* d_ktiles = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ktiles, total_tiles * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_ktiles, h_ktiles.data(), total_tiles * sizeof(int), cudaMemcpyHostToDevice));

    auto r_np = time_fn([&]() { launch_sched_gemm<SCHED_NON_PERSISTENT>(dA, dB, dD, M, N, K_max, d_ktiles, d_atomic_ctr, 0); }, ragged_flops, 0);
    auto r_sp = time_fn([&]() { launch_sched_gemm<SCHED_STATIC_PERSISTENT>(dA, dB, dD, M, N, K_max, d_ktiles, d_atomic_ctr, 0); }, ragged_flops, 0);
    auto r_aq = time_fn([&]() { launch_sched_gemm<SCHED_ATOMIC_QUEUE>(dA, dB, dD, M, N, K_max, d_ktiles, d_atomic_ctr, 0); }, ragged_flops, 0);
    auto r_c1 = time_fn([&]() { launch_sched_gemm<SCHED_CLC_1CTA>(dA, dB, dD, M, N, K_max, d_ktiles, d_atomic_ctr, 0); }, ragged_flops, 0);
    auto r_c2 = time_fn([&]() { launch_sched_gemm<SCHED_CLC_2CTA>(dA, dB, dD, M, N, K_max, d_ktiles, d_atomic_ctr, 0); }, ragged_flops, 0);

    printf("  Ragged-K total work = %.2f GFLOP across 512 tiles:\n", ragged_flops / 1e9);
    printf("    Non-Persistent    : med = %8.2f us | p99 = %8.2f us | %7.1f TFLOP/s\n", r_np.median_us, r_np.p99_us, r_np.tflops);
    printf("    Static-Persistent : med = %8.2f us | p99 = %8.2f us | %7.1f TFLOP/s\n", r_sp.median_us, r_sp.p99_us, r_sp.tflops);
    printf("    Atomic-Queue      : med = %8.2f us | p99 = %8.2f us | %7.1f TFLOP/s\n", r_aq.median_us, r_aq.p99_us, r_aq.tflops);
    printf("    CLC-1CTA          : med = %8.2f us | p99 = %8.2f us | %7.1f TFLOP/s (%.2fx vs Static)\n",
           r_c1.median_us, r_c1.p99_us, r_c1.tflops, r_sp.median_us / r_c1.median_us);
    printf("    CLC-2x1-Cluster   : med = %8.2f us | p99 = %8.2f us | %7.1f TFLOP/s (%.2fx vs Static)\n",
           r_c2.median_us, r_c2.p99_us, r_c2.tflops, r_sp.median_us / r_c2.median_us);
    CUDA_CHECK(cudaFree(d_ktiles));
  }

  // =========================================================================
  // Part C: Multi-Stream SM Contention (28 SMs busy) & Mid-GEMM Preemption Turnaround
  //   T = 592 tiles = 37 x 16 (M=4736, N=4096, K=8192 = 4.00 full waves on 148 SMs!)
  // =========================================================================
  printf("\n--- Part C: Busy-SM Contention (28 of 148 SMs held by high-priority stream, T=592 tiles, M=4736,N=4096,K=8192) ---\n");
  {
    int M = 4736, N = 4096, K = 8192;
    double flops = 2.0 * double(M) * double(N) * double(K);
    int low_prio = 0, high_prio = 0;
    CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&low_prio, &high_prio));
    cudaStream_t s_low, s_high;
    CUDA_CHECK(cudaStreamCreateWithPriority(&s_low, cudaStreamNonBlocking, low_prio));
    CUDA_CHECK(cudaStreamCreateWithPriority(&s_high, cudaStreamNonBlocking, high_prio));

    size_t blocker_smem = 160 * 1024;  // 160 KiB -> forces max 1 CTA/SM so 28 CTAs occupy exactly 28 SMs
    CUDA_CHECK(cudaFuncSetAttribute(sm_blocker_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(blocker_smem)));
    uint64_t *d_flag = nullptr, *d_ts = nullptr;
    CUDA_CHECK(cudaMalloc(&d_flag, sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_ts, sizeof(uint64_t)));

    // First measure baseline isolated latency of T=592
    auto base_sp = time_fn([&]() { launch_sched_gemm<SCHED_STATIC_PERSISTENT>(dA, dB, dD, M, N, K, nullptr, d_atomic_ctr, s_low); }, flops, s_low);
    auto base_c1 = time_fn([&]() { launch_sched_gemm<SCHED_CLC_1CTA>(dA, dB, dD, M, N, K, nullptr, d_atomic_ctr, s_low); }, flops, s_low);

    // Hold 28 SMs busy for ~50% of isolated runtime (~half the 4 waves = ~2 tile durations)
    uint64_t hold_ns = static_cast<uint64_t>(base_c1.median_us * 0.55 * 1000.0);

    auto measure_under_contention = [&](const char* label, auto gemm_launcher) {
      std::vector<float> us_vec(40);
      cudaEvent_t e0, e1;
      CUDA_CHECK(cudaEventCreate(&e0));
      CUDA_CHECK(cudaEventCreate(&e1));
      for (int it = -8; it < 40; ++it) {
        CUDA_CHECK(cudaMemsetAsync(d_flag, 0, sizeof(uint64_t), s_high));
        sm_blocker_kernel<<<28, 160, blocker_smem, s_high>>>(hold_ns, d_flag, d_ts);
        CUDA_CHECK(cudaEventRecord(e0, s_low));
        gemm_launcher(s_low);
        CUDA_CHECK(cudaEventRecord(e1, s_low));
        CUDA_CHECK(cudaStreamSynchronize(s_high));
        CUDA_CHECK(cudaEventSynchronize(e1));
        if (it >= 0) {
          float ms = 0.0f;
          CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
          us_vec[it] = ms * 1000.0f;
        }
      }
      CUDA_CHECK(cudaEventDestroy(e0));
      CUDA_CHECK(cudaEventDestroy(e1));
      std::sort(us_vec.begin(), us_vec.end());
      double med = us_vec[20], p99 = us_vec[39];
      printf("  %-20s (28 SMs busy for %.1f us): med = %8.2f us | p99 = %8.2f us | %7.1f TFLOP/s\n",
             label, hold_ns / 1000.0, med, p99, (flops / (med * 1e-6)) / 1e12);
    };

    printf("  Isolated T=592 baseline: Static-Persistent = %.2f us (%.1f TFLOP/s), CLC-1CTA = %.2f us (%.1f TFLOP/s)\n",
           base_sp.median_us, base_sp.tflops, base_c1.median_us, base_c1.tflops);
    measure_under_contention("Non-Persistent", [&](cudaStream_t s) { launch_sched_gemm<SCHED_NON_PERSISTENT>(dA, dB, dD, M, N, K, nullptr, d_atomic_ctr, s); });
    measure_under_contention("Static-Persistent", [&](cudaStream_t s) { launch_sched_gemm<SCHED_STATIC_PERSISTENT>(dA, dB, dD, M, N, K, nullptr, d_atomic_ctr, s); });
    measure_under_contention("Atomic-Queue", [&](cudaStream_t s) { launch_sched_gemm<SCHED_ATOMIC_QUEUE>(dA, dB, dD, M, N, K, nullptr, d_atomic_ctr, s); });
    measure_under_contention("CLC-1CTA", [&](cudaStream_t s) { launch_sched_gemm<SCHED_CLC_1CTA>(dA, dB, dD, M, N, K, nullptr, d_atomic_ctr, s); });
    measure_under_contention("CLC-2x1-Cluster", [&](cudaStream_t s) { launch_sched_gemm<SCHED_CLC_2CTA>(dA, dB, dD, M, N, K, nullptr, d_atomic_ctr, s); });

    // Mid-GEMM High-Priority Stream Preemption Turnaround:
    // Launch 8 back-to-back T=592 GEMMs on s_low, then submit a tiny urgent 28-CTA kernel on s_high and measure
    // s_high start-to-finish turnaround under Static-Persistent vs CLC-1CTA!
    auto measure_preemption_turnaround = [&](const char* label, auto gemm_launcher) {
      std::vector<float> turn_us(30);
      cudaEvent_t h0, h1;
      CUDA_CHECK(cudaEventCreate(&h0));
      CUDA_CHECK(cudaEventCreate(&h1));
      for (int it = -5; it < 30; ++it) {
        CUDA_CHECK(cudaDeviceSynchronize());
        for (int b = 0; b < 6; ++b) {
          gemm_launcher(s_low);
        }
        CUDA_CHECK(cudaEventRecord(h0, s_high));
        sm_blocker_kernel<<<28, 160, blocker_smem, s_high>>>(5000ULL, nullptr, nullptr);
        CUDA_CHECK(cudaEventRecord(h1, s_high));
        CUDA_CHECK(cudaEventSynchronize(h1));
        CUDA_CHECK(cudaStreamSynchronize(s_low));
        if (it >= 0) {
          float ms = 0.0f;
          CUDA_CHECK(cudaEventElapsedTime(&ms, h0, h1));
          turn_us[it] = ms * 1000.0f;
        }
      }
      CUDA_CHECK(cudaEventDestroy(h0));
      CUDA_CHECK(cudaEventDestroy(h1));
      std::sort(turn_us.begin(), turn_us.end());
      printf("  [High-Priority Stream Turnaround] %-20s: med = %8.2f us | p99 = %8.2f us\n",
             label, turn_us[15], turn_us[29]);
    };
    measure_preemption_turnaround("Static-Persistent", [&](cudaStream_t s) { launch_sched_gemm<SCHED_STATIC_PERSISTENT>(dA, dB, dD, M, N, K, nullptr, d_atomic_ctr, s); });
    measure_preemption_turnaround("Atomic-Queue", [&](cudaStream_t s) { launch_sched_gemm<SCHED_ATOMIC_QUEUE>(dA, dB, dD, M, N, K, nullptr, d_atomic_ctr, s); });
    measure_preemption_turnaround("CLC-1CTA", [&](cudaStream_t s) { launch_sched_gemm<SCHED_CLC_1CTA>(dA, dB, dD, M, N, K, nullptr, d_atomic_ctr, s); });

    CUDA_CHECK(cudaFree(d_flag));
    CUDA_CHECK(cudaFree(d_ts));
    CUDA_CHECK(cudaStreamDestroy(s_low));
    CUDA_CHECK(cudaStreamDestroy(s_high));
  }

  cublasDestroy(cublas);
  CUDA_CHECK(cudaFree(d_sk_ws));
  CUDA_CHECK(cudaFree(d_sk_locks));
  CUDA_CHECK(cudaFree(d_atomic_ctr));
  CUDA_CHECK(cudaFree(dRef));
  CUDA_CHECK(cudaFree(dD));
  CUDA_CHECK(cudaFree(dB));
  CUDA_CHECK(cudaFree(dA));
  printf("EXP1_CUDA_SUCCESS\n");
  return 0;
}

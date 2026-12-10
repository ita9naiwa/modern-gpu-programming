// ch08_tcgen05_gemm_b300.cu -- chapter 8's own tcgen05/TMEM GEMM kernel, completed and run on Blackwell B300 (sm_103a).
// Official base: CUTLASS v4.6.1 (commit e05f953a5b3d38adc240df2ff928e0421c2abba3),
//   examples/cute/tutorial/blackwell/02_mma_tma_sm100.cu (https://github.com/NVIDIA/cutlass/blob/v4.6.1/examples/cute/tutorial/blackwell/02_mma_tma_sm100.cu)
//   reproduced and changed for this book: debug prints removed, step numbers of chapter 8 section 4 added,
//   own main() with an exact reference check, timing, and three variants that show the chapter's bugs.
// Verified on B300 (compute capability 10.3, sm_103a), driver 580.178.04, nvcc 13.4.92: build line and logs in
//   the B300 run record of the chapter (section "ch08 own tcgen05 kernel: executed on B300").
//
// Build:  nvcc -O2 -std=c++17 --expt-relaxed-constexpr -DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK \
//              -gencode arch=compute_103a,code=sm_103a -I$CUTLASS/include -I$CUTLASS/tools/util/include \
//              ch08_tcgen05_gemm_b300.cu -o ch08_tcgen05_gemm -lcuda
// Run:    ./ch08_tcgen05_gemm [mode] [M N K]     mode: 0 ok (default)  1 accumulate bug  2 epilogue warp 2..5 fixed  3 epilogue warp 2..5 bug
//         (M multiple of 128, N multiple of 256, K multiple of 64). Exit code 0 = PASS (mode 1 and 3: exit 0 means the bug was reproduced).
//
// Roles inside one CTA (128 threads, modes 0/1; 192 threads, modes 2/3), mapped to chapter 8 section 4:
//   (1) TMEM allocate:  warp 0 (all 32 lanes)  tcgen05.alloc  (cute::TMEM::Allocator1Sm)
//   (2) TMA load of the A and B tiles with an mbarrier (transaction bytes) -- one elected thread of warp 0
//   (3) MMA issue:      one elected thread of warp 0, 4 x tcgen05.mma (K_inst = 16, BK = 64), accumulator in TMEM
//   (4) tcgen05.commit -> mma_barrier (cutlass::arch::umma_arrive), epilogue waits on it
//   (5) epilogue: tcgen05.ld 32x32b (TMEM -> registers), then store; then tcgen05.dealloc by warp 0
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <cmath>
#include <algorithm>
#include <cuda_runtime.h>

#include <cutlass/half.h>
#include <cutlass/util/print_error.hpp>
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

enum Mode { MODE_OK = 0, MODE_ACCUM_BUG = 1, MODE_EPI_FIXED = 2, MODE_EPI_BUG = 3 };

#if defined(CUTLASS_ARCH_MMA_SM100_SUPPORTED)

template <class TypeA, class TypeB, class ASmemLayout, class BSmemLayout>
struct SharedStorage {
  alignas(128) cute::ArrayEngine<TypeA, cute::cosize_v<ASmemLayout>> A;
  alignas(128) cute::ArrayEngine<TypeB, cute::cosize_v<BSmemLayout>> B;
  alignas(16) cute::uint64_t mma_barrier;   // tcgen05.commit arrives here (count = 1)
  alignas(16) cute::uint64_t tma_barrier;   // TMA completes its transaction bytes here
  alignas(16) cute::uint32_t tmem_base_ptr; // tcgen05.alloc writes the TMEM base address here
  CUTE_DEVICE constexpr auto tensor_sA() { return make_tensor(make_smem_ptr(A.begin()), ASmemLayout{}); }
  CUTE_DEVICE constexpr auto tensor_sB() { return make_tensor(make_smem_ptr(B.begin()), BSmemLayout{}); }
};

template <int MODE, class SharedStorage, class ATensor, class BTensor, class CTensor, class DTensor,
          class MmaTiler_MNK, class TiledMMA, class ClusterShape_MNK, class TmaAtomA, class TmaAtomB>
__global__ static void
gemm_device(ATensor mA, BTensor mB, CTensor mC, DTensor mD, MmaTiler_MNK mma_tiler, TiledMMA tiled_mma,
            ClusterShape_MNK cluster_shape, CUTE_GRID_CONSTANT TmaAtomA const tma_atom_A,
            CUTE_GRID_CONSTANT TmaAtomB const tma_atom_B)
{
  Layout cluster_layout_vmnk = tiled_divide(make_layout(cluster_shape), make_tile(typename TiledMMA::AtomThrID{}));
  auto mma_coord_vmnk = make_coord(blockIdx.x % size<0>(cluster_layout_vmnk), blockIdx.x / size<0>(cluster_layout_vmnk),
                                   blockIdx.y, _);
  auto mma_coord = select<1,2,3>(mma_coord_vmnk);
  Tensor gA = local_tile(mA, mma_tiler, mma_coord, Step<_1, X,_1>{});  // (MmaTile_M, MmaTile_K, Tiles_K)
  Tensor gB = local_tile(mB, mma_tiler, mma_coord, Step< X,_1,_1>{});  // (MmaTile_N, MmaTile_K, Tiles_K)
  Tensor gC = local_tile(mC, mma_tiler, mma_coord, Step<_1,_1, X>{});  // (MmaTile_M, MmaTile_N)
  Tensor gD = local_tile(mD, mma_tiler, mma_coord, Step<_1,_1, X>{});

  extern __shared__ char shared_memory[];
  SharedStorage& shared_storage = *reinterpret_cast<SharedStorage*>(shared_memory);
  Tensor tCsA = shared_storage.tensor_sA();
  Tensor tCsB = shared_storage.tensor_sB();

  auto mma_v = get<0>(mma_coord_vmnk);
  ThrMMA cta_mma = tiled_mma.get_slice(mma_v);
  Tensor tCgA = cta_mma.partition_A(gA);
  Tensor tCgB = cta_mma.partition_B(gB);
  Tensor tCgC = cta_mma.partition_C(gC);
  Tensor tCgD = cta_mma.partition_C(gD);
  Tensor tCrA = cta_mma.make_fragment_A(tCsA);   // SMEM descriptors (chapter 8 section 2: desc_a / desc_b)
  Tensor tCrB = cta_mma.make_fragment_B(tCsB);
  Tensor tCtAcc = cta_mma.make_fragment_C(tCgC); // accumulator lives in TMEM

  uint32_t elect_one_thr  = cute::elect_one_sync();
  uint32_t elect_one_warp = (threadIdx.x / 32 == 0);

  // (1) TMEM allocation by warp 0, then publish the address with __syncthreads()
  using TmemAllocator = cute::TMEM::Allocator1Sm;
  TmemAllocator tmem_allocator{};
  if (elect_one_warp) tmem_allocator.allocate(TmemAllocator::Sm100TmemCapacityColumns, &shared_storage.tmem_base_ptr);
  __syncthreads();
  tCtAcc.data() = shared_storage.tmem_base_ptr;

  auto [tAgA, tAsA] = tma_partition(tma_atom_A, Int<0>{}, Layout<_1>{}, group_modes<0,3>(tCsA), group_modes<0,3>(tCgA));
  auto [tBgB, tBsB] = tma_partition(tma_atom_B, Int<0>{}, Layout<_1>{}, group_modes<0,3>(tCsB), group_modes<0,3>(tCgB));
  int tma_transaction_bytes = sizeof(make_tensor_like(tAsA)) + sizeof(make_tensor_like(tBsB));  // A tile + B tile, in B

  if (elect_one_warp && elect_one_thr) {
    cute::initialize_barrier(shared_storage.mma_barrier, /* num_ctas */ 1);
    cute::initialize_barrier(shared_storage.tma_barrier, /* num_threads */ 1);
  }
  int mma_barrier_phase_bit = 0;
  int tma_barrier_phase_bit = 0;
  __syncthreads();

  // Mainloop over K tiles
  tiled_mma.accumulate_ = UMMA::ScaleOut::Zero;   // first MMA of the output tile overwrites TMEM
  for (int k_tile = 0; k_tile < size<3>(tCgA); ++k_tile) {
    if (MODE == MODE_ACCUM_BUG) tiled_mma.accumulate_ = UMMA::ScaleOut::Zero;  // chapter 8 practice 3 bug: "accumulate = (k != 0)" per K tile

    // (2) TMA load of the A and B tiles with transaction bytes on tma_barrier
    if (elect_one_warp && elect_one_thr) {
      cute::set_barrier_transaction_bytes(shared_storage.tma_barrier, tma_transaction_bytes);
      copy(tma_atom_A.with(shared_storage.tma_barrier), tAgA(_,k_tile), tAsA);
      copy(tma_atom_B.with(shared_storage.tma_barrier), tBgB(_,k_tile), tBsB);
    }
    cute::wait_barrier(shared_storage.tma_barrier, tma_barrier_phase_bit);
    tma_barrier_phase_bit ^= 1;

    // (3) MMA issue (CuTe elects one thread inside gemm), 4 x tcgen05.mma of K = 16
    if (elect_one_warp) {
      for (int k_block = 0; k_block < size<2>(tCrA); ++k_block) {
        gemm(tiled_mma, tCrA(_,_,k_block), tCrB(_,_,k_block), tCtAcc);
        tiled_mma.accumulate_ = UMMA::ScaleOut::One;
      }
      // (4) tcgen05.commit: when the MMAs above finish, hardware arrives on mma_barrier
      cutlass::arch::umma_arrive(&shared_storage.mma_barrier);
    }
    // the A/B SMEM may be reused (and TMEM read) only after the commit barrier completed
    if (MODE < MODE_EPI_FIXED || threadIdx.x >= 64) {
      cute::wait_barrier(shared_storage.mma_barrier, mma_barrier_phase_bit);
    } else {
      // modes 2/3: warps 0 and 1 are not epilogue warps, but warp 0 issues the next TMA: it must wait too
      if (elect_one_warp) cute::wait_barrier(shared_storage.mma_barrier, mma_barrier_phase_bit);
    }
    mma_barrier_phase_bit ^= 1;
    __syncwarp();
  }

  // (5) Epilogue
  if (MODE < MODE_EPI_FIXED) {
    // all 4 warps of the warpgroup: warp w reads TMEM lanes 32*(w%4)..+31 (CuTe's tcgen05.ld 32x32b)
    TiledCopy tiled_t2r_copy = make_tmem_copy(SM100_TMEM_LOAD_32dp32b1x{}, tCtAcc);
    ThrCopy   thr_t2r_copy   = tiled_t2r_copy.get_slice(threadIdx.x);
    Tensor tDtAcc = thr_t2r_copy.partition_S(tCtAcc);
    Tensor tDgD   = thr_t2r_copy.partition_D(tCgD);
    Tensor tDrAcc = make_tensor<float>(shape(tDgD));
    copy(tiled_t2r_copy, tDtAcc, tDrAcc);   // TMEM -> registers
    copy(tDrAcc, tDgD);                     // registers -> GMEM (alpha = 1, beta = 0)
  } else {
    // chapter 8 practice 2: raw tcgen05.ld by warps 2..5 of a 192-thread CTA (warp 0 = TMA+MMA, warp 1 idle, 2..5 = epilogue)
    int warp_id = threadIdx.x / 32, lane_id = threadIdx.x % 32;
    if (warp_id >= 2 && warp_id <= 5) {
      asm volatile("tcgen05.fence::after_thread_sync;");
      int w = (MODE == MODE_EPI_BUG) ? (warp_id - 4)   // <- the copied line from the old 4..7 layout
                                      : (warp_id % 4);  // <- fix: quadrant = warp id % 4
      uint32_t tmem_d = shared_storage.tmem_base_ptr;
      int tile_m = get<0>(mma_coord), tile_n = get<1>(mma_coord);
      for (int col = 0; col < 256; col += 8) {
        uint32_t r[8];
        uint32_t taddr = tmem_d + ((32u * w) << 16) + col;
        asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                     : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]) : "r"(taddr));
        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
        int row = 32 * w + lane_id;                    // row inside the 128-row tile
        if (row >= 0 && row < 128) {                   // the book's store_row_chunk has no guard; the guard keeps the demo from corrupting memory
          for (int i = 0; i < 8; ++i) mD(tile_m * 128 + row, tile_n * 256 + col + i) = __uint_as_float(r[i]);
        }
      }
    }
  }
  asm volatile("tcgen05.fence::before_thread_sync;");
  __syncthreads();
  if (elect_one_warp) {
    tmem_allocator.release_allocation_lock();
    tmem_allocator.free(shared_storage.tmem_base_ptr, TmemAllocator::Sm100TmemCapacityColumns);   // (5) dealloc, same warp as alloc
  }
}

template <int MODE>
cudaError_t launch_gemm(cutlass::half_t const* dA, cutlass::half_t const* dB, float const* dC, float* dD, int M, int N, int K)
{
  using TypeA = cutlass::half_t; using TypeB = cutlass::half_t; using TypeC = float;
  Layout layout_A = make_layout(make_shape(M, K), make_stride(K, Int<1>{}));
  Layout layout_B = make_layout(make_shape(N, K), make_stride(K, Int<1>{}));
  Layout layout_C = make_layout(make_shape(M, N), make_stride(N, Int<1>{}));
  Tensor mA = make_tensor(make_gmem_ptr(dA), layout_A);
  Tensor mB = make_tensor(make_gmem_ptr(dB), layout_B);
  Tensor mC = make_tensor(make_gmem_ptr(dC), layout_C);
  Tensor mD = make_tensor(make_gmem_ptr(dD), layout_C);

  TiledMMA tiled_mma = make_tiled_mma(SM100_MMA_F16BF16_SS<TypeA, TypeB, TypeC, 128, 256, UMMA::Major::K, UMMA::Major::K>{});
  auto bM = tile_size<0>(tiled_mma); auto bN = tile_size<1>(tiled_mma);
  auto bK = tile_size<2>(tiled_mma) * Int<4>{};   // 4 MMAs of K = 16 per K tile -> BK = 64
  auto mma_tiler = make_shape(bM, bN, bK);
  if (M % 128 || N % 256 || K % 64) return cudaErrorInvalidValue;

  auto mma_shape_A = partition_shape_A(tiled_mma, make_shape(size<0>(mma_tiler), size<2>(mma_tiler)));
  auto mma_shape_B = partition_shape_B(tiled_mma, make_shape(size<1>(mma_tiler), size<2>(mma_tiler)));
  auto sA_layout = UMMA::tile_to_mma_shape(UMMA::Layout_K_SW128_Atom<TypeA>{}, mma_shape_A);   // 128-byte swizzle (ch06)
  auto sB_layout = UMMA::tile_to_mma_shape(UMMA::Layout_K_SW128_Atom<TypeB>{}, mma_shape_B);
  using SMEMStorage = SharedStorage<TypeA, TypeB, decltype(sA_layout), decltype(sB_layout)>;

  auto cluster_shape = make_shape(Int<1>{}, Int<1>{}, Int<1>{});
  Layout cluster_layout_vmnk = tiled_divide(make_layout(cluster_shape), make_tile(typename decltype(tiled_mma)::AtomThrID{}));
  Copy_Atom tma_atom_A = make_tma_atom(SM90_TMA_LOAD{}, mA, sA_layout, select<0,2>(mma_tiler));
  Tensor mA_tma = tma_atom_A.get_tma_tensor(shape(mA));
  Copy_Atom tma_atom_B = make_tma_atom(SM90_TMA_LOAD{}, mB, sB_layout, select<1,2>(mma_tiler));
  Tensor mB_tma = tma_atom_B.get_tma_tensor(shape(mB));

  dim3 dimBlock(MODE >= MODE_EPI_FIXED ? 192 : 128);
  dim3 dimCluster(1, 1, 1);
  dim3 dimGrid(size(ceil_div(M, bM * size<1>(cluster_layout_vmnk))) * dimCluster.x,
               size(ceil_div(N, bN * size<2>(cluster_layout_vmnk))) * dimCluster.y);
  int smemBytes = sizeof(SMEMStorage);
  auto* kernel_ptr = &gemm_device<MODE, SMEMStorage, decltype(mA_tma), decltype(mB_tma), decltype(mC), decltype(mD),
                                  decltype(mma_tiler), decltype(tiled_mma), decltype(cluster_shape),
                                  decltype(tma_atom_A), decltype(tma_atom_B)>;
  cudaError_t e = cudaFuncSetAttribute(kernel_ptr, cudaFuncAttributeMaxDynamicSharedMemorySize, smemBytes);
  if (e != cudaSuccess) return e;
  cutlass::ClusterLaunchParams params = {dimGrid, dimBlock, dimCluster, smemBytes};
  cutlass::Status status = cutlass::launch_kernel_on_cluster(params, (void const*) kernel_ptr,
                                                             mA_tma, mB_tma, mC, mD, mma_tiler, tiled_mma, cluster_shape,
                                                             tma_atom_A, tma_atom_B);
  if (status != cutlass::Status::kSuccess) return cudaErrorLaunchFailure;
  return cudaGetLastError();
}

#endif  // CUTLASS_ARCH_MMA_SM100_SUPPORTED

static cudaError_t launch_mode(int mode, cutlass::half_t const* A, cutlass::half_t const* B, float const* C, float* D, int M, int N, int K)
{
#if defined(CUTLASS_ARCH_MMA_SM100_SUPPORTED)
  switch (mode) {
    case MODE_OK:        return launch_gemm<MODE_OK>(A, B, C, D, M, N, K);
    case MODE_ACCUM_BUG: return launch_gemm<MODE_ACCUM_BUG>(A, B, C, D, M, N, K);
    case MODE_EPI_FIXED: return launch_gemm<MODE_EPI_FIXED>(A, B, C, D, M, N, K);
    case MODE_EPI_BUG:   return launch_gemm<MODE_EPI_BUG>(A, B, C, D, M, N, K);
  }
#endif
  return cudaErrorInvalidValue;
}

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(e_)); return 2; } } while (0)

int main(int argc, char** argv)
{
  int mode = argc > 1 ? atoi(argv[1]) : 0;
  cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
  printf("device: %s (cc %d.%d), mode %d\n", p.name, p.major, p.minor, mode);
  if (p.major != 10) { printf("needs a Blackwell data-center GPU (cc 10.x)\n"); return 2; }
  int shapes[][3] = {{128, 256, 64}, {512, 1024, 256}, {1024, 1024, 1024}};   // small, medium, non-trivial (K = 16 K tiles)
  int nshapes = 3;
  if (argc > 4) { shapes[0][0] = atoi(argv[2]); shapes[0][1] = atoi(argv[3]); shapes[0][2] = atoi(argv[4]); nshapes = 1; }
  bool all_pass = true, any_wrong = false;
  for (int s = 0; s < nshapes; ++s) {
    int M = shapes[s][0], N = shapes[s][1], K = shapes[s][2];
    std::vector<cutlass::half_t> hA((size_t)M * K), hB((size_t)N * K);
    std::vector<float> hC((size_t)M * N, 0.f), hD((size_t)M * N, -12345.f);
    srand(1234 + s);
    // small integers (-2..2): every product and every fp32 partial sum is exact, so a correct kernel gives max abs error 0
    for (auto& x : hA) x = cutlass::half_t(float(rand() % 5 - 2));
    for (auto& x : hB) x = cutlass::half_t(float(rand() % 5 - 2));
    cutlass::half_t *dA, *dB; float *dC, *dD;
    CK(cudaMalloc(&dA, hA.size() * 2)); CK(cudaMalloc(&dB, hB.size() * 2));
    CK(cudaMalloc(&dC, hC.size() * 4)); CK(cudaMalloc(&dD, hD.size() * 4));
    CK(cudaMemcpy(dA, hA.data(), hA.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dB, hB.data(), hB.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dC, hC.data(), hC.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dD, hD.data(), hD.size() * 4, cudaMemcpyHostToDevice));
    cudaError_t e = launch_mode(mode, dA, dB, dC, dD, M, N, K);
    if (e == cudaSuccess) e = cudaDeviceSynchronize();
    if (e != cudaSuccess) { printf("shape %dx%dx%d: kernel FAILED: %s\n", M, N, K, cudaGetErrorString(e)); return mode == MODE_EPI_BUG ? 0 : 2; }
    CK(cudaMemcpy(hD.data(), dD, hD.size() * 4, cudaMemcpyDeviceToHost));
    // CPU reference (float accumulation over the exact half values)
    std::vector<float> fA(hA.size()), fB(hB.size());
    for (size_t i = 0; i < hA.size(); ++i) fA[i] = float(hA[i]);
    for (size_t i = 0; i < hB.size(); ++i) fB[i] = float(hB[i]);
    double max_abs = 0, max_ref = 0; long bad = 0, bad_rows_lo = 0, bad_rows_hi = 0;
    for (int m = 0; m < M; ++m) for (int n = 0; n < N; ++n) {
      float ref = 0.f;
      for (int k = 0; k < K; ++k) ref += fA[(size_t)m * K + k] * fB[(size_t)n * K + k];
      float d = hD[(size_t)m * N + n];
      double err = std::fabs((double)d - (double)ref);
      if (!(err == 0.0)) { ++bad; if ((m % 128) < 64) ++bad_rows_lo; else ++bad_rows_hi; }
      max_abs = std::max(max_abs, err); max_ref = std::max(max_ref, (double)std::fabs(ref));
    }
    bool ok = (bad == 0);
    printf("shape %dx%dx%d: max abs err = %.3e (max|ref| = %.1f, rel %.3e), wrong elements = %ld of %ld (rows 0-63 of a tile: %ld, rows 64-127: %ld) -> %s\n",
           M, N, K, max_abs, max_ref, max_abs / std::max(max_ref, 1.0), bad, (long)M * N, bad_rows_lo, bad_rows_hi, ok ? "PASS" : "WRONG");
    if (!ok) any_wrong = true; all_pass = all_pass && ok;
    if (mode == MODE_OK && s == nshapes - 1) {   // timing of the largest shape: warm-up 5, 20 trials, median/min/max
      cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
      for (int i = 0; i < 5; ++i) launch_mode(mode, dA, dB, dC, dD, M, N, K);
      cudaDeviceSynchronize();
      std::vector<float> t;
      for (int i = 0; i < 20; ++i) { cudaEventRecord(a); launch_mode(mode, dA, dB, dC, dD, M, N, K); cudaEventRecord(b); cudaEventSynchronize(b);
        float ms; cudaEventElapsedTime(&ms, a, b); t.push_back(ms); }
      std::sort(t.begin(), t.end());
      double flop = 2.0 * M * N * K;
      printf("timing %dx%dx%d fp16 in / fp32 out, 20 trials after 5 warm-up: median %.1f us [min %.1f, max %.1f] -> %.1f TFLOP/s (FLOP = 2*M*N*K = %.3e; %d CTAs on the GPU, one output tile each)\n",
             M, N, K, t[10] * 1e3, t.front() * 1e3, t.back() * 1e3, flop / (t[10] * 1e-3) / 1e12, flop, (M / 128) * (N / 256));
    }
    cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(dD);
  }
  if (mode == MODE_OK || mode == MODE_EPI_FIXED) { printf(all_pass ? "PASS\n" : "FAIL\n"); return all_pass ? 0 : 1; }
  printf(any_wrong ? "BUG REPRODUCED (output differs from the reference as the chapter says)\n" : "BUG NOT REPRODUCED (output correct)\n");
  return any_wrong ? 0 : 1;
}

// ch07_cluster_barrier_b300.cu -- the ClusterBarrier asm of chapter 7 (block 4) executed on Blackwell B300 (sm_103a).
// Origin: written for this book; the asm strings are the chapter's (mbarrier.init, try_wait.parity loop, arrive.expect_tx,
//   mapa + remote mbarrier.arrive.shared::cluster, fence.mbarrier_init, fence.proxy.async).
// Verified on B300 (cc 10.3, sm_103a), driver 580.178.04, nvcc 13.4.92; logs: the B300 run record of the chapter.
// Build: nvcc -O2 -std=c++17 -gencode arch=compute_103a,code=sm_103a ch07_cluster_barrier_b300.cu -o ch07_cluster_barrier
// Run:   ./ch07_cluster_barrier        (prints PASS and exits 0)
// Test:  a cluster of 2 CTAs. CTA 1 initializes a barrier with count = 2 and waits for phase 0. Its own thread arrives once
//        (local arrive) and CTA 0 arrives once remotely (mapa -> mbarrier.arrive.shared::cluster). The wait completes only
//        when both arrivals happened. Then a second phase uses arrive.expect_tx with 0 bytes (the transaction count path).
#include <cstdio>
#include <cstdint>
#include <cuda_runtime.h>

__device__ __forceinline__ uint32_t smem_u32(void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

__device__ __forceinline__ void mbar_wait(uint32_t smem_addr, uint32_t phase) {
  uint32_t ticks = 0x989680;
  asm volatile("{\n\t.reg .pred P1; \n\t"
               "LAB_WAIT: \n\t"
               "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, %2; \n\t"
               "@P1 bra DONE; \n\t"
               "bra     LAB_WAIT; \n\t"
               "DONE: \n\t}" :: "r"(smem_addr), "r"(phase), "r"(ticks));
}

__global__ void __cluster_dims__(2, 1, 1) cluster_barrier_test(int* out) {
  __shared__ __align__(8) uint64_t bar;
  uint32_t rank; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  uint32_t a = smem_u32(&bar);
  if (rank == 1 && threadIdx.x == 0) {
    uint32_t count = 2;
    asm volatile("mbarrier.init.shared::cta.b64 [%1], %0;" :: "r"(count), "r"(a));
    asm volatile("fence.mbarrier_init.release.cluster;");
  }
  asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;");   // init is visible to the whole cluster
  if (rank == 0 && threadIdx.x == 0) {
    uint32_t remote;                                    // map our barrier's address to CTA 1's
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote) : "r"(a), "r"(1));
    asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" :: "r"(remote) : "memory");
  }
  if (rank == 1 && threadIdx.x == 0) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory");   // local arrive: 2nd of 2
    mbar_wait(a, 0);                                    // phase 0 completes only after both arrivals
    // phase 1: re-use the barrier through arrive.expect_tx with 0 bytes (needs a fresh count of 1 -> init again)
    uint32_t one = 1, tx = 0;
    asm volatile("mbarrier.init.shared::cta.b64 [%1], %0;" :: "r"(one), "r"(a));
    asm volatile("fence.mbarrier_init.release.cluster;");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%1], %0;" :: "r"(tx), "r"(a));
    mbar_wait(a, 0);
    out[0] = 1;                                         // reached only if both waits finished
  }
  asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;");   // keep CTA 1's smem alive until CTA 0 is done
}

int main() {
  int* d; cudaMalloc(&d, 4); cudaMemset(d, 0, 4);
  cluster_barrier_test<<<2, 32>>>(d);
  cudaError_t e = cudaDeviceSynchronize();
  int h = 0; cudaMemcpy(&h, d, 4, cudaMemcpyDeviceToHost);
  if (e != cudaSuccess) { printf("kernel failed: %s\n", cudaGetErrorString(e)); return 2; }
  printf("remote arrive (mapa) + local arrive completed phase 0; arrive.expect_tx(0 B) completed the next one: flag = %d -> %s\n", h, h == 1 ? "PASS" : "FAIL");
  return h == 1 ? 0 : 1;
}

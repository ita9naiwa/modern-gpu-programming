// ch03_expect_tx_bounded_b300.cu : Chapter 3, Practice 6 check. What a wrong expect_tx does to an mbarrier phase.
//
// Two cases use the same mbarrier flow as labs/ch03_ptx_inline_fence.cu (part C):
//   init(count = 1) -> thread 0: arrive.expect_tx(registered bytes) + two cp.async.bulk copies (complete_tx)
//   -> thread 0 polls try_wait.parity(0) at most MAX_POLLS times and reports whether the phase completed.
//   correct : registered 32,768 B, delivered 32,768 B -> tx-count returns to 0 -> the phase completes
//   short   : registered 29,696 B, delivered 32,768 B -> tx-count ends at -3,072 -> the phase never completes
// The bound on the polls turns the hang into a printed timeout. The test does not hang the GPU.
//
// Build and run on B300 (primary GPU):
//   nvcc -O3 -arch=sm_103a -std=c++17 ch03_expect_tx_bounded_b300.cu -o ch03_expect_tx && ./ch03_expect_tx
// Needs sm_90 or newer (mbarrier, cp.async.bulk).

#include <cstdint>
#include <cstdio>
#include <vector>
#include <cuda_runtime.h>

#define CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA error %s at line %d\n", cudaGetErrorString(e), __LINE__); return 1; } } while (0)

static constexpr uint32_t MAX_POLLS = 1000000;
static constexpr uint32_t DELIVER_BYTES = 32768;   // two 16 KiB bulk copies

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%1], %0;\n" :: "r"(count), "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void fence_mbarrier_init() {
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__device__ __forceinline__ void mbar_arrive_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%1], %0;\n"
               :: "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void bulk_g2s(void* smem_dst, const void* gmem_src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               :: "r"(smem_u32(smem_dst)), "l"(gmem_src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
// One try_wait attempt, with no suspend-time hint, so the call returns at once.
__device__ __forceinline__ bool mbar_try_wait_once(uint64_t* bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n\t"
               ".reg .pred P1;\n\t"
               "mbarrier.try_wait.parity.shared::cta.b64 P1, [%1], %2;\n\t"
               "selp.u32 %0, 1, 0, P1;\n\t"
               "}"
               : "=r"(ok) : "r"(smem_u32(bar)), "r"(parity) : "memory");
  return ok != 0;
}

// out[0] = 1 if the phase completed, 0 on timeout. out[1] = number of polls used.
__global__ void expect_tx_case(const uint8_t* src, uint32_t registered_bytes, uint32_t* out) {
  __shared__ __align__(128) uint8_t buf[DELIVER_BYTES];
  __shared__ __align__(8) uint64_t bar;
  if (threadIdx.x != 0) return;
  mbar_init(&bar, 1);
  fence_mbarrier_init();
  mbar_arrive_expect_tx(&bar, registered_bytes);
  bulk_g2s(buf, src, DELIVER_BYTES / 2, &bar);
  bulk_g2s(buf + DELIVER_BYTES / 2, src + DELIVER_BYTES / 2, DELIVER_BYTES / 2, &bar);
  uint32_t polls = 0;
  bool done = false;
  while (polls < MAX_POLLS) {
    polls++;
    if (mbar_try_wait_once(&bar, 0)) { done = true; break; }
  }
  out[0] = done ? 1u : 0u;
  out[1] = polls;
}

int main() {
  std::vector<uint8_t> host(DELIVER_BYTES, 1);
  uint8_t* src = nullptr;
  uint32_t* out = nullptr;
  CHECK(cudaMalloc(&src, DELIVER_BYTES));
  CHECK(cudaMalloc(&out, 2 * sizeof(uint32_t)));
  CHECK(cudaMemcpy(src, host.data(), DELIVER_BYTES, cudaMemcpyHostToDevice));
  printf("device: ");
  cudaDeviceProp p; CHECK(cudaGetDeviceProperties(&p, 0));
  printf("%s (sm_%d%d), max polls = %u\n", p.name, p.major, p.minor, MAX_POLLS);

  struct Case { const char* name; uint32_t registered; };
  Case cases[2] = { {"correct", DELIVER_BYTES}, {"short  ", 29696u} };
  int ok_all = 1;
  for (int c = 0; c < 2; c++) {
    expect_tx_case<<<1, 32>>>(src, cases[c].registered, out);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    uint32_t h[2];
    CHECK(cudaMemcpy(h, out, sizeof(h), cudaMemcpyDeviceToHost));
    if (h[0]) {
      printf("[%s] registered %u B, delivered %u B: phase completed = 1 after %u polls\n",
             cases[c].name, cases[c].registered, DELIVER_BYTES, h[1]);
    } else {
      printf("[%s] registered %u B, delivered %u B: phase completed = 0 (timeout after %u polls)\n",
             cases[c].name, cases[c].registered, DELIVER_BYTES, h[1]);
    }
    int expect_done = (cases[c].registered == DELIVER_BYTES) ? 1 : 0;
    if ((int)h[0] != expect_done) ok_all = 0;
  }
  printf(ok_all ? "ALL CHECKS PASSED\n" : "CHECK FAILED\n");
  cudaFree(src); cudaFree(out);
  return ok_all ? 0 : 1;
}

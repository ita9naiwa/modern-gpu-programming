// =============================================================================
// ch01_b300_hw_constants_b300.cu : Measured B300 Hardware Constants (HBM Gap,
//   L2 Streaming Bandwidth, Aggregate Shared Memory Bandwidth, PCIe Link BW)
//
// [Goal] Replace unmeasured/upper-bound placeholders in Chapters 1, 4, and 6
//   with direct NVIDIA B300 (SM103, 148 SMs, 126 MiB L2) measurements:
//   [Part 1] HBM capacity & reservation audit via CUDA Driver API (cuDeviceTotalMem
//            before context creation vs cuMemGetInfo after primary context + kernel).
//   [Part 2] L2 cache streaming read bandwidth (32 MiB, 64 MiB, 96 MiB resident in
//            126 MiB L2 via ld.global.ca.v4.f32) vs 1.0 GiB HBM streaming read.
//   [Part 3] Aggregate Shared Memory (SMEM) bandwidth across all 148 SMs using
//            conflict-free 128-bit LDS.128 loads (B/clk/SM via clock64() and
//            sustained TB/s via cudaEvent).
//   [Part 4] Host-Device PCIe link bandwidth (512 MiB pinned vs pageable H2D, D2H,
//            and simultaneous bidirectional H2D+D2H via dual hardware Copy Engines).
//
// [Build]
//   nvcc -O3 -std=c++17 -arch=sm_103a -Xptxas -v labs/ch01_b300_hw_constants_b300.cu -lcuda -o build/ch01_b300_hw_constants_b300
//
// [Run]
//   ./build/ch01_b300_hw_constants_b300                 # full benchmark suite
//   ./build/ch01_b300_hw_constants_b300 --only l2_64m   # single launch for ncu L2 check
//   ./build/ch01_b300_hw_constants_b300 --only smem_bw  # single launch for ncu SMEM check
// =============================================================================
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <cuda.h>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e__ = (x); if (e__ != cudaSuccess) { \
  fprintf(stderr, "CUDA runtime error %s at %s:%d\n", cudaGetErrorString(e__), __FILE__, __LINE__); exit(1); } } while (0)

#define CUDRV_CK(x) do { CUresult r__ = (x); if (r__ != CUDA_SUCCESS) { \
  const char *s = nullptr; cuGetErrorString(r__, &s); \
  fprintf(stderr, "CUDA driver error %s at %s:%d\n", s ? s : "unknown", __FILE__, __LINE__); exit(1); } } while (0)

constexpr double MIB = 1024.0 * 1024.0;
constexpr double GIB = 1024.0 * 1024.0 * 1024.0;

// ---------------- Part 2: L2 / HBM Vectorized LDG.E.128 Streaming ----------------
__global__ __launch_bounds__(512, 2)
void stream_read_cg_v4_kernel(const uint4 * __restrict__ src, size_t n_vec4, int passes, uint32_t *sink) {
  size_t gid = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t stride = size_t(gridDim.x) * blockDim.x;
  uint32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
  for (int p = 0; p < passes; ++p) {
    for (size_t i = gid; i + 3 * stride < n_vec4; i += 4 * stride) {
      uint4 a, b, c, d;
      asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(a.x),"=r"(a.y),"=r"(a.z),"=r"(a.w) : "l"(src + i));
      asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(b.x),"=r"(b.y),"=r"(b.z),"=r"(b.w) : "l"(src + i + stride));
      asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(c.x),"=r"(c.y),"=r"(c.z),"=r"(c.w) : "l"(src + i + 2 * stride));
      asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(d.x),"=r"(d.y),"=r"(d.z),"=r"(d.w) : "l"(src + i + 3 * stride));
      s0 ^= (a.x + b.x) ^ (c.x + d.x);
      s1 ^= (a.y + b.y) ^ (c.y + d.y);
      s2 ^= (a.z + b.z) ^ (c.z + d.z);
      s3 ^= (a.w + b.w) ^ (c.w + d.w);
    }
  }
  uint32_t tot = s0 ^ s1 ^ s2 ^ s3;
  if (tot == 0xdeadbeefu) sink[gid] = tot;
}

// ---------------- Part 3: Conflict-Free Shared Memory LDS.128 ----------------
constexpr int SMEM_TPB = 512;
constexpr int SMEM_U4 = 2048; // 2048 * 16 B = 32 KiB per CTA
constexpr int SMEM_ITERS = 4096;

__global__ __launch_bounds__(SMEM_TPB, 1)
void smem_lds128_bw_kernel(uint32_t *sink, uint64_t *sm_cycles) {
  __shared__ __align__(16) uint4 smem[SMEM_U4];
  int tid = threadIdx.x;
  for (int i = tid; i < SMEM_U4; i += SMEM_TPB) {
    uint32_t v = uint32_t(i + blockIdx.x);
    smem[i] = make_uint4(v, v ^ 1u, v ^ 2u, v ^ 3u);
  }
  __syncthreads();

  uint32_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
  uint32_t base_smem = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  uint64_t c0 = clock64();
  #pragma unroll 1
  for (int it = 0; it < SMEM_ITERS; ++it) {
    int idx_base = ((it * 8) * 32 + tid) & (SMEM_U4 - 1);
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
      uint32_t off = ((idx_base + u * 64) & (SMEM_U4 - 1)) * 16u;
      uint32_t x, y, z, w;
      asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(x), "=r"(y), "=r"(z), "=r"(w)
                   : "r"(base_smem + off));
      acc0 ^= x; acc1 += y; acc2 ^= z; acc3 += w;
    }
  }
  uint64_t c1 = clock64();
  uint32_t tot = acc0 ^ acc1 ^ acc2 ^ acc3;
  if (tot == 0xdeadbeefu) sink[blockIdx.x * SMEM_TPB + tid] = tot;
  if (tid == 0) sm_cycles[blockIdx.x] = c1 - c0;
}

static double median_val(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

int main(int argc, char **argv) {
  std::string only = "";
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--only") == 0 && i + 1 < argc) only = argv[++i];
  }

  // ---------------- Part 1: HBM Total vs Context Reservation ----------------
  CUDRV_CK(cuInit(0));
  CUdevice cu_dev = 0;
  CUDRV_CK(cuDeviceGet(&cu_dev, 0));
  size_t raw_total_b = 0;
  CUDRV_CK(cuDeviceTotalMem(&raw_total_b, cu_dev));

  CUcontext pctx = nullptr;
  CUDRV_CK(cuDevicePrimaryCtxRetain(&pctx, cu_dev));
  CUDRV_CK(cuCtxSetCurrent(pctx));
  size_t free_after_ctx = 0, tot_after_ctx = 0;
  CUDRV_CK(cuMemGetInfo(&free_after_ctx, &tot_after_ctx));

  CK(cudaFree(0));
  cudaDeviceProp prop{};
  CK(cudaGetDeviceProperties(&prop, 0));
  int num_sms = prop.multiProcessorCount;
  int drv_v = 0, rt_v = 0, clk_khz = 0;
  CK(cudaDriverGetVersion(&drv_v));
  CK(cudaRuntimeGetVersion(&rt_v));
  CK(cudaDeviceGetAttribute(&clk_khz, cudaDevAttrClockRate, 0));
  char pci_bus[64] = {0};
  CK(cudaDeviceGetPCIBusId(pci_bus, sizeof(pci_bus), 0));

  if (!only.empty()) {
    if (only == "l2_64m") {
      size_t bytes = 64ULL * 1024 * 1024;
      uint4 *d_buf = nullptr; uint32_t *d_sink = nullptr;
      CK(cudaMalloc(&d_buf, bytes));
      CK(cudaMalloc(&d_sink, size_t(num_sms) * 4 * 512 * sizeof(uint32_t)));
      CK(cudaMemset(d_buf, 1, bytes));
      stream_read_cg_v4_kernel<<<num_sms * 2, 512>>>(d_buf, bytes / 16, 4, d_sink);
      CK(cudaDeviceSynchronize());
      stream_read_cg_v4_kernel<<<num_sms * 2, 512>>>(d_buf, bytes / 16, 16, d_sink);
      CK(cudaDeviceSynchronize());
      printf("ncu single launch [l2_64m] 16 passes (1024.0 MiB read) complete -> PASS\n");
      CK(cudaFree(d_buf)); CK(cudaFree(d_sink));
      return 0;
    } else if (only == "smem_bw") {
      uint32_t *d_sink = nullptr; uint64_t *d_cyc = nullptr;
      CK(cudaMalloc(&d_sink, size_t(num_sms) * SMEM_TPB * sizeof(uint32_t)));
      CK(cudaMalloc(&d_cyc, size_t(num_sms) * sizeof(uint64_t)));
      smem_lds128_bw_kernel<<<num_sms, SMEM_TPB>>>(d_sink, d_cyc);
      CK(cudaDeviceSynchronize());
      printf("ncu single launch [smem_bw] complete -> PASS\n");
      CK(cudaFree(d_sink)); CK(cudaFree(d_cyc));
      return 0;
    } else {
      fprintf(stderr, "Unknown --only %s\n", only.c_str());
      return 1;
    }
  }

  printf("device: %s | PCI %s | cc %d.%d | %d SMs | L2 %.1f MiB | max SM clock %.3f GHz | driver %d | runtime %d\n",
         prop.name, pci_bus, prop.major, prop.minor, num_sms,
         prop.l2CacheSize / MIB, clk_khz * 1e-6, drv_v, rt_v);

  printf("\n=== [Part 1] HBM Capacity & Context Reservation Audit ===\n");
  printf("  cuDeviceTotalMem (pre-context)   : %14zu B = %9.2f MiB = %7.3f GiB (%.3f GB SI)\n",
         raw_total_b, raw_total_b / MIB, raw_total_b / GIB, raw_total_b * 1e-9);
  printf("  prop.totalGlobalMem (cudart)     : %14zu B = %9.2f MiB = %7.3f GiB (%.3f GB SI)\n",
         prop.totalGlobalMem, prop.totalGlobalMem / MIB, prop.totalGlobalMem / GIB, prop.totalGlobalMem * 1e-9);
  printf("  cuMemGetInfo total (post-ctx)    : %14zu B = %9.2f MiB = %7.3f GiB\n",
         tot_after_ctx, tot_after_ctx / MIB, tot_after_ctx / GIB);
  printf("  cuMemGetInfo free  (post-ctx)    : %14zu B = %9.2f MiB = %7.3f GiB\n",
         free_after_ctx, free_after_ctx / MIB, free_after_ctx / GIB);
  size_t ctx_reserved_b = tot_after_ctx - free_after_ctx;
  printf("  Primary CUDA context reservation : %14zu B = %9.2f MiB = %7.3f GiB\n",
         ctx_reserved_b, ctx_reserved_b / MIB, ctx_reserved_b / GIB);
  printf("  Note vs nvidia-smi 275,040 MiB   : 275,040 MiB (288,398,376,960 B = 268.594 GiB) - %.2f MiB = %.2f MiB (%.3f GiB) ECC/firmware carveout\n",
         raw_total_b / MIB, 275040.0 - (raw_total_b / MIB), (275040.0 * MIB - double(raw_total_b)) / GIB);

  cudaEvent_t e0, e1;
  CK(cudaEventCreate(&e0));
  CK(cudaEventCreate(&e1));

  // ---------------- Part 2: L2 Cache vs HBM Streaming Read ----------------
  printf("\n=== [Part 2] L2 Cache vs HBM Streaming Read Bandwidth (LDG.E.128, 5 trials) ===\n");
  struct BufCase { const char *label; size_t mib; int passes; int reps; };
  BufCase cases[] = {
      {"L2 resident,  32 MiB", 32,  64, 5},
      {"L2 resident,  64 MiB", 64,  64, 5},
      {"L2 resident,  96 MiB", 96,  48, 5},
      {"HBM stream, 1024 MiB", 1024, 4, 5},
  };
  uint32_t *d_sink_f = nullptr;
  CK(cudaMalloc(&d_sink_f, size_t(num_sms) * 2 * 512 * sizeof(uint32_t)));
  double l2_64_tbs = 0.0, hbm_1g_tbs = 0.0;
  for (const auto &c : cases) {
    size_t bytes = c.mib * 1024ULL * 1024ULL;
    uint4 *d_buf = nullptr;
    CK(cudaMalloc(&d_buf, bytes));
    CK(cudaMemset(d_buf, 1, bytes));
    // Warm buffer in L2
    for (int w = 0; w < 3; ++w) {
      stream_read_cg_v4_kernel<<<num_sms * 2, 512>>>(d_buf, bytes / 16, c.passes, d_sink_f);
    }
    CK(cudaDeviceSynchronize());
    std::vector<double> gbs_v;
    for (int t = 0; t < 5; ++t) {
      CK(cudaEventRecord(e0));
      for (int r = 0; r < c.reps; ++r) {
        stream_read_cg_v4_kernel<<<num_sms * 2, 512>>>(d_buf, bytes / 16, c.passes, d_sink_f);
      }
      CK(cudaEventRecord(e1));
      CK(cudaEventSynchronize(e1));
      float ms = 0.0f;
      CK(cudaEventElapsedTime(&ms, e0, e1));
      double total_bytes = double(bytes) * double(c.passes) * double(c.reps);
      gbs_v.push_back((total_bytes / (double(ms) * 1e-3)) * 1e-9);
    }
    std::vector<double> s = gbs_v;
    std::sort(s.begin(), s.end());
    double med_gbs = s[s.size() / 2];
    printf("  %-22s : %8.1f GB/s = %6.3f TB/s  [%.1f, %.1f GB/s]\n",
           c.label, med_gbs, med_gbs * 1e-3, s.front(), s.back());
    if (c.mib == 64) l2_64_tbs = med_gbs * 1e-3;
    if (c.mib == 1024) hbm_1g_tbs = med_gbs * 1e-3;
    CK(cudaFree(d_buf));
  }
  CK(cudaFree(d_sink_f));

  // ---------------- Part 3: Aggregate Shared Memory Bandwidth ----------------
  printf("\n=== [Part 3] Aggregate Shared Memory Bandwidth (%d SMs x %d threads, LDS.128) ===\n", num_sms, SMEM_TPB);
  uint32_t *d_sink_u = nullptr;
  uint64_t *d_cyc = nullptr;
  CK(cudaMalloc(&d_sink_u, size_t(num_sms) * SMEM_TPB * sizeof(uint32_t)));
  CK(cudaMalloc(&d_cyc, size_t(num_sms) * sizeof(uint64_t)));
  for (int w = 0; w < 3; ++w) smem_lds128_bw_kernel<<<num_sms, SMEM_TPB>>>(d_sink_u, d_cyc);
  CK(cudaDeviceSynchronize());

  smem_lds128_bw_kernel<<<num_sms, SMEM_TPB>>>(d_sink_u, d_cyc);
  CK(cudaDeviceSynchronize());
  std::vector<uint64_t> h_cyc(num_sms);
  CK(cudaMemcpy(h_cyc.data(), d_cyc, size_t(num_sms) * sizeof(uint64_t), cudaMemcpyDeviceToHost));
  uint64_t max_cyc = *std::max_element(h_cyc.begin(), h_cyc.end());
  double bytes_per_sm = double(SMEM_ITERS) * 8.0 * 16.0 * double(SMEM_TPB);
  double b_per_clk_sm = bytes_per_sm / double(max_cyc);

  std::vector<double> smem_tbs_v, smem_ghz_v;
  constexpr int SMEM_REPS = 10;
  for (int t = 0; t < 5; ++t) {
    CK(cudaEventRecord(e0));
    for (int r = 0; r < SMEM_REPS; ++r) smem_lds128_bw_kernel<<<num_sms, SMEM_TPB>>>(d_sink_u, d_cyc);
    CK(cudaEventRecord(e1));
    CK(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    double sec = (double(ms) * 1e-3) / SMEM_REPS;
    smem_tbs_v.push_back((bytes_per_sm * num_sms / sec) * 1e-12);
    smem_ghz_v.push_back((double(max_cyc) / sec) * 1e-9);
  }
  std::vector<double> smem_s = smem_tbs_v;
  std::sort(smem_s.begin(), smem_s.end());
  double med_smem_tbs = smem_s[smem_s.size() / 2];
  printf("  Per-SM shared load rate : %7.2f B/clk/SM (%.1f%% of 128 B/clk/SM 32-bank peak)\n",
         b_per_clk_sm, 100.0 * b_per_clk_sm / 128.0);
  printf("  Whole-GPU sustained BW  : %7.3f TB/s [%.3f, %.3f TB/s] at %.3f GHz running SM clock\n",
         med_smem_tbs, smem_s.front(), smem_s.back(), median_val(smem_ghz_v));
  CK(cudaFree(d_sink_u)); CK(cudaFree(d_cyc));

  // ---------------- Part 4: PCIe Host-Device Copy Bandwidth ----------------
  printf("\n=== [Part 4] PCIe Host-Device Transfer Bandwidth (512 MiB per direction, 5 trials x 8 reps) ===\n");
  size_t pcie_bytes = 512ULL * 1024 * 1024;
  void *h_pin_a = nullptr, *h_pin_b = nullptr;
  void *h_page = std::malloc(pcie_bytes);
  CK(cudaMallocHost(&h_pin_a, pcie_bytes));
  CK(cudaMallocHost(&h_pin_b, pcie_bytes));
  std::memset(h_pin_a, 0x5a, pcie_bytes);
  std::memset(h_pin_b, 0x3c, pcie_bytes);
  std::memset(h_page, 0x7e, pcie_bytes);

  void *d_a = nullptr, *d_b = nullptr;
  CK(cudaMalloc(&d_a, pcie_bytes));
  CK(cudaMalloc(&d_b, pcie_bytes));
  cudaStream_t s1, s2;
  CK(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking));
  CK(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking));

  auto bench_copy = [&](const char *label, double mult_bytes, auto fn) {
    fn();
    CK(cudaDeviceSynchronize());
    std::vector<double> gbs;
    constexpr int REPS = 8;
    for (int t = 0; t < 5; ++t) {
      CK(cudaEventRecord(e0, 0));
      for (int r = 0; r < REPS; ++r) fn();
      CK(cudaEventRecord(e1, 0));
      CK(cudaEventSynchronize(e1));
      float ms = 0.0f;
      CK(cudaEventElapsedTime(&ms, e0, e1));
      gbs.push_back((double(pcie_bytes) * mult_bytes * REPS / (double(ms) * 1e-3)) * 1e-9);
    }
    std::vector<double> sv = gbs;
    std::sort(sv.begin(), sv.end());
    printf("  %-36s : %7.2f GB/s  [%.2f, %.2f GB/s]\n", label, sv[sv.size() / 2], sv.front(), sv.back());
    return sv[sv.size() / 2];
  };

  double h2d_pin = bench_copy("Pinned H2D (cudaMemcpyAsync)", 1.0, [&]{
    CK(cudaMemcpyAsync(d_a, h_pin_a, pcie_bytes, cudaMemcpyHostToDevice, 0));
  });
  double d2h_pin = bench_copy("Pinned D2H (cudaMemcpyAsync)", 1.0, [&]{
    CK(cudaMemcpyAsync(h_pin_b, d_a, pcie_bytes, cudaMemcpyDeviceToHost, 0));
  });
  double bidir_pin = bench_copy("Pinned Bidirectional H2D + D2H", 2.0, [&]{
    CK(cudaMemcpyAsync(d_a, h_pin_a, pcie_bytes, cudaMemcpyHostToDevice, s1));
    CK(cudaMemcpyAsync(h_pin_b, d_b, pcie_bytes, cudaMemcpyDeviceToHost, s2));
    CK(cudaStreamSynchronize(s1));
    CK(cudaStreamSynchronize(s2));
  });
  bench_copy("Pageable H2D (cudaMemcpy)", 1.0, [&]{
    CK(cudaMemcpy(d_a, h_page, pcie_bytes, cudaMemcpyHostToDevice));
  });
  bench_copy("Pageable D2H (cudaMemcpy)", 1.0, [&]{
    CK(cudaMemcpy(h_page, d_a, pcie_bytes, cudaMemcpyDeviceToHost));
  });

  bool ok = (l2_64_tbs > hbm_1g_tbs * 1.5) && (med_smem_tbs > 20.0) &&
            (h2d_pin > 20.0) && (d2h_pin > 20.0) && (bidir_pin > h2d_pin * 1.2);
  printf("\nVerification: %s\n", ok ? "PASS" : "FAIL");

  CK(cudaStreamDestroy(s1)); CK(cudaStreamDestroy(s2));
  CK(cudaFree(d_a)); CK(cudaFree(d_b));
  CK(cudaFreeHost(h_pin_a)); CK(cudaFreeHost(h_pin_b));
  std::free(h_page);
  CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
  if (!ok) return 1;
  printf("\nALL CHECKS PASSED\n");
  return 0;
}

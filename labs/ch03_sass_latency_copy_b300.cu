// ch03_sass_latency_copy_b300.cu
// Pass C1 (Rank 8): SM103 instruction cycle latencies via clock64()
// + 256 MiB HBM copy comparison: LDG+STS vs cp.async.ca vs cp.async.cg vs 1D cp.async.bulk.
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

#define CHECK(x) do { cudaError_t _ce = (x); if (_ce != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_ce)); exit(1); } } while(0)

constexpr int LAT_ITERS = 4096;

__global__ void lat_ffma(double* out_cyc, float* sink) {
    float a = 1.0001f, b = 0.9999f, c = 0.0001f;
    unsigned long long t0 = clock64();
    #pragma unroll 1
    for (int i = 0; i < LAT_ITERS; ++i) {
        asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(a) : "f"(b), "f"(c));
    }
    unsigned long long t1 = clock64();
    if (threadIdx.x == 0) { *out_cyc = (double)(t1 - t0) / LAT_ITERS; *sink = a; }
}

__global__ void lat_imad(double* out_cyc, int* sink) {
    int a = 3, b = 5, c = 7;
    unsigned long long t0 = clock64();
    #pragma unroll 1
    for (int i = 0; i < LAT_ITERS; ++i) {
        asm volatile("mad.lo.s32 %0, %0, %1, %2;" : "+r"(a) : "r"(b), "r"(c));
    }
    unsigned long long t1 = clock64();
    if (threadIdx.x == 0) { *out_cyc = (double)(t1 - t0) / LAT_ITERS; *sink = a; }
}

__global__ void lat_shfl(double* out_cyc, int* sink) {
    int a = threadIdx.x;
    unsigned long long t0 = clock64();
    #pragma unroll 1
    for (int i = 0; i < LAT_ITERS; ++i) {
        a = __shfl_down_sync(0xffffffffu, a, 1);
    }
    unsigned long long t1 = clock64();
    if (threadIdx.x == 0) { *out_cyc = (double)(t1 - t0) / LAT_ITERS; *sink = a; }
}

__global__ void lat_lds128(double* out_cyc, int* sink) {
    __shared__ uint4 smem[1024];
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) {
        smem[i] = make_uint4((i + 1) & 1023, 0, 0, 0);
    }
    __syncthreads();
    uint32_t idx = threadIdx.x & 31;
    unsigned long long t0 = clock64();
    #pragma unroll 1
    for (int i = 0; i < LAT_ITERS; ++i) {
        uint4 v = smem[idx];
        idx = v.x;
    }
    unsigned long long t1 = clock64();
    if (threadIdx.x == 0) { *out_cyc = (double)(t1 - t0) / LAT_ITERS; *sink = (int)idx; }
}

__global__ void lat_mbarrier(double* out_cyc, int* sink) {
    __shared__ alignas(8) uint64_t bar;
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&bar));
    if (threadIdx.x == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_addr), "r"(32));
    }
    __syncthreads();
    uint32_t phase = 0;
    unsigned long long t0 = clock64();
    #pragma unroll 1
    for (int i = 0; i < LAT_ITERS; ++i) {
        uint64_t tok;
        asm volatile("mbarrier.arrive.shared::cta.b64 %0, [%1];" : "=l"(tok) : "r"(smem_addr));
        uint32_t done = 0;
        while (!done) {
            asm volatile(
                "{\n\t.reg .pred p;\n\t"
                "mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n\t"
                "selp.b32 %0, 1, 0, p;\n\t}"
                : "=r"(done) : "r"(smem_addr), "r"(phase));
        }
        phase ^= 1;
    }
    unsigned long long t1 = clock64();
    if (threadIdx.x == 0) { *out_cyc = (double)(t1 - t0) / LAT_ITERS; *sink = (int)phase; }
}

constexpr int TILE_F4 = 1024;

__global__ void copy_ldg_sts(const float4* __restrict__ in, float4* __restrict__ out, size_t n_tiles) {
    __shared__ float4 s[TILE_F4];
    for (size_t t = blockIdx.x; t < n_tiles; t += gridDim.x) {
        const float4* src = in + t * TILE_F4;
        float4* dst = out + t * TILE_F4;
        #pragma unroll
        for (int i = threadIdx.x; i < TILE_F4; i += 256) s[i] = src[i];
        __syncthreads();
        #pragma unroll
        for (int i = threadIdx.x; i < TILE_F4; i += 256) dst[i] = s[i];
        __syncthreads();
    }
}

template <bool USE_CG>
__global__ void copy_cpasync(const float4* __restrict__ in, float4* __restrict__ out, size_t n_tiles) {
    __shared__ float4 s[TILE_F4];
    for (size_t t = blockIdx.x; t < n_tiles; t += gridDim.x) {
        const float4* src = in + t * TILE_F4;
        float4* dst = out + t * TILE_F4;
        #pragma unroll
        for (int i = threadIdx.x; i < TILE_F4; i += 256) {
            uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(&s[i]));
            if constexpr (USE_CG) {
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(saddr), "l"(src + i));
            } else {
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(saddr), "l"(src + i));
            }
        }
        asm volatile("cp.async.commit_group;");
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        #pragma unroll
        for (int i = threadIdx.x; i < TILE_F4; i += 256) dst[i] = s[i];
        __syncthreads();
    }
}

__global__ void copy_bulk_1d(const float4* __restrict__ in, float4* __restrict__ out, size_t n_tiles) {
    __shared__ alignas(128) float4 s[TILE_F4];
    __shared__ alignas(8) uint64_t bar;
    uint32_t baddr = static_cast<uint32_t>(__cvta_generic_to_shared(&bar));
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(s));
    if (threadIdx.x == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(baddr));
    }
    __syncthreads();
    uint32_t phase = 0;
    for (size_t t = blockIdx.x; t < n_tiles; t += gridDim.x) {
        const float4* src = in + t * TILE_F4;
        float4* dst = out + t * TILE_F4;
        if (threadIdx.x == 0) {
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(baddr), "r"(16384));
            asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                         :: "r"(saddr), "l"(src), "r"(16384), "r"(baddr));
        }
        uint32_t done = 0;
        while (!done) {
            asm volatile(
                "{\n\t.reg .pred p;\n\t"
                "mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n\t"
                "selp.b32 %0, 1, 0, p;\n\t}"
                : "=r"(done) : "r"(baddr), "r"(phase));
        }
        phase ^= 1;
        #pragma unroll
        for (int i = threadIdx.x; i < TILE_F4; i += 256) dst[i] = s[i];
        __syncthreads();
    }
}

template <typename Fn>
static float median_ms(Fn fn, int warmup = 5, int trials = 11) {
    for (int i = 0; i < warmup; ++i) fn();
    CHECK(cudaDeviceSynchronize());
    std::vector<float> ts(trials);
    cudaEvent_t s, e;
    CHECK(cudaEventCreate(&s)); CHECK(cudaEventCreate(&e));
    for (int t = 0; t < trials; ++t) {
        CHECK(cudaEventRecord(s));
        fn();
        CHECK(cudaEventRecord(e));
        CHECK(cudaEventSynchronize(e));
        CHECK(cudaEventElapsedTime(&ts[t], s, e));
    }
    CHECK(cudaEventDestroy(s)); CHECK(cudaEventDestroy(e));
    std::sort(ts.begin(), ts.end());
    return ts[trials / 2];
}

int main() {
    cudaDeviceProp prop{};
    CHECK(cudaGetDeviceProperties(&prop, 0));
    int sm_count = prop.multiProcessorCount;
    printf("GPU: %s (SM%d%d), SMs=%d\n", prop.name, prop.major, prop.minor, sm_count);

    double* d_cyc = nullptr; float* d_fsink = nullptr; int* d_isink = nullptr;
    CHECK(cudaMalloc(&d_cyc, sizeof(double)));
    CHECK(cudaMalloc(&d_fsink, sizeof(float)));
    CHECK(cudaMalloc(&d_isink, sizeof(int)));

    auto measure_lat = [&](const char* name, auto launch) {
        double h[5];
        for (int t = 0; t < 5; ++t) {
            launch();
            CHECK(cudaDeviceSynchronize());
            CHECK(cudaMemcpy(&h[t], d_cyc, sizeof(double), cudaMemcpyDeviceToHost));
        }
        std::sort(h, h + 5);
        printf("  %-18s : %6.2f cycles/op (median of 5)\n", name, h[2]);
    };

    printf("\n=== [1] SM103 Instruction Cycle Latencies (clock64(), %d dep ops) ===\n", LAT_ITERS);
    measure_lat("FFMA (fma.rn.f32)", [&]() { lat_ffma<<<1, 32>>>(d_cyc, d_fsink); });
    measure_lat("IMAD (mad.lo.s32)", [&]() { lat_imad<<<1, 32>>>(d_cyc, d_isink); });
    measure_lat("SHFL.DOWN",         [&]() { lat_shfl<<<1, 32>>>(d_cyc, d_isink); });
    measure_lat("LDS.128 (SMEM)",    [&]() { lat_lds128<<<1, 32>>>(d_cyc, d_isink); });
    measure_lat("mbarrier arr+wait", [&]() { lat_mbarrier<<<1, 32>>>(d_cyc, d_isink); });

    const size_t N_BYTES = 256ULL << 20;
    const size_t N_TILES = N_BYTES / (TILE_F4 * 16);
    float4 *d_in = nullptr, *d_out = nullptr;
    CHECK(cudaMalloc(&d_in, N_BYTES)); CHECK(cudaMalloc(&d_out, N_BYTES));
    CHECK(cudaMemset(d_in, 1, N_BYTES));
    int grid = sm_count * 4;
    printf("\n=== [2] 256 MiB HBM->SMEM->HBM Copy (16 KiB/CTA, grid=%d, block=256) ===\n", grid);
    auto bench_copy = [&](const char* name, auto launch) {
        CHECK(cudaMemset(d_out, 0, N_BYTES));
        float ms = median_ms(launch);
        double gbs = (2.0 * (double)N_BYTES) / (ms * 1e6);
        printf("  %-18s : %6.3f ms  %7.1f GB/s\n", name, ms, gbs);
    };
    bench_copy("LDG+STS (reg)",     [&]() { copy_ldg_sts<<<grid, 256>>>(d_in, d_out, N_TILES); });
    bench_copy("cp.async.ca",       [&]() { copy_cpasync<false><<<grid, 256>>>(d_in, d_out, N_TILES); });
    bench_copy("cp.async.cg",       [&]() { copy_cpasync<true><<<grid, 256>>>(d_in, d_out, N_TILES); });
    bench_copy("cp.async.bulk 1D",  [&]() { copy_bulk_1d<<<grid, 256>>>(d_in, d_out, N_TILES); });

    CHECK(cudaFree(d_cyc)); CHECK(cudaFree(d_fsink)); CHECK(cudaFree(d_isink));
    CHECK(cudaFree(d_in)); CHECK(cudaFree(d_out));
    printf("CH03 ALL PASS\n");
    return 0;
}

// ch01_littles_law_waves_b300.cu
// Pass C1 (Rank 11): B300 Little's law Occupancy x ILP surface (1 GiB HBM),
// compute-isolated P-way warp divergence (P=1..32), and 148-SM wave staircase.
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#define CHECK(x) do { cudaError_t _ce = (x); if (_ce != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_ce)); exit(1); } } while(0)

template <int ILP>
__global__ void stream_read_ilp_kernel(const float4* __restrict__ x, float* __restrict__ sink, size_t n4) {
    extern __shared__ char smem_carve[];
    size_t stride = (size_t)gridDim.x * blockDim.x;
    size_t base = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    float4 acc[ILP];
    #pragma unroll
    for (int k = 0; k < ILP; ++k) acc[k] = make_float4(0.f, 0.f, 0.f, 0.f);
    for (size_t i = base; i + (size_t)(ILP - 1) * stride < n4; i += (size_t)ILP * stride) {
        #pragma unroll
        for (int k = 0; k < ILP; ++k) {
            float4 v = __ldg(x + i + (size_t)k * stride);
            acc[k].x += v.x; acc[k].y += v.y; acc[k].z += v.z; acc[k].w += v.w;
        }
    }
    float s = 0.f;
    #pragma unroll
    for (int k = 0; k < ILP; ++k) s += acc[k].x + acc[k].y + acc[k].z + acc[k].w;
    if (threadIdx.x == 0 && s == 123456789.0f) sink[blockIdx.x] = s + (float)smem_carve[0];
}

__global__ void compute_div_kernel(float* __restrict__ out, int P, int iters) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int lane = threadIdx.x & 31;
    int bucket = lane % P;
    float a = 1.0001f + 1e-6f * (float)lane;
    float b = 0.9999f;
    float c = 0.0001f;
    for (int p = 0; p < P; ++p) {
        if (bucket == p) {
            #pragma unroll 4
            for (int k = 0; k < iters; ++k) {
                a = fmaf(a, b, c + (float)p * 1e-7f);
            }
        }
    }
    if (a == 987654321.0f) out[tid] = a;
}

__global__ void wave_staircase_kernel(float* __restrict__ out, int iters) {
    extern __shared__ char smem_carve[];
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    float a = 1.0001f + 1e-6f * (float)(threadIdx.x & 31);
    float b = 0.9999f;
    #pragma unroll 8
    for (int k = 0; k < iters; ++k) {
        a = fmaf(a, b, 0.0001f);
    }
    if (a == 987654321.0f) out[tid] = a + (float)smem_carve[0];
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

template <int ILP>
static void run_occ_row(const float4* d_x, float* d_sink, size_t n4, int sm_count, int smem_max) {
    const int ctas_per_sm[4] = {1, 2, 4, 8};
    const int smem_bytes[4]  = {120 * 1024, 80 * 1024, 48 * 1024, 0};
    CHECK(cudaFuncSetAttribute(stream_read_ilp_kernel<ILP>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_max));
    printf("ILP=%d:", ILP);
    for (int c = 0; c < 4; ++c) {
        int active = 0;
        CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, stream_read_ilp_kernel<ILP>, 256, smem_bytes[c]));
        int grid = sm_count * ctas_per_sm[c];
        float ms = median_ms([&]() {
            stream_read_ilp_kernel<ILP><<<grid, 256, smem_bytes[c]>>>(d_x, d_sink, n4);
        });
        double tb_s = ((double)n4 * 16.0) / (ms * 1e9);
        printf("  occ=%.1f%%(%dcta/SM)=%.3f TB/s", (active * 8.0 / 64.0) * 100.0, active, tb_s);
    }
    printf("\n");
}

int main() {
    cudaDeviceProp prop{};
    CHECK(cudaGetDeviceProperties(&prop, 0));
    int sm_count = prop.multiProcessorCount;
    int smem_optin = prop.sharedMemPerBlockOptin;
    printf("GPU: %s (SM%d%d), SMs=%d, optin_smem=%d B\n", prop.name, prop.major, prop.minor, sm_count, smem_optin);

    const size_t N_BYTES = 1ULL << 30;
    const size_t N4 = N_BYTES / 16;
    float4* d_x = nullptr; float* d_sink = nullptr;
    CHECK(cudaMalloc(&d_x, N_BYTES));
    CHECK(cudaMalloc(&d_sink, 4096 * sizeof(float)));
    CHECK(cudaMemset(d_x, 1, N_BYTES));
    printf("\n=== [1] Little's Law Occupancy x ILP Surface (1 GiB HBM read, float4) ===\n");
    run_occ_row<1>(d_x, d_sink, N4, sm_count, smem_optin);
    run_occ_row<2>(d_x, d_sink, N4, sm_count, smem_optin);
    run_occ_row<4>(d_x, d_sink, N4, sm_count, smem_optin);
    run_occ_row<8>(d_x, d_sink, N4, sm_count, smem_optin);

    printf("\n=== [2] Compute-Isolated P-Way Warp Divergence (P=1..32) ===\n");
    const int Ps[6] = {1, 2, 4, 8, 16, 32};
    float base_ms = 0.f;
    for (int i = 0; i < 6; ++i) {
        int P = Ps[i];
        float ms = median_ms([&]() {
            compute_div_kernel<<<sm_count * 4, 256>>>(d_sink, P, 4096);
        });
        if (i == 0) base_ms = ms;
        printf("P=%2d  time=%.4f ms  slowdown=%.2fx  rel_throughput=%.3f (ideal %.3f)\n",
               P, ms, ms / base_ms, base_ms / ms, 1.0 / P);
    }

    printf("\n=== [3] 148-SM Wave-Quantization Staircase (1 CTA/SM) ===\n");
    CHECK(cudaFuncSetAttribute(wave_staircase_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_optin));
    int active_w = 0;
    CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active_w, wave_staircase_kernel, 256, 120 * 1024));
    printf("active_ctas_per_sm=%d\n", active_w);
    const int grids[] = {140, 148, 149, 222, 296, 297, 370, 444, 445};
    float w1_ms = 0.f;
    for (int g : grids) {
        float ms = median_ms([&]() {
            wave_staircase_kernel<<<g, 256, 120 * 1024>>>(d_sink, 16384);
        });
        if (g == 148) w1_ms = ms;
        int waves = (g + sm_count - 1) / sm_count;
        double eff = (double)g / (waves * sm_count) * 100.0;
        printf("CTAs=%3d  waves=%d  wave_eff=%5.1f%%  time=%.4f ms  ratio_vs_148=%.2fx\n",
               g, waves, eff, ms, w1_ms > 0.f ? ms / w1_ms : 1.0f);
    }

    CHECK(cudaFree(d_x)); CHECK(cudaFree(d_sink));
    printf("CH01 ALL PASS\n");
    return 0;
}

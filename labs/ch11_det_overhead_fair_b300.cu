// ch11_det_overhead_fair_b300.cu
// Pass C1 (Rank 4): Fair deterministic vs non-deterministic reduction overhead on B300 (N = 2^26 FP32 = 256 MiB).
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#define CHECK(x) do { cudaError_t _ce = (x); if (_ce != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_ce)); exit(1); } } while(0)

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float cta_sum_256(float v) {
    __shared__ float wp[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) wp[wid] = v;
    __syncthreads();
    if (wid == 0) {
        v = (lane < 8) ? wp[lane] : 0.f;
        v = warp_sum(v);
    }
    return v;
}

__global__ void reduce_nondet_atomic(const float4* __restrict__ x, float* __restrict__ out, size_t n4) {
    float v = 0.f;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
        float4 f = x[i];
        v += (f.x + f.y) + (f.z + f.w);
    }
    v = cta_sum_256(v);
    if (threadIdx.x == 0) atomicAdd(out, v);
}

__global__ void reduce_det_stage1(const float4* __restrict__ x, float* __restrict__ partial, size_t n4) {
    float v = 0.f;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
        float4 f = x[i];
        v += (f.x + f.y) + (f.z + f.w);
    }
    v = cta_sum_256(v);
    if (threadIdx.x == 0) partial[blockIdx.x] = v;
}

__global__ void reduce_det_stage2(const float* __restrict__ partial, float* __restrict__ out, int m) {
    float v = 0.f;
    for (int i = threadIdx.x; i < m; i += blockDim.x) v += partial[i];
    v = cta_sum_256(v);
    if (threadIdx.x == 0) *out = v;
}

__global__ void reduce_det_singlepass(const float4* __restrict__ x, float* __restrict__ partial,
                                      unsigned int* __restrict__ done_cnt, float* __restrict__ out, size_t n4) {
    float v = 0.f;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
        float4 f = x[i];
        v += (f.x + f.y) + (f.z + f.w);
    }
    v = cta_sum_256(v);
    __shared__ bool is_last;
    if (threadIdx.x == 0) {
        partial[blockIdx.x] = v;
        __threadfence();
        unsigned int ticket = atomicAdd(done_cnt, 1u);
        is_last = (ticket == (unsigned int)(gridDim.x - 1));
    }
    __syncthreads();
    if (is_last) {
        float s = 0.f;
        for (int i = threadIdx.x; i < (int)gridDim.x; i += blockDim.x) s += partial[i];
        s = cta_sum_256(s);
        if (threadIdx.x == 0) { *out = s; *done_cnt = 0u; }
    }
}

template <typename Fn>
static float median_ms(Fn fn, int warmup = 5, int trials = 15) {
    for (int i = 0; i < warmup; ++i) fn();
    CHECK(cudaDeviceSynchronize());
    std::vector<float> ts(trials);
    cudaEvent_t s, e; CHECK(cudaEventCreate(&s)); CHECK(cudaEventCreate(&e));
    for (int t = 0; t < trials; ++t) {
        CHECK(cudaEventRecord(s)); fn(); CHECK(cudaEventRecord(e)); CHECK(cudaEventSynchronize(e));
        CHECK(cudaEventElapsedTime(&ts[t], s, e));
    }
    CHECK(cudaEventDestroy(s)); CHECK(cudaEventDestroy(e));
    std::sort(ts.begin(), ts.end());
    return ts[trials / 2];
}

int main() {
    const size_t N = 1ULL << 26;
    const size_t N4 = N / 4;
    const int GRID = 148 * 8;
    std::vector<float> h_x(N);
    double ref = 0.0;
    for (size_t i = 0; i < N; ++i) {
        float val = ((i % 7) - 3) * 0.125f + 1e-4f * (float)(i & 15);
        h_x[i] = val;
        ref += (double)val;
    }
    float *d_x = nullptr, *d_part = nullptr, *d_out = nullptr;
    unsigned int* d_cnt = nullptr;
    CHECK(cudaMalloc(&d_x, N * sizeof(float)));
    CHECK(cudaMalloc(&d_part, GRID * sizeof(float)));
    CHECK(cudaMalloc(&d_out, sizeof(float)));
    CHECK(cudaMalloc(&d_cnt, sizeof(unsigned int)));
    CHECK(cudaMemcpy(d_x, h_x.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemset(d_cnt, 0, sizeof(unsigned int)));

    auto check_bitexact = [&](const char* name, auto run) {
        uint32_t first_bits = 0; int diffs = 0; float val = 0.f;
        for (int r = 0; r < 10; ++r) {
            run(); CHECK(cudaDeviceSynchronize());
            CHECK(cudaMemcpy(&val, d_out, sizeof(float), cudaMemcpyDeviceToHost));
            uint32_t bits = 0; memcpy(&bits, &val, 4);
            if (r == 0) first_bits = bits; else if (bits != first_bits) diffs++;
        }
        printf("  [bit-check] %-26s val=%.6f (ref=%.6f) diffs_across_10_runs=%d\n", name, val, ref, diffs);
    };

    check_bitexact("nondet_float4_atomic", [&]() {
        CHECK(cudaMemsetAsync(d_out, 0, sizeof(float)));
        reduce_nondet_atomic<<<GRID, 256>>>((const float4*)d_x, d_out, N4);
    });
    check_bitexact("det_2kernel_tree", [&]() {
        reduce_det_stage1<<<GRID, 256>>>((const float4*)d_x, d_part, N4);
        reduce_det_stage2<<<1, 256>>>(d_part, d_out, GRID);
    });
    check_bitexact("det_singlepass_fence", [&]() {
        reduce_det_singlepass<<<GRID, 256>>>((const float4*)d_x, d_part, d_cnt, d_out, N4);
    });

    float ms_nondet = median_ms([&]() {
        CHECK(cudaMemsetAsync(d_out, 0, sizeof(float)));
        reduce_nondet_atomic<<<GRID, 256>>>((const float4*)d_x, d_out, N4);
    });
    float ms_2kern = median_ms([&]() {
        reduce_det_stage1<<<GRID, 256>>>((const float4*)d_x, d_part, N4);
        reduce_det_stage2<<<1, 256>>>(d_part, d_out, GRID);
    });
    float ms_1pass = median_ms([&]() {
        reduce_det_singlepass<<<GRID, 256>>>((const float4*)d_x, d_part, d_cnt, d_out, N4);
    });
    double bytes = (double)N * 4.0;
    printf("\n=== Fair Determinism Overhead (N=2^26 FP32 = 256.0 MiB, grid=%d) ===\n", GRID);
    printf("  nondet_float4_atomic : %.4f ms  %7.1f GB/s  (1.000x)\n", ms_nondet, bytes / (ms_nondet * 1e6));
    printf("  det_2kernel_tree     : %.4f ms  %7.1f GB/s  (%.3fx, %+.1f%%)\n", ms_2kern, bytes / (ms_2kern * 1e6), ms_2kern / ms_nondet, (ms_2kern / ms_nondet - 1.0) * 100.0);
    printf("  det_singlepass_fence : %.4f ms  %7.1f GB/s  (%.3fx, %+.1f%%)\n", ms_1pass, bytes / (ms_1pass * 1e6), ms_1pass / ms_nondet, (ms_1pass / ms_nondet - 1.0) * 100.0);

    CHECK(cudaFree(d_x)); CHECK(cudaFree(d_part)); CHECK(cudaFree(d_out)); CHECK(cudaFree(d_cnt));
    return 0;
}

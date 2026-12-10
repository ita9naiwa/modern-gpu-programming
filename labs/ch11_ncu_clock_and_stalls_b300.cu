// ch11_ncu_clock_and_stalls_b300.cu
// Pass C1 (Rank 1): Workloads for ncu --clock-control base vs none distortion
// and real B300 WarpStateStats before/after case studies.
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

#define CHECK(x) do { cudaError_t _ce = (x); if (_ce != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_ce)); exit(1); } } while(0)

__global__ void copy_strided_kernel(const float* __restrict__ in, float* __restrict__ out, size_t n) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = tid; i < n; i += stride) {
        out[i] = in[(i * 32) & (n - 1)];
    }
}

__global__ void copy_coalesced_kernel(const float4* __restrict__ in, float4* __restrict__ out, size_t n4) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = tid; i < n4; i += stride) out[i] = in[i];
}

template <bool SWIZZLE>
__global__ void transpose_kernel(const float* __restrict__ in, float* __restrict__ out, int N) {
    __shared__ float tile[32][32];
    int x = blockIdx.x * 32 + threadIdx.x;
    int y = blockIdx.y * 32 + threadIdx.y;
    int c_in = SWIZZLE ? (threadIdx.x ^ threadIdx.y) : threadIdx.x;
    tile[threadIdx.y][c_in] = in[y * N + x];
    __syncthreads();
    int ox = blockIdx.y * 32 + threadIdx.x;
    int oy = blockIdx.x * 32 + threadIdx.y;
    int c_out = SWIZZLE ? (threadIdx.y ^ threadIdx.x) : threadIdx.y;
    out[oy * N + ox] = tile[threadIdx.x][c_out];
}

template <typename Fn>
static float median_ms(Fn fn, int warmup = 3, int trials = 9) {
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

int main(int argc, char** argv) {
    const char* only = (argc > 2 && strcmp(argv[1], "--only") == 0) ? argv[2] : "all";
    const size_t N_COPY = 1ULL << 26;
    const int N_TR = 4096;
    const int N_GEMM = 4096;

    if (strcmp(only, "all") == 0 || strcmp(only, "copy_strided") == 0 || strcmp(only, "copy_coalesced") == 0) {
        float *d_in = nullptr, *d_out = nullptr;
        CHECK(cudaMalloc(&d_in, N_COPY * sizeof(float)));
        CHECK(cudaMalloc(&d_out, N_COPY * sizeof(float)));
        CHECK(cudaMemset(d_in, 1, N_COPY * sizeof(float)));
        if (strcmp(only, "all") == 0 || strcmp(only, "copy_strided") == 0) {
            if (strcmp(only, "all") == 0) {
                float ms = median_ms([&]() { copy_strided_kernel<<<148 * 8, 256>>>(d_in, d_out, N_COPY); });
                printf("cudaEvent copy_strided   : %.4f ms (%.1f GB/s)\n", ms, (2.0 * N_COPY * 4) / (ms * 1e6));
            } else {
                copy_strided_kernel<<<148 * 8, 256>>>(d_in, d_out, N_COPY); CHECK(cudaDeviceSynchronize());
            }
        }
        if (strcmp(only, "all") == 0 || strcmp(only, "copy_coalesced") == 0) {
            if (strcmp(only, "all") == 0) {
                float ms = median_ms([&]() { copy_coalesced_kernel<<<148 * 8, 256>>>((const float4*)d_in, (float4*)d_out, N_COPY / 4); });
                printf("cudaEvent copy_coalesced : %.4f ms (%.1f GB/s)\n", ms, (2.0 * N_COPY * 4) / (ms * 1e6));
            } else {
                copy_coalesced_kernel<<<148 * 8, 256>>>((const float4*)d_in, (float4*)d_out, N_COPY / 4); CHECK(cudaDeviceSynchronize());
            }
        }
        CHECK(cudaFree(d_in)); CHECK(cudaFree(d_out));
    }

    if (strcmp(only, "all") == 0 || strcmp(only, "transpose_naive") == 0 || strcmp(only, "transpose_swizzled") == 0) {
        float *d_in = nullptr, *d_out = nullptr;
        CHECK(cudaMalloc(&d_in, (size_t)N_TR * N_TR * sizeof(float)));
        CHECK(cudaMalloc(&d_out, (size_t)N_TR * N_TR * sizeof(float)));
        CHECK(cudaMemset(d_in, 1, (size_t)N_TR * N_TR * sizeof(float)));
        dim3 grid(N_TR / 32, N_TR / 32), block(32, 32);
        if (strcmp(only, "all") == 0 || strcmp(only, "transpose_naive") == 0) {
            if (strcmp(only, "all") == 0) {
                float ms = median_ms([&]() { transpose_kernel<false><<<grid, block>>>(d_in, d_out, N_TR); });
                printf("cudaEvent transpose_naive    : %.4f ms (%.1f GB/s)\n", ms, (2.0 * N_TR * N_TR * 4) / (ms * 1e6));
            } else {
                transpose_kernel<false><<<grid, block>>>(d_in, d_out, N_TR); CHECK(cudaDeviceSynchronize());
            }
        }
        if (strcmp(only, "all") == 0 || strcmp(only, "transpose_swizzled") == 0) {
            if (strcmp(only, "all") == 0) {
                float ms = median_ms([&]() { transpose_kernel<true><<<grid, block>>>(d_in, d_out, N_TR); });
                printf("cudaEvent transpose_swizzled : %.4f ms (%.1f GB/s)\n", ms, (2.0 * N_TR * N_TR * 4) / (ms * 1e6));
            } else {
                transpose_kernel<true><<<grid, block>>>(d_in, d_out, N_TR); CHECK(cudaDeviceSynchronize());
            }
        }
        CHECK(cudaFree(d_in)); CHECK(cudaFree(d_out));
    }

    if (strcmp(only, "all") == 0 || strcmp(only, "gemm_bf16") == 0) {
        __nv_bfloat16 *A, *B, *C;
        size_t sz = (size_t)N_GEMM * N_GEMM * sizeof(__nv_bfloat16);
        CHECK(cudaMalloc(&A, sz)); CHECK(cudaMalloc(&B, sz)); CHECK(cudaMalloc(&C, sz));
        CHECK(cudaMemset(A, 0, sz)); CHECK(cudaMemset(B, 0, sz)); CHECK(cudaMemset(C, 0, sz));
        cublasHandle_t h; cublasCreate(&h);
        float alpha = 1.f, beta = 0.f;
        auto run_g = [&]() {
            cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, N_GEMM, N_GEMM, N_GEMM,
                         &alpha, A, CUDA_R_16BF, N_GEMM, B, CUDA_R_16BF, N_GEMM,
                         &beta, C, CUDA_R_16BF, N_GEMM, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        };
        if (strcmp(only, "all") == 0) {
            float ms = median_ms(run_g);
            double tflops = (2.0 * N_GEMM * N_GEMM * N_GEMM) / (ms * 1e9);
            printf("cudaEvent gemm_bf16_4096     : %.4f ms (%.1f TFLOP/s)\n", ms, tflops);
        } else {
            run_g(); CHECK(cudaDeviceSynchronize());
        }
        cublasDestroy(h); CHECK(cudaFree(A)); CHECK(cudaFree(B)); CHECK(cudaFree(C));
    }
    return 0;
}

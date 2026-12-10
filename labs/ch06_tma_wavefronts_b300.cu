// ch06_tma_wavefronts_b300.cu
// Pass C1 (Rank 6): B300 hardware ncu shared-memory wavefront verification
// (stride sweep s=1..33 + broadcast, plus 256 B-row Swizzle<3,3,3> vs Swizzle<3,3,4> pitfall).
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <cstdint>

#define CHECK(x) do { cudaError_t _ce = (x); if (_ce != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_ce)); exit(1); } } while(0)

__global__ void smem_stride_kernel(uint32_t* out, int stride, int broadcast) {
    __shared__ uint32_t s[8192];
    for (int i = threadIdx.x; i < 8192; i += blockDim.x) s[i] = i;
    __syncthreads();
    int lane = threadIdx.x & 31;
    int idx = broadcast ? 0 : ((lane * stride) & 8191);
    uint32_t acc = 0;
    #pragma unroll 1
    for (int it = 0; it < 256; ++it) {
        acc += s[(idx + (it & 31)) & 8191];
    }
    if (acc == 0xdeadbeefu) out[blockIdx.x * blockDim.x + threadIdx.x] = acc;
}

template <int SHIFT>
__global__ void smem_swizzle_256b_kernel(uint32_t* out) {
    __shared__ alignas(128) uint32_t s[32 * 64]; // 32 rows x 256 B (64 u32/row) = 8 KiB
    for (int i = threadIdx.x; i < 32 * 64; i += blockDim.x) s[i] = i;
    __syncthreads();
    int lane = threadIdx.x & 31;
    int row = lane;
    uint32_t acc = 0;
    #pragma unroll 1
    for (int it = 0; it < 256; ++it) {
        int col_u32 = (it & 3) * 4;
        uint32_t byte_addr = (uint32_t)(row * 256 + col_u32 * 4);
        uint32_t swz_bits = (byte_addr >> SHIFT) & 0x70u;
        uint32_t phys_byte = byte_addr ^ swz_bits;
        acc += s[phys_byte >> 2];
    }
    if (acc == 0xdeadbeefu) out[blockIdx.x * blockDim.x + threadIdx.x] = acc;
}

int main(int argc, char** argv) {
    const char* mode = (argc > 2 && strcmp(argv[1], "--only") == 0) ? argv[2] : "all";
    uint32_t* d_out = nullptr;
    CHECK(cudaMalloc(&d_out, 148 * 256 * sizeof(uint32_t)));

    if (strcmp(mode, "all") == 0 || strncmp(mode, "stride_", 7) == 0) {
        const int strides[] = {1, 2, 3, 4, 8, 16, 17, 32, 33};
        for (int s : strides) {
            char tag[32]; snprintf(tag, sizeof(tag), "stride_%d", s);
            if (strcmp(mode, "all") == 0 || strcmp(mode, tag) == 0) {
                smem_stride_kernel<<<148, 256>>>(d_out, s, 0);
                CHECK(cudaDeviceSynchronize());
                printf("RAN %s\n", tag);
            }
        }
    }
    if (strcmp(mode, "all") == 0 || strcmp(mode, "broadcast") == 0) {
        smem_stride_kernel<<<148, 256>>>(d_out, 0, 1);
        CHECK(cudaDeviceSynchronize());
        printf("RAN broadcast\n");
    }
    if (strcmp(mode, "all") == 0 || strcmp(mode, "swz333") == 0) {
        smem_swizzle_256b_kernel<3><<<148, 256>>>(d_out);
        CHECK(cudaDeviceSynchronize());
        printf("RAN swz333 (256B-row Swizzle<3,3,3>)\n");
    }
    if (strcmp(mode, "all") == 0 || strcmp(mode, "swz334") == 0) {
        smem_swizzle_256b_kernel<4><<<148, 256>>>(d_out);
        CHECK(cudaDeviceSynchronize());
        printf("RAN swz334 (256B-row Swizzle<3,3,4>)\n");
    }
    CHECK(cudaFree(d_out));
    return 0;
}

// ch02_stride_pair_b300.cu : Chapter 2, section 8 paired stride test on B300.
//
// Two runs read the same useful data (2^26 floats = 256 MiB) with stride 1 and stride 8 (in floats).
// Stride 1 reads a dense array (footprint 256 MiB). Stride 8 reads every 8th float of a 2 GiB array,
// so each useful float uses its own 32 B sector. Compare the time with the DRAM bytes of the ncu counters:
//   ncu --metrics dram__bytes_read.sum,lts__t_bytes.sum,l1tex__t_bytes.sum --launch-count 1 ./ch02_stride_pair_b300 8
//
// Build and run on B300 (primary GPU):
//   nvcc -O3 -std=c++17 -arch=sm_103a ch02_stride_pair_b300.cu -o pair
//   for k in 1 2 3; do ./pair 1; ./pair 8; done
// The median is over 10 timed calls per process. Times under ncu are not valid (ncu lowers the SM clock).
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <vector>
#include <cuda_runtime.h>

__global__ void read_stride(const float* __restrict__ x, size_t useful, int s, float* sink) {
    size_t t = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    size_t step = (size_t)gridDim.x * blockDim.x;
    float acc = 0.f;
    for (; t < useful; t += step) acc += x[t * (size_t)s];
    if (acc == 1.2345e30f) sink[0] = acc;   // data-dependent guard: never true for zero-filled input
}

int main(int argc, char** argv) {
    int s = argc > 1 ? atoi(argv[1]) : 1;
    const size_t useful = (size_t)1 << 26;              // 2^26 floats = 256 MiB of useful bytes
    const size_t footprint_elems = useful * s;          // span of addresses touched
    float *x = nullptr, *sink = nullptr;
    cudaMalloc(&x, footprint_elems * sizeof(float));
    cudaMalloc(&sink, sizeof(float));
    cudaMemset(x, 0, footprint_elems * sizeof(float));
    cudaMemset(sink, 0, sizeof(float));
    const int threads = 256, blocks = 4096;
    for (int w = 0; w < 2; w++) read_stride<<<blocks, threads>>>(x, useful, s, sink);
    cudaDeviceSynchronize();
    std::vector<float> ms;
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    for (int k = 0; k < 10; k++) {
        cudaEventRecord(a);
        read_stride<<<blocks, threads>>>(x, useful, s, sink);
        cudaEventRecord(b); cudaEventSynchronize(b);
        float t = 0; cudaEventElapsedTime(&t, a, b); ms.push_back(t);
    }
    std::sort(ms.begin(), ms.end());
    double med = ms[ms.size() / 2];
    double useful_bytes = (double)useful * 4.0;
    printf("stride=%d useful=%.1f MiB footprint=%.1f MiB median=%.4f ms useful=%.1f GB/s (min %.4f, max %.4f) err=%s\n",
           s, useful_bytes / 1048576.0, footprint_elems * 4.0 / 1048576.0, med,
           useful_bytes / (med * 1e-3) / 1e9, ms.front(), ms.back(), cudaGetErrorString(cudaGetLastError()));
    cudaFree(x); cudaFree(sink);
    return 0;
}

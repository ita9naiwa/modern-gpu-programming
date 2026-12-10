// ch11_sanitizer_cases_b300.cu -- the compute-sanitizer cases of chapter 11 (sanitizer_cases.cu / scale_test / scale_fixed.cu) as one runnable program.
// Written for this book; the kernels `scale`, `shift` and the missing-memset accumulate are the ones printed in ch11.
// verified on NVIDIA B300 (cc 10.3): build  nvcc -O1 -lineinfo -arch=sm_103a ch11_sanitizer_cases_b300.cu -o ch11_sanitizer_cases
// run   ./ch11_sanitizer_cases <scale_bug|scale_fixed|shift_bug|shift_fixed|acc_bug|acc_fixed> [n]
//       compute-sanitizer --tool memcheck|racecheck|initcheck|synccheck ./ch11_sanitizer_cases <case> [n]
// Logs: the B300 run record of the chapter
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); return 1; } } while (0)

// (1) memcheck: guard missing -> n=1000, block=256: 24 threads of the last block write out of bounds
__global__ void scale(float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    /* if (i < n) */  x[i] *= 2.f;                 // <- guard missing
}
__global__ void scale_fixed(float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= 2.f;                        // guard stops the 24 out-of-bounds writes
}
// (2) racecheck: no barrier between the write and the neighbour's read (RAW hazard)
__global__ void shift(const float* in, float* out) {
    __shared__ float s[256];
    s[threadIdx.x] = in[threadIdx.x];             // write
    /* __syncthreads(); */                         // <- missing
    out[threadIdx.x] = s[(threadIdx.x + 1) % 256]; // read of a cell written by another thread
}
__global__ void shift_fixed(const float* in, float* out) {
    __shared__ float s[256];
    s[threadIdx.x] = in[threadIdx.x];
    __syncthreads();
    out[threadIdx.x] = s[(threadIdx.x + 1) % 256];
}
// (3) initcheck: cudaMalloc buffer accumulated with += without cudaMemset
__global__ void accumulate(float* acc, const float* x, int rows, int cols) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows) { float s = 0.f; for (int c = 0; c < cols; ++c) s += x[(size_t)r * cols + c]; acc[r] += s; }
}

int main(int argc, char** argv) {
    const char* cs = argc > 1 ? argv[1] : "scale_bug";
    int n = argc > 2 ? atoi(argv[2]) : 1000;
    cudaStream_t stream; CK(cudaStreamCreate(&stream));
    if (!strncmp(cs, "scale", 5)) {
        float* x; CK(cudaMalloc(&x, n * sizeof(float)));
        float* h = (float*)malloc(n * sizeof(float)); for (int i = 0; i < n; ++i) h[i] = 1.f;
        CK(cudaMemcpy(x, h, n * sizeof(float), cudaMemcpyHostToDevice));
        int grid = (n + 255) / 256;
        if (!strcmp(cs, "scale_bug")) scale<<<grid, 256>>>(x, n); else scale_fixed<<<grid, 256>>>(x, n);
        CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(h, x, n * sizeof(float), cudaMemcpyDeviceToHost));
        int bad = 0; for (int i = 0; i < n; ++i) bad += (h[i] != 2.f);
        printf("%s n=%d: %d of %d elements != 2.0 -> %s\n", cs, n, bad, n, bad ? "FAIL" : "PASS");
        return bad != 0;
    }
    if (!strncmp(cs, "shift", 5)) {
        float *in, *out; CK(cudaMalloc(&in, 256 * 4)); CK(cudaMalloc(&out, 256 * 4));
        float h[256]; for (int i = 0; i < 256; ++i) h[i] = (float)i;
        CK(cudaMemcpy(in, h, sizeof h, cudaMemcpyHostToDevice));
        if (!strcmp(cs, "shift_bug")) shift<<<1, 256>>>(in, out); else shift_fixed<<<1, 256>>>(in, out);
        CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(h, out, sizeof h, cudaMemcpyDeviceToHost));
        int bad = 0; for (int i = 0; i < 256; ++i) bad += (h[i] != (float)((i + 1) % 256));
        printf("%s: %d of 256 elements differ from out[i]=in[(i+1)%%256] -> %s (the racy kernel may still print PASS: a race is not a guaranteed wrong value)\n", cs, bad, bad ? "FAIL" : "PASS");
        return bad != 0;
    }
    if (!strncmp(cs, "acc", 3)) {
        int rows = 1024, cols = 64;
        float *acc, *x; CK(cudaMalloc(&acc, rows * 4)); CK(cudaMalloc(&x, (size_t)rows * cols * 4));
        float* h = (float*)malloc((size_t)rows * cols * 4); for (int i = 0; i < rows * cols; ++i) h[i] = 1.f;
        CK(cudaMemcpy(x, h, (size_t)rows * cols * 4, cudaMemcpyHostToDevice));
        if (!strcmp(cs, "acc_fixed")) CK(cudaMemsetAsync(acc, 0, rows * sizeof(float), stream));   // the line the chapter's fix adds
        accumulate<<<(rows + 255) / 256, 256, 0, stream>>>(acc, x, rows, cols);
        CK(cudaGetLastError()); CK(cudaStreamSynchronize(stream));
        CK(cudaMemcpy(h, acc, rows * 4, cudaMemcpyDeviceToHost));
        int bad = 0; for (int i = 0; i < rows; ++i) bad += (h[i] != (float)cols);
        printf("%s: %d of %d rows != %d -> %s\n", cs, bad, rows, cols, bad ? "FAIL" : "PASS");
        return bad != 0;
    }
    printf("unknown case %s\n", cs); return 2;
}

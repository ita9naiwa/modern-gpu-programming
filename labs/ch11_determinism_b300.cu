// ch11_determinism_b300.cu -- chapter 11 sections "determinism" (sum_atomic vs sum_block_tree) and "timing with cudaEvent" as one runnable program.
// The two kernels are the ones printed in ch11 (B). The cudaEvent loop is the one printed in ch11 section "benchmark".
// verified on NVIDIA B300 (cc 10.3): build  nvcc -O3 -lineinfo -arch=sm_103a ch11_determinism_b300.cu -o ch11_determinism
// run   ./ch11_determinism [n=16777216] [runs=20]
// Output: number of distinct result bit patterns over `runs` runs per kernel (atomic: expected > 1, tree: expected exactly 1), CPU double oracle, ms/iter.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <set>
#include <vector>
#include <cuda_runtime.h>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

// (A) non-deterministic: every thread float-atomicAdds into the same address
__global__ void sum_atomic(const float* x, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(out, x[i]);
}

// (B) deterministic: fixed tree inside a block, every block writes its own slot
__global__ void sum_block_tree(const float* x, float* partial, int n) {
    __shared__ float s[256];
    int i = blockIdx.x * 256 + threadIdx.x;
    s[threadIdx.x] = (i < n) ? x[i] : 0.f;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {        // fixed pairwise order
        if (threadIdx.x < off) s[threadIdx.x] += s[threadIdx.x + off];
        __syncthreads();
    }
    if (threadIdx.x == 0) partial[blockIdx.x] = s[0];   // no atomic: each block writes its own slot
}

static unsigned bits(float f) { unsigned u; memcpy(&u, &f, 4); return u; }

int main(int argc, char** argv) {
    int n = argc > 1 ? atoi(argv[1]) : (1 << 24), runs = argc > 2 ? atoi(argv[2]) : 20;
    std::vector<float> h(n); double ref = 0; unsigned long long s = 12345;
    for (int i = 0; i < n; ++i) { s = s * 6364136223846793005ULL + 1442695040888963407ULL; h[i] = ((s >> 40) / 16777216.0f) * 2.f - 1.f; ref += h[i]; }
    float *x, *out, *partial; int nb = (n + 255) / 256;
    CK(cudaMalloc(&x, (size_t)n * 4)); CK(cudaMalloc(&out, 4)); CK(cudaMalloc(&partial, nb * 4));
    CK(cudaMemcpy(x, h.data(), (size_t)n * 4, cudaMemcpyHostToDevice));
    std::set<unsigned> A, Bs; std::vector<float> hp(nb);
    for (int r = 0; r < runs; ++r) {
        float a; CK(cudaMemset(out, 0, 4)); sum_atomic<<<nb, 256>>>(x, out, n); CK(cudaMemcpy(&a, out, 4, cudaMemcpyDeviceToHost)); A.insert(bits(a));
        sum_block_tree<<<nb, 256>>>(x, partial, n); CK(cudaMemcpy(hp.data(), partial, nb * 4, cudaMemcpyDeviceToHost));
        float t = 0; for (int b = 0; b < nb; ++b) t += hp[b];             // stage 2: fixed order on the host
        Bs.insert(bits(t));
        if (r < 3) printf("run %d: atomic=%.6f (0x%08x)  tree=%.6f (0x%08x)  double oracle=%.6f\n", r, a, bits(a), t, bits(t), ref);
    }
    printf("n=%d runs=%d: distinct bit patterns: sum_atomic=%zu  sum_block_tree=%zu\n", n, runs, A.size(), Bs.size());
    // timing, chapter-style: warm-up, then a back-to-back loop between two events
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    for (int k = 0; k < 2; ++k) {
        int iters = 100; float ms;
        for (int w = 0; w < 10; ++w) { if (k == 0) { cudaMemset(out, 0, 4); sum_atomic<<<nb, 256>>>(x, out, n); } else sum_block_tree<<<nb, 256>>>(x, partial, n); }
        cudaDeviceSynchronize();
        cudaEventRecord(a);
        for (int i = 0; i < iters; ++i) { if (k == 0) sum_atomic<<<nb, 256>>>(x, out, n); else sum_block_tree<<<nb, 256>>>(x, partial, n); }
        cudaEventRecord(b); cudaEventSynchronize(b); cudaEventElapsedTime(&ms, a, b);
        printf("%-15s %.4f ms/iter (n=%d fp32, %d iters, read %.1f MB/iter -> %.0f GB/s)\n", k == 0 ? "sum_atomic" : "sum_block_tree", ms / iters, n, iters, n * 4 / 1e6, n * 4.0 / (ms / iters * 1e-3) / 1e9);
    }
    bool ok = Bs.size() == 1;                         // the tree sum must give exactly one bit pattern
    double tv = 0; { float f; unsigned u = *Bs.begin(); memcpy(&f, &u, 4); tv = f; }
    double err = fabs(tv - ref);
    printf("tree result vs double oracle: abs err %.3e (oracle %.6f)\n", err, ref);
    ok = ok && err < 1e-1;
    printf("%s\n", ok ? "PASS (tree deterministic, matches oracle)" : "FAIL");
    return ok ? 0 : 1;
}

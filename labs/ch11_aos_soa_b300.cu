// ch11_aos_soa_b300.cu -- chapter 11 practice "AoS vs SoA": get_x (array of structs) and get_x_soa (one array per field), timed and ready for ncu.
// The two kernels are the ones printed in ch11 (get_x.cu, get_x_soa.cu). The host code is written for this book.
// verified on NVIDIA B300 (cc 10.3): build  nvcc -O3 -lineinfo -arch=sm_103a ch11_aos_soa_b300.cu -o ch11_aos_soa
// run   ./ch11_aos_soa [n=67108864]     profile: ncu --kernel-name regex:get_x --launch-skip 1 --launch-count 2 --set full ./ch11_aos_soa
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

struct Particle { float x, y, z; };          // 12 B

__global__ void get_x(const Particle* p, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = p[i].x;               // one field read, written to a contiguous array
}
// one array per field: px[i] is 4 B apart in lane order -> 128 B contiguous, 4 sectors
__global__ void get_x_soa(const float* __restrict__ px, float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = px[i];
}

template <class F> static void timeit(const char* name, F launch, double useful_bytes, double touched_bytes) {
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    for (int w = 0; w < 5; ++w) launch();
    CK(cudaDeviceSynchronize());
    std::vector<float> t;
    for (int k = 0; k < 11; ++k) { cudaEventRecord(a); for (int i = 0; i < 20; ++i) launch(); cudaEventRecord(b); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms, a, b); t.push_back(ms / 20 * 1000); }
    std::sort(t.begin(), t.end());
    printf("%-10s median %.1f us [min %.1f, max %.1f] (11 trials x 20 launches)  useful %.0f MB -> %.0f GB/s useful; sectors touched ~%.0f MB -> %.0f GB/s\n", name, t[5], t[0], t[10],
           useful_bytes / 1e6, useful_bytes / (t[5] * 1e-6) / 1e9, touched_bytes / 1e6, touched_bytes / (t[5] * 1e-6) / 1e9);
}

int main(int argc, char** argv) {
    int n = argc > 1 ? atoi(argv[1]) : (1 << 26);
    std::vector<Particle> hp(n); std::vector<float> hx(n);
    for (int i = 0; i < n; ++i) { hp[i] = {(float)(i % 1000), 1.f, 2.f}; hx[i] = hp[i].x; }
    Particle* p; float *px, *o1, *o2;
    CK(cudaMalloc(&p, (size_t)n * sizeof(Particle))); CK(cudaMalloc(&px, (size_t)n * 4)); CK(cudaMalloc(&o1, (size_t)n * 4)); CK(cudaMalloc(&o2, (size_t)n * 4));
    CK(cudaMemcpy(p, hp.data(), (size_t)n * sizeof(Particle), cudaMemcpyHostToDevice)); CK(cudaMemcpy(px, hx.data(), (size_t)n * 4, cudaMemcpyHostToDevice));
    int grid = (n + 255) / 256;
    get_x<<<grid, 256>>>(p, o1, n); get_x_soa<<<grid, 256>>>(px, o2, n); CK(cudaDeviceSynchronize());   // launches 0 and 1: ncu --launch-skip 0 profiles these
    std::vector<float> r1(n), r2(n);
    CK(cudaMemcpy(r1.data(), o1, (size_t)n * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(r2.data(), o2, (size_t)n * 4, cudaMemcpyDeviceToHost));
    int bad = 0; for (int i = 0; i < n; ++i) bad += (r1[i] != hx[i]) + (r2[i] != hx[i]);
    printf("n=%d particles: mismatches vs CPU oracle = %d\n", n, bad);
    // AoS reads whole 12 B stride: every 32 B sector holding an x is fetched -> touches the whole 12*n bytes; SoA touches 4*n.
    timeit("get_x", [&] { get_x<<<grid, 256>>>(p, o1, n); }, 8.0 * n, 12.0 * n + 4.0 * n);
    timeit("get_x_soa", [&] { get_x_soa<<<grid, 256>>>(px, o2, n); }, 8.0 * n, 8.0 * n);
    printf("%s\n", bad ? "FAIL" : "PASS");
    return bad != 0;
}

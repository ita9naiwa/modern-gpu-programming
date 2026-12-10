
// one block (256 threads) per row; bf16 handled as raw 16-bit (bf16 -> float32 is a 16-bit left shift)
__device__ __forceinline__ float bf2f(unsigned short u) { return __uint_as_float(((unsigned)u) << 16); }
__device__ __forceinline__ unsigned short f2bf(float f) {          // round to nearest even
    unsigned u = __float_as_uint(f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (unsigned short)(u >> 16);
}
extern "C" __global__ void add_rmsnorm(const unsigned short* __restrict__ X, const unsigned short* __restrict__ R,
                                       const unsigned short* __restrict__ W, unsigned short* __restrict__ Y,
                                       unsigned short* __restrict__ H, int D, float eps) {
    __shared__ float warp_sums[8];
    const int row = blockIdx.x, t = threadIdx.x;
    const size_t base = (size_t)row * D;
    float h[16];                         // D = 4096 -> 16 elements per thread, kept in registers
    float ss = 0.f;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        int c = k * 256 + t;             // coalesced: lane t reads consecutive 16-bit words
        float v = bf2f(f2bf(bf2f(X[base + c]) + bf2f(R[base + c])));   // h rounded to bf16 first, like the Triton kernel
        h[k] = v; ss += v * v;
        H[base + c] = f2bf(v);
    }
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);   // warp reduction
    if ((t & 31) == 0) warp_sums[t >> 5] = ss;
    __syncthreads();                                                                         // block reduction
    float tot = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) tot += warp_sums[i];
    float rstd = 1.0f / sqrtf(tot / D + eps);
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        int c = k * 256 + t;
        Y[base + c] = f2bf(h[k] * rstd * bf2f(W[c]));
    }
}

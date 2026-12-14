// ch12_nccl_allreduce_b300.cu -- Chapter 14 NCCL blocks as a complete multi-GPU program (one process per rank):
//   (1) ncclAllReduce on a stream + ncclGroupStart/End with two collectives   (ch12 section "NCCL")
//   (2) the same collective captured with a kernel into a CUDA graph and replayed (ch12 section "CUDA Graph + NCCL")
// The code in those two blocks is reproduced in the sections marked BLOCK; the rest (bootstrap, init, checks, timing) is written for this book.
// Verified on four B300 GPUs with NCCL 2.29.7. Use one process per visible GPU and a fresh UID file.
// build  nvcc -O2 -arch=sm_103a -I$NCCL/include ch12_nccl_allreduce_b300.cu -o ch12_nccl_allreduce -L$NCCL/lib -l:libnccl.so.2
// run    for r in 0 1 2 3; do ./ch12_nccl_allreduce $r 4 /tmp/nccl_uid.bin & done; wait      # rank nranks uidfile
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>
#include <string>
#include <vector>
#include <algorithm>
#include <cmath>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <nccl.h>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)
#define NK(x) do { ncclResult_t r_ = (x); if (r_ != ncclSuccess) { printf("NCCL error %s at %s:%d\n", ncclGetErrorString(r_), __FILE__, __LINE__); exit(1); } } while (0)

__global__ void fillv(float* p, size_t n, float v) { size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; if (i < n) p[i] = v; }
__global__ void fillb(__nv_bfloat16* p, size_t n, float v) { size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; if (i < n) p[i] = __float2bfloat16(v); }
__global__ void decode_layer_kernel(__nv_bfloat16* p, size_t n) { size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; if (i < n) p[i] = __float2bfloat16(__bfloat162float(p[i]) + 1.f); }

static double maxdiff(const float* d, size_t n, float expect) {
    std::vector<float> h(n); CK(cudaMemcpy(h.data(), d, n * 4, cudaMemcpyDeviceToHost)); double m = 0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(h[i])) return INFINITY;
        m = std::max(m, (double)fabs(h[i] - expect));
    }
    return m;
}

int main(int argc, char** argv) {
    if (argc < 4) { printf("usage: %s rank nranks uidfile\n", argv[0]); return 2; }
    int rank = atoi(argv[1]), nranks = atoi(argv[2]); const char* uidfile = argv[3];
    int ndev = 0;
    CK(cudaGetDeviceCount(&ndev));
    if (rank < 0 || rank >= nranks || nranks > ndev) {
        fprintf(stderr, "Use one rank per visible GPU on a single node.\n");
        return 2;
    }
    CK(cudaSetDevice(rank));
    ncclUniqueId id;
    if (rank == 0) { NK(ncclGetUniqueId(&id)); std::string tmp = std::string(uidfile) + ".tmp"; FILE* f = fopen(tmp.c_str(), "wb"); fwrite(&id, sizeof id, 1, f); fclose(f); rename(tmp.c_str(), uidfile); }
    else { for (int t = 0; t < 600 && access(uidfile, R_OK); ++t) usleep(100000); FILE* f = fopen(uidfile, "rb"); if (!f || fread(&id, sizeof id, 1, f) != 1) return 3; fclose(f); }
    // ===== BLOCK: init (the chapter assumes the launcher has distributed ncclUniqueId)
    ncclComm_t comm;
    NK(ncclCommInitRank(&comm, nranks, id, rank));
    cudaStream_t stream; CK(cudaStreamCreate(&stream));
    size_t count = 1 << 26;                                  // 64 Mi floats = 256 MiB per rank
    float *sendbuf, *recvbuf;                                // device memory, count floats
    CK(cudaMalloc(&sendbuf, count * sizeof(float)));
    CK(cudaMalloc(&recvbuf, count * sizeof(float)));
    fillv<<<(count + 255) / 256, 256, 0, stream>>>(sendbuf, count, (float)(rank + 1));
    // ===== BLOCK (1): stream-ordered all-reduce
    NK(ncclAllReduce(sendbuf, recvbuf, count, ncclFloat, ncclSum, comm, stream));
    CK(cudaStreamSynchronize(stream));
    float expect = nranks * (nranks + 1) / 2.f;
    double e1 = maxdiff(recvbuf, count, expect);
    // ===== BLOCK (1b): two collectives started together with ncclGroupStart/End (in place)
    size_t n0 = 1 << 20, n1 = 1 << 22; float *g0 = sendbuf, *g1 = recvbuf;
    fillv<<<(n0 + 255) / 256, 256, 0, stream>>>(g0, n0, (float)(rank + 1)); fillv<<<(n1 + 255) / 256, 256, 0, stream>>>(g1, n1, 2.f * (rank + 1));
    NK(ncclGroupStart());
    NK(ncclAllReduce(g0, g0, n0, ncclFloat, ncclSum, comm, stream));
    NK(ncclAllReduce(g1, g1, n1, ncclFloat, ncclSum, comm, stream));
    NK(ncclGroupEnd());
    CK(cudaStreamSynchronize(stream));
    double e2 = std::max(maxdiff(g0, n0, expect), maxdiff(g1, n1, 2.f * expect));
    // Restore the original payload after the in-place grouped operation.
    fillv<<<(count + 255) / 256, 256, 0, stream>>>(sendbuf, count, (float)(rank + 1));
    // timing + bus bandwidth of block (1): 5 warm-up, 20 timed, busbw = 2(N-1)/N * bytes / t (nccl-tests definition)
    std::vector<float> t; cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    for (int w = 0; w < 5; ++w) NK(ncclAllReduce(sendbuf, recvbuf, count, ncclFloat, ncclSum, comm, stream));
    CK(cudaStreamSynchronize(stream));
    for (int k = 0; k < 20; ++k) { cudaEventRecord(a, stream); NK(ncclAllReduce(sendbuf, recvbuf, count, ncclFloat, ncclSum, comm, stream)); cudaEventRecord(b, stream); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms, a, b); t.push_back(ms); }
    std::sort(t.begin(), t.end());
    double bytes = count * 4.0, busf = 2.0 * (nranks - 1) / nranks;
    // ===== BLOCK (2): capture kernel + ncclAllReduce into a CUDA graph (NCCL >= 2.9 can be captured), replay
    size_t gn = 1 << 24; __nv_bfloat16* buf; CK(cudaMalloc(&buf, gn * 2));
    fillb<<<(gn + 255) / 256, 256, 0, stream>>>(buf, gn, (float)(rank + 1)); CK(cudaStreamSynchronize(stream));
    cudaGraph_t graph; cudaGraphExec_t exec;
    CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
      decode_layer_kernel<<<(gn + 255) / 256, 256, 0, stream>>>(buf, gn);         // stands for the hundreds of small decode kernels
      NK(ncclAllReduce(buf, buf, gn, ncclBfloat16, ncclSum, comm, stream));          // NCCL 2.9+ can be captured
    CK(cudaStreamEndCapture(stream, &graph));
    CK(cudaGraphInstantiate(&exec, graph, 0));
    // after one replay every element = sum_r (r+1+1) = sum(rank+2) over ranks
    CK(cudaGraphLaunch(exec, stream)); CK(cudaStreamSynchronize(stream));
    std::vector<__nv_bfloat16> hb(gn); CK(cudaMemcpy(hb.data(), buf, gn * 2, cudaMemcpyDeviceToHost));
    double gexp = 0; for (int r = 0; r < nranks; ++r) gexp += r + 2; double e3 = 0;
    for (size_t i = 0; i < gn; ++i) {
        const float result = __bfloat162float(hb[i]);
        if (!std::isfinite(result)) { e3 = INFINITY; break; }
        e3 = std::max(e3, std::abs(result - gexp));
    }
    std::vector<float> tg;
    for (int k = 0; k < 20; ++k) { fillb<<<(gn + 255) / 256, 256, 0, stream>>>(buf, gn, 1.f); cudaEventRecord(a, stream); cudaGraphLaunch(exec, stream); cudaEventRecord(b, stream); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms, a, b); tg.push_back(ms * 1000); }
    std::sort(tg.begin(), tg.end());
    bool ok = e1 == 0 && e2 == 0 && e3 == 0;
    printf("rank %d/%d gpu %d: allreduce fp32 256 MiB max|err|=%.1e; group(2 collectives) max|err|=%.1e; graph-captured kernel+allreduce bf16 max|err|=%.1e -> %s\n", rank, nranks, rank, e1, e2, e3, ok ? "PASS" : "FAIL");
    if (rank == 0)
        printf("rank 0 timing: allreduce fp32 %.0f MiB/rank x%d ranks: median %.3f ms [min %.3f, max %.3f] -> algbw %.1f GB/s, busbw %.1f GB/s (busbw = 2(N-1)/N*S/t) | CUDA-graph replay (kernel + allreduce bf16 %zu MiB) median %.1f us [min %.1f, max %.1f]\n",
               bytes / 1048576.0, nranks, t[10], t[0], t[19], bytes / (t[10] * 1e-3) / 1e9, busf * bytes / (t[10] * 1e-3) / 1e9, gn * 2 / 1048576, tg[10], tg[0], tg[19]);
    CK(cudaGraphExecDestroy(exec));
    CK(cudaGraphDestroy(graph));
    NK(ncclCommDestroy(comm));
    return ok ? 0 : 1;
}

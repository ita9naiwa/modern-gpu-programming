// ch14_nvshmem_ring_b300.cu -- the NVSHMEM `ring_put` example of Chapter 14 as a complete multi-GPU program (one process per PE).
// The kernel `ring_put` is the one printed in ch14 section "NVSHMEM"; init uses the UniqueID bootstrap (no MPI/PMI needed):
// rank 0 writes the nvshmemx_uniqueid_t to a file that the other ranks read (API: NVSHMEM docs, nvshmemx_init_attr + NVSHMEMX_INIT_WITH_UNIQUEID).
// Verified on four B300 GPUs with NVSHMEM 3.4.5. Use one process per visible GPU and a fresh UID file.
// build  nvcc -O2 -rdc=true -arch=sm_103a -I$NVSHMEM/include ch14_nvshmem_ring_b300.cu -o ch14_nvshmem_ring -L$NVSHMEM/lib -l:libnvshmem_host.so.3 -lnvshmem_device -lcuda
//        (NVSHMEM = site-packages/nvidia/nvshmem of the pip wheel; run with LD_LIBRARY_PATH=$NVSHMEM/lib)
// run    for r in 0 1 2 3; do ./ch14_nvshmem_ring $r 4 /tmp/uid.bin & done; wait      # rank nranks uidfile
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>
#include <vector>
#include <string>
#include <algorithm>
#include <cmath>
#include <cuda_runtime.h>
#include <nvshmem.h>
#include <nvshmemx.h>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

__global__ void ring_put(float* sym_buf, int n) {
    int me = nvshmem_my_pe(), npes = nvshmem_n_pes();
    int peer = (me + 1) % npes;                          // right neighbour in the ring
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        nvshmem_float_p(sym_buf + n + i, sym_buf[i], peer);   // write straight into the neighbour's symmetric heap, no host involved
    nvshmem_fence();                                     // order the remote writes (visibility scope: the PE pair)
}

__global__ void fill(float* p, int n, float v) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) p[i] = __fmaf_rn((float)i, 1e-3f, v); }

int main(int argc, char** argv) {
    if (argc < 4) { printf("usage: %s rank nranks uidfile\n", argv[0]); return 2; }
    int rank = atoi(argv[1]), nranks = atoi(argv[2]); const char* uidfile = argv[3];
    // --- UID bootstrap through a file
    nvshmemx_uniqueid_t id = NVSHMEMX_UNIQUEID_INITIALIZER;
    if (rank == 0) {
        nvshmemx_get_uniqueid(&id);
        std::string tmp = std::string(uidfile) + ".tmp"; FILE* f = fopen(tmp.c_str(), "wb"); fwrite(&id, sizeof id, 1, f); fclose(f); rename(tmp.c_str(), uidfile);
    } else {
        for (int t = 0; t < 600 && access(uidfile, R_OK); ++t) usleep(100000);
        FILE* f = fopen(uidfile, "rb"); if (!f || fread(&id, sizeof id, 1, f) != 1) { printf("rank %d: cannot read uid\n", rank); return 3; } fclose(f);
    }
    nvshmemx_init_attr_t attr = NVSHMEMX_INIT_ATTR_INITIALIZER;
    nvshmemx_set_attr_uniqueid_args(rank, nranks, &id, &attr);
    int nd = 0;
    CK(cudaGetDeviceCount(&nd));
    if (rank < 0 || rank >= nranks || nranks > nd) {
        fprintf(stderr, "Use one PE per visible GPU on a single node.\n");
        return 2;
    }
    CK(cudaSetDevice(rank));
    if (nvshmemx_init_attr(NVSHMEMX_INIT_WITH_UNIQUEID, &attr) != 0) return 4;
    int me = nvshmem_my_pe(), npes = nvshmem_n_pes();
    const int dev = rank;
    int n = 1 << 20;
    float* sym_buf = (float*)nvshmem_malloc(2 * (size_t)n * sizeof(float));   // same layout on every PE
    CK(cudaMemset(sym_buf, 0, 2 * (size_t)n * sizeof(float)));
    cudaStream_t stream; CK(cudaStreamCreate(&stream));        // explicit stream instead of the legacy default stream
    fill<<<(n + 255) / 256, 256, 0, stream>>>(sym_buf, n, (float)me);   // my data: me + i*1e-3
    nvshmemx_barrier_all_on_stream(stream);
    ring_put<<<(n + 255) / 256, 256, 0, stream>>>(sym_buf, n);
    nvshmemx_barrier_all_on_stream(stream);                    // stream-ordered barrier: all puts are complete and visible after it
    CK(cudaStreamSynchronize(stream));
    // check: second half must hold the LEFT neighbour's data
    std::vector<float> h(n); CK(cudaMemcpy(h.data(), sym_buf + n, (size_t)n * 4, cudaMemcpyDeviceToHost));
    int left = (me + npes - 1) % npes; double maxerr = 0;
    // Use the same single rounding as fill(). Separate multiply and add
    // can differ by one ULP for a nonzero sender, even after an exact copy.
    for (int i = 0; i < n; ++i) {
        const float expected = std::fma((float)i, 1e-3f, (float)left);
        if (!std::isfinite(h[i])) { maxerr = INFINITY; break; }
        maxerr = std::max(maxerr, std::abs((double)h[i] - expected));
    }
    // timing of the put kernel + barrier, 5 warm-up, 20 timed, per-PE
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b); std::vector<float> t;
    for (int w = 0; w < 5; ++w) { ring_put<<<(n + 255) / 256, 256, 0, stream>>>(sym_buf, n); nvshmemx_barrier_all_on_stream(stream); }
    CK(cudaStreamSynchronize(stream));
    for (int k = 0; k < 20; ++k) { cudaEventRecord(a, stream); ring_put<<<(n + 255) / 256, 256, 0, stream>>>(sym_buf, n); nvshmemx_barrier_all_on_stream(stream); cudaEventRecord(b, stream); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms, a, b); t.push_back(ms); }
    std::sort(t.begin(), t.end());
    printf("PE %d/%d gpu %d: received from PE %d, max|err| = %.3e -> %s | ring_put+barrier n=%d floats (%.1f MiB sent per PE): median %.3f ms [min %.3f, max %.3f] -> %.1f GB/s per PE\n",
           me, npes, dev, left, maxerr, maxerr == 0 ? "PASS" : "FAIL", n, n * 4 / 1048576.0, t[10], t[0], t[19], n * 4.0 / (t[10] * 1e-3) / 1e9);
    nvshmem_free(sym_buf);
    nvshmem_finalize();
    return maxerr == 0 ? 0 : 1;
}

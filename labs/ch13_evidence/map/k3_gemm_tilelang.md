# map: k3_gemm_tilelang

Python source: `././././ir/k3_gemm_tilelang.cu` ; PTX: `ptx/k3_gemm_tilelang.ptx` ; SASS: `sass/k3_gemm_tilelang.sass` (nvdisasm -g/-c or cuobjdump).
Link method: PTX `.loc` directives (file k3_gemm_tilelang.cu) and nvdisasm `//## File ..., line N` line info. Python line numbers are lines of the file in `kernels/`.

| hardware idea (chapter) | Python line (file:line) | PTX lines (ptx line: text) | SASS lines (sass line: text) | how linked |
|---|---|---|---|---|
| CTA barrier (ch02/ch06) | `k3_gemm_tilelang.cu:43` `__syncthreads();` | none with this line info | `79: /*0270*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;` | SASS line info only |
| global store (ch02) | `k3_gemm_tilelang.cu:93` `*(uint1*)(C + ((((((((((((int)blockIdx.y) * 524288) + (((((int)threadIdx.x) & 63) >> 5) * 262144)) + ((i_4 >> 5) * 65536)) + ((i_4 & 1) * 32768)) + (((((int)threadIdx.x) & 31) >> 2) * 4096)) + (((int)blockIdx.x) * 256)) + ((((int)threadIdx.x) >> 6) * 128)) + (((i_4 & 31) >> 1) * 8)) + ((((int)threadIdx.x) & 3) * 2)) - 256)) = *(uint1*)(C_local_cast + 0);` | none with this line info | `2886: /*7a90*/                   STG.E desc[UR6][R4.64], R32 ;`<br>`2887: /*7aa0*/                   STG.E desc[UR6][R4.64+0x10000], R34 ;`<br>`2888: /*7ab0*/                   STG.E desc[UR6][R4.64+0x10], R16 ;`<br>`2889: /*7ac0*/                   STG.E desc[UR6][R4.64+0x10010], R18 ;`<br>`2890: /*7ad0*/                   STG.E desc[UR6][R4.64+0x20], R144 ;`<br>`2891: /*7ae0*/                   STG.E desc[UR6][R4.64+0x10020], R146 ;`<br>(+124 more) | SASS line info only |

## Instruction census

| PTX pattern | count in PTX | SASS opcode | count in SASS |
|---|---|---|---|
| `cp.async.bulk.tensor` | 0 | `UTMA` | 22 |
| `mbarrier.` | 0 | `SYNCS` | 26 |
| `fence.proxy.async` | 0 | `FENCE` | 1 |
| `wgmma.` | 0 | `HGMMA` | 0 |
| `tcgen05.` | 0 | `UTC` | 0 |
| `ld.shared` | 0 | `LDS` | 48 |
| `st.shared` | 0 | `STS` | 0 |
| `ld.global` | 0 | `LDG` | 0 |
| `st.global` | 0 | `STG` | 128 |
| `shfl` | 0 | `SHFL` | 0 |
| `bar.sync` | 0 | `BAR.SYNC` | 1 |
| `cp.async` | 0 | `LDGSTS` | 0 |
| `mma.sync` | 0 | `HMMA` | 256 |
| `ldmatrix` | 0 | `LDSM` | 48 |

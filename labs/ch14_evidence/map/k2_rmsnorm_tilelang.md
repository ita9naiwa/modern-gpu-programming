# map: k2_rmsnorm_tilelang

Python source: `././././ir/k2_rmsnorm_tilelang.cu` ; PTX: `ptx/k2_rmsnorm_tilelang.ptx` ; SASS: `sass/k2_rmsnorm_tilelang.sass` (nvdisasm -g/-c or cuobjdump).
Link method: PTX `.loc` directives (file k2_rmsnorm_tilelang.cu) and nvdisasm `//## File ..., line N` line info. Python line numbers are lines of the file in `kernels/`.

| hardware idea (chapter) | Python line (file:line) | PTX lines (ptx line: text) | SASS lines (sass line: text) | how linked |
|---|---|---|---|---|
| reciprocal square root for RMSNorm (MUFU.RSQ; ch10 fused RMSNorm) | `k2_rmsnorm_tilelang.cu:55` `ssum[0] = rsqrtf(((ssum[0] / 0x1p+12f/*4.096000e+03*/) + 0x1.0c6f7a0b5ed8dp-20f/*1.000000e-06*/));` | none with this line info | `235: /*07a0*/                   MUFU.RSQ R2, R15 ;`<br>`220: /*0720*/                   HFMA2 R2, -RZ, RZ, 0.6875, 0 ;`<br>`232: /*0770*/                   FFMA R15, R15, R2, 9.9999999747524270788e-07 ;`<br>`233: /*0780*/                   FSETP.GEU.AND P0, PT, \|R15\|, 1.175494350822287508e-38, PT ;`<br>`234: /*0790*/              @!P0 FMUL R15, R15, 16777216 ;`<br>`236: /*07b0*/              @!P0 FMUL R2, R2, 4096 ;` | SASS line info only |

## Instruction census

| PTX pattern | count in PTX | SASS opcode | count in SASS |
|---|---|---|---|
| `cp.async.bulk.tensor` | 0 | `UTMA` | 0 |
| `mbarrier.` | 0 | `SYNCS` | 0 |
| `fence.proxy.async` | 0 | `FENCE` | 0 |
| `wgmma.` | 0 | `HGMMA` | 0 |
| `tcgen05.` | 0 | `UTC` | 0 |
| `ld.shared` | 0 | `LDS` | 3 |
| `st.shared` | 0 | `STS` | 3 |
| `ld.global` | 0 | `LDG` | 3 |
| `st.global` | 0 | `STG` | 2 |
| `shfl` | 0 | `SHFL` | 5 |
| `bar.sync` | 0 | `BAR.SYNC` | 6 |
| `cp.async` | 0 | `LDGSTS` | 0 |
| `mma.sync` | 0 | `HMMA` | 0 |
| `ldmatrix` | 0 | `LDSM` | 0 |

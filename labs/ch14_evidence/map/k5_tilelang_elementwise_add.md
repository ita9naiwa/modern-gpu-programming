# map: k5_tilelang_elementwise_add

Python source: `././././ir/k5_tilelang_elementwise_add.cu` ; PTX: `ptx/k5_tilelang_elementwise_add.ptx` ; SASS: `sass/k5_tilelang_elementwise_add.sass` (nvdisasm -g/-c or cuobjdump).
Link method: PTX `.loc` directives (file k5_tilelang_elementwise_add.cu) and nvdisasm `//## File ..., line N` line info. Python line numbers are lines of the file in `kernels/`.

| hardware idea (chapter) | Python line (file:line) | PTX lines (ptx line: text) | SASS lines (sass line: text) | how linked |
|---|---|---|---|---|
| shared-memory store (ch06); global load (ch02) | `k5_tilelang_elementwise_add.cu:32` `*(float4*)(((float*)A_shared) + ((i * 512) + (((int)threadIdx.x) * 4))) = *(float4*)(A + (((((((int)blockIdx.y) * 32768) + (i * 16384)) + ((((int)threadIdx.x) >> 3) * 1024)) + (((int)blockIdx.x) * 32)) + ((((int)threadIdx.x) & 7) * 4)));` | none with this line info | `37: /*0100*/                   LDG.E.128.CONSTANT R16, desc[UR6][R2.64] ;`<br>`106: /*0350*/                   STS.128 [R3+UR4], R16 ;`<br>`41: /*0120*/                   LDG.E.128.CONSTANT R8, desc[UR6][R2.64+0x10000] ;`<br>`113: /*0390*/                   STS.128 [R3+UR4+0x800], R8 ;`<br>`24: /*0050*/                   LDC.64 R2, c[0x0][0x380] ;`<br>`25: /*0060*/                   LDC.64 R20, c[0x0][0x388] ;`<br>(+12 more) | SASS line info only |
| shared-memory store (ch06); global load (ch02) | `k5_tilelang_elementwise_add.cu:36` `*(float4*)(((float*)B_shared) + ((i_1 * 512) + (((int)threadIdx.x) * 4))) = *(float4*)(B + (((((((int)blockIdx.y) * 32768) + (i_1 * 16384)) + ((((int)threadIdx.x) >> 3) * 1024)) + (((int)blockIdx.x) * 32)) + ((((int)threadIdx.x) & 7) * 4)));` | none with this line info | `39: /*0110*/                   LDG.E.128.CONSTANT R12, desc[UR6][R20.64] ;`<br>`108: /*0360*/                   STS.128 [R3+UR4+0x1000], R12 ;`<br>`43: /*0130*/                   LDG.E.128.CONSTANT R4, desc[UR6][R20.64+0x10000] ;`<br>`115: /*03a0*/                   STS.128 [R3+UR4+0x1800], R4 ;`<br>`35: /*00f0*/                   IMAD.WIDE.U32 R20, R5, 0x4, R20 ;` | SASS line info only |
| CTA barrier (ch02/ch06) | `k5_tilelang_elementwise_add.cu:47` `__syncthreads();` | none with this line info | `124: /*0410*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;`<br>`55: /*0190*/                   SHF.R.U32.HI R21, RZ, 0x1, R0 ;`<br>`56: /*01a0*/                   LEA.HI R21, R0, R21, RZ, 0x1c ;`<br>`73: /*0230*/                   SHF.R.U32.HI R23, RZ, 0x2, R0 ;`<br>`74: /*0240*/                   LEA.HI R23, R0, R23, RZ, 0x1b ;`<br>`95: /*02f0*/                   LEA.HI R2, R0, R0, RZ, 0x1d ;` | SASS line info only |
| shared-memory store (ch06) | `k5_tilelang_elementwise_add.cu:50` `*(float4*)(((float*)C_shared) + (((((i_3 * 512) + ((((int)threadIdx.x) >> 3) * 32)) + (((((((int)threadIdx.x) & 63) >> 5) + ((((int)threadIdx.x) & 7) >> 2)) & 1) * 16)) + (((((((int)threadIdx.x) & 31) >> 4) + ((((int)threadIdx.x) & 3) >> 1)) & 1) * 8)) + (((((((int)threadIdx.x) & 15) >> 3) + (((int)threadIdx.x) & 1)) & 1) * 4))) = *(float4*)(C_local + (i_3 * 4));` | none with this line info | `126: /*0420*/                   STS.128 [R0+UR4], R4 ;`<br>`133: /*0470*/                   STS.128 [R0+UR4+0x800], R4 ;`<br>`63: /*01d0*/                   IMAD.SHL.U32 R21, R21, 0x20, RZ ;`<br>`81: /*0280*/                   IMAD.SHL.U32 R23, R23, 0x40, RZ ;`<br>`85: /*02a0*/                   LOP3.LUT R2, R23, 0x40, RZ, 0xc0, !PT ;`<br>`89: /*02c0*/                   LOP3.LUT R20, R2, 0x780, R3, 0xf8, !PT ;`<br>(+3 more) | SASS line info only |
| CTA barrier (ch02/ch06) | `k5_tilelang_elementwise_add.cu:52` `__syncthreads();` | none with this line info | `135: /*0480*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;` | SASS line info only |

## Instruction census

| PTX pattern | count in PTX | SASS opcode | count in SASS |
|---|---|---|---|
| `cp.async.bulk.tensor` | 0 | `UTMA` | 3 |
| `mbarrier.` | 0 | `SYNCS` | 0 |
| `fence.proxy.async` | 0 | `FENCE` | 1 |
| `wgmma.` | 0 | `HGMMA` | 0 |
| `tcgen05.` | 0 | `UTC` | 0 |
| `ld.shared` | 0 | `LDS` | 0 |
| `st.shared` | 0 | `STS` | 6 |
| `ld.global` | 0 | `LDG` | 4 |
| `st.global` | 0 | `STG` | 0 |
| `shfl` | 0 | `SHFL` | 0 |
| `bar.sync` | 0 | `BAR.SYNC` | 2 |
| `cp.async` | 0 | `LDGSTS` | 0 |
| `mma.sync` | 0 | `HMMA` | 0 |
| `ldmatrix` | 0 | `LDSM` | 0 |

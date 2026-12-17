# map: k5_helion_add

Python source: `././././././ir/k5_helion_add_generated_triton.py` ; PTX: `ptx/k5_helion_add.ptx` ; SASS: `sass/k5_helion_add.sass` (nvdisasm -g/-c or cuobjdump).
Link method: PTX `.loc` directives (file k5_helion_add_generated_triton.py) and nvdisasm `//## File ..., line N` line info. Python line numbers are lines of the file in `kernels/`.

| hardware idea (chapter) | Python line (file:line) | PTX lines (ptx line: text) | SASS lines (sass line: text) | how linked |
|---|---|---|---|---|
| global load (ch02 coalescing); global load (ch02) | `k5_helion_add_generated_triton.py:22` `load = tl.load(x + (indices_0[:, None] * 1024 + indices_1[None, :] * 1), None)` | `65: ld.global.v4.b32 { %r1, %r2, %r3, %r4 }, [ %rd1 + 0 ];`<br>`72: ld.global.v4.b32 { %r5, %r6, %r7, %r8 }, [ %rd2 + 0 ];`<br>`50: shl.b32 	%r36, %r30, 10;`<br>`52: add.s32 	%r37, %r36, %r35;`<br>`53: add.s32 	%r38, %r37, 4096;`<br>`55: mul.wide.s32 	%rd12, %r37, 2;`<br>(+11 more) | `64: /*01d0*/                   LDG.E.128 R4, desc[UR6][R26.64] ;`<br>`65: /*01e0*/                   LDG.E.128 R12, desc[UR6][R24.64] ;`<br>`20: /*0020*/                   LDC.64 R2, c[0x0][0x388] ;`<br>`21: /*0030*/                   LDCU.64 UR6, c[0x0][0x358] ;`<br>`32: /*00b0*/                   LDC.64 R4, c[0x0][0x380] ;`<br>`50: /*0140*/                   LEA R21, R0, R9, 0xa ;`<br>(+3 more) | PTX .loc + SASS line info |
| global load (ch02 coalescing); global load (ch02) | `k5_helion_add_generated_triton.py:23` `load_1 = tl.load(y + (indices_0[:, None] * 1024 + indices_1[None, :] * 1), None, eviction_policy='evict_first')` | `87: ld.global.L1::evict_first.L2::cache_hint.v4.b32 { %r9, %r10, %r11, %r12 }, [ %rd3 + 0 ], %rd4;`<br>`98: ld.global.L1::evict_first.L2::cache_hint.v4.b32 { %r13, %r14, %r15, %r16 }, [ %rd5 + 0 ], %rd6;`<br>`75: add.s64 	%rd3, %rd10, %rd12;`<br>`76: add.s64 	%rd5, %rd10, %rd13;`<br>`79: mov.u64 %rd4, 0x0;`<br>`80: createpolicy.fractional.L2::evict_first.b64 %rd4, 1.0;`<br>(+10 more) | `55: /*0180*/                   LDG.E.EF.128 R16, desc[UR4][R16.64] ;`<br>`61: /*01b0*/                   LDG.E.EF.128 R8, desc[UR4][R8.64] ;`<br>`25: /*0050*/                   UMOV UR4, 0xf0 ;`<br>`26: /*0060*/                   USHF.R.U32 UR4, UR4, 0x4, URZ ;`<br>`27: /*0070*/                   UMOV UR5, 0x120 ;`<br>`28: /*0080*/                   ULOP3.LUT UR5, UR5, 0xf, UR4, 0xf8, !UPT ;`<br>(+4 more) | PTX .loc + SASS line info |
| global store (ch02) | `k5_helion_add_generated_triton.py:25` `tl.store(out + (indices_0[:, None] * 1024 + indices_1[None, :] * 1), v_0, None)` | `114: st.global.v4.b32 [ %rd7 + 0 ], { %r17, %r18, %r19, %r20 };`<br>`117: st.global.v4.b32 [ %rd8 + 0 ], { %r21, %r22, %r23, %r24 };`<br>`110: add.s64 	%rd7, %rd11, %rd12;`<br>`111: add.s64 	%rd8, %rd11, %rd13;`<br>`120: ret;` | `80: /*0290*/                   STG.E.128 desc[UR6][R10.64], R12 ;`<br>`81: /*02a0*/                   STG.E.128 desc[UR6][R2.64], R4 ;`<br>`57: /*0190*/                   LDC.64 R2, c[0x0][0x390] ;`<br>`70: /*0210*/                   IMAD.WIDE R10, R21, 0x2, R2 ;`<br>`79: /*0280*/                   IMAD.WIDE R2, R23, 0x2, R2 ;`<br>`83: /*02b0*/                   EXIT ;`<br>(+12 more) | PTX .loc + SASS line info |

## Instruction census

| PTX pattern | count in PTX | SASS opcode | count in SASS |
|---|---|---|---|
| `cp.async.bulk.tensor` | 0 | `UTMA` | 0 |
| `mbarrier.` | 0 | `SYNCS` | 0 |
| `fence.proxy.async` | 0 | `FENCE` | 0 |
| `wgmma.` | 0 | `HGMMA` | 0 |
| `tcgen05.` | 0 | `UTC` | 0 |
| `ld.shared` | 0 | `LDS` | 0 |
| `st.shared` | 0 | `STS` | 0 |
| `ld.global` | 4 | `LDG` | 4 |
| `st.global` | 2 | `STG` | 2 |
| `shfl` | 0 | `SHFL` | 0 |
| `bar.sync` | 0 | `BAR.SYNC` | 0 |
| `cp.async` | 0 | `LDGSTS` | 0 |
| `mma.sync` | 0 | `HMMA` | 0 |
| `ldmatrix` | 0 | `LDSM` | 0 |

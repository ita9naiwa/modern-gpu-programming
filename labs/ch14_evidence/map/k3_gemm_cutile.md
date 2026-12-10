# map: k3_gemm_cutile

Python source: `kernels/official/cutile_MatMul.py` ; PTX: none (cuTile emits no PTX) ; SASS: `sass/k3_gemm_cutile.sass` (nvdisasm -g/-c or cuobjdump).
Link method: SASS line info only (nvdisasm `//## File ..., line N`). Python line numbers are lines of the file in `kernels/`.

| hardware idea (chapter) | Python line (file:line) | PTX lines (ptx line: text) | SASS lines (sass line: text) | how linked |
|---|---|---|---|---|
| tile-index math: integer division and modulo are emulated with MUFU.RCP (grouped tile order for L2 reuse; ch04 GEMM tiling) | `cutile_MatMul.py:19` `group_id = bid // num_bid_in_group` | none with this line info | `686: /*1de0*/                   MUFU.RCP R6, R6 ;`<br>`1102: /*2f20*/                   MUFU.RCP R8, R8 ;`<br>`680: /*1da0*/                   IABS R9, R3 ;`<br>`681: /*1db0*/                   I2F.RP R6, R9 ;`<br>`691: /*1e10*/                   VIADD R5, R6, 0xffffffe ;`<br>`695: /*1e30*/                   F2I.FTZ.U32.TRUNC.NTZ R5, R5 ;`<br>(+56 more) | SASS line info only |
| tile-index math: integer division and modulo are emulated with MUFU.RCP (grouped tile order for L2 reuse; ch04 GEMM tiling) | `cutile_MatMul.py:22` `bid_m = first_bid_m + (bid % group_size_m)` | none with this line info | `780: /*2180*/                   MUFU.RCP R12, R12 ;`<br>`1194: /*32b0*/                   MUFU.RCP R11, R11 ;`<br>`778: /*2160*/                   IABS R10, R11 ;`<br>`779: /*2170*/                   I2F.RP R12, R10 ;`<br>`781: /*2190*/                   VIADD R4, R12, 0xffffffe ;`<br>`782: /*21a0*/                   F2I.FTZ.U32.TRUNC.NTZ R5, R4 ;`<br>(+50 more) | SASS line info only |
| block index setup (ch02 grid/block indexing); the MUFU.RCP on this line is index arithmetic the compiler merged into it | `cutile_MatMul.py:29` `bid = ct.bid(0)` | none with this line info | `657: /*1cd0*/                   MUFU.RCP R6, R6 ;`<br>`1076: /*2e30*/                   MUFU.RCP R4, R4 ;`<br>`633: /*1bf0*/                   CS2R.32 R4, SR_CgaSize ;`<br>`634: /*1c00*/                   IMAD R4, R4, -0xa0, RZ ;`<br>`635: /*1c10*/                   LDC R4, c[0x0][R4+0x2a0] ;`<br>`636: /*1c20*/                   S2UR UR4, SR_CTAID.X ;`<br>(+41 more) | SASS line info only |
| Blackwell tcgen05 / TMEM (ch08); mbarrier (ch07); proxy fence (ch03); CTA barrier (ch02/ch06) | `cutile_MatMul.py:34` `def matmul_kernel(A, B, C,` | none with this line info | `42: /*0190*/                   FENCE.VIEW.ASYNC.S ;`<br>`44: /*01a0*/                   SYNCS.EXCH.64 URZ, [UR11+0x34068], UR4 ;`<br>`97: /*0370*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;`<br>`110: /*0430*/                   UTCATOMSWS.FIND_AND_SET.ALIGN UP0, UR4, UR6 ;`<br>`126: /*0510*/                   STS [UR11+0x340a8], R0 ;`<br>`147: /*0610*/                   LDS R0, [UR11+0x340a8] ;`<br>(+224 more) | SASS line info only |
| Blackwell tcgen05 / TMEM (ch08); TMEM store (ch08); mbarrier (ch07) | `cutile_MatMul.py:71` `accumulator = ct.full((tm, tn), 0, dtype=ct.float32)` | none with this line info | `173: /*0770*/                   STTM.x8 tmem[UR4], RZ ;`<br>`240: /*0b60*/                   UTCBAR [UR4], URZ ;`<br>`243: /*0b80*/                   SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR11+0x34068], R60 ;`<br>`175: /*0790*/                   STTM.x8 tmem[UR5+0x8], RZ ;`<br>`177: /*07b0*/                   STTM.x8 tmem[UR6+0x10], RZ ;`<br>`179: /*07d0*/                   STTM.x8 tmem[UR7+0x18], RZ ;`<br>(+72 more) | SASS line info only |
| Blackwell tcgen05 / TMEM (ch08); TMEM load (ch08) | `cutile_MatMul.py:80` `for k in range(num_tiles_k):` | none with this line info | `263: /*0c40*/                   LDTM.x8 R12, tmem[UR4] ;`<br>`1037: /*2c70*/                   UTCBAR [UR4], URZ ;`<br>`267: /*0c60*/                   LDTM.x8 R4, tmem[UR5+0x8] ;`<br>`277: /*0ce0*/                   LDTM.x8 R44, tmem[UR6+0x10] ;`<br>`281: /*0d00*/                   LDTM.x8 R36, tmem[UR4+0x18] ;`<br>`285: /*0d20*/                   LDTM.x8 R28, tmem[UR5+0x20] ;`<br>(+64 more) | SASS line info only |
| mbarrier (ch07) | `cutile_MatMul.py:84` `a = ct.load(A, index=(bidx, k), shape=(tm, tk), padding_mode=zero_pad).astype(dtype)` | none with this line info | `933: /*27a0*/                   UTMALDG.2D [UR12], [UR36], desc[URZ] ;`<br>`940: /*27f0*/               @P0 SYNCS.ARRIVE.TRANS64 RZ, [UR10+0x34040], R3 ;`<br>`862: /*2490*/                   UMOV UR4, URZ ;`<br>`863: /*24a0*/                   R2UR UR15, R8 ;`<br>`864: /*24b0*/                   UMOV UR5, 0x1 ;`<br>`865: /*24c0*/                   UMOV UR6, URZ ;`<br>(+21 more) | SASS line info only |
| mbarrier (ch07) | `cutile_MatMul.py:89` `b = ct.load(B, index=(k, bidy), shape=(tk, tn), padding_mode=zero_pad).astype(dtype)` | none with this line info | `661: /*1cf0*/                   UTMACCTL.PF [UR8] ;`<br>`880: /*2560*/                   SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR8+0x34020], R3 ;`<br>`896: /*2630*/                   UTMALDG.2D [UR16], [UR34], desc[URZ] ;`<br>`1429: /*3cf0*/              @!P0 NANOSLEEP.SYNCS 0x989680 ;`<br>`906: /*2690*/                   UTMALDG.2D [UR20], [UR34], desc[URZ] ;`<br>`915: /*2700*/                   UTMALDG.2D [UR24], [UR34], desc[URZ] ;`<br>(+40 more) | SASS line info only |
| Blackwell tcgen05 / TMEM (ch08); mbarrier (ch07) | `cutile_MatMul.py:93` `accumulator = ct.mma(a, b, accumulator)` | none with this line info | `969: /*2960*/                   SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR30+0x34000], R3 ;`<br>`1011: /*2b70*/                   UTCHMMA gdesc[UR20], gdesc[UR22], tmem[UR32], tmem[UR24], idesc[UR25], UP0 ;`<br>`1015: /*2bb0*/                   UTCBAR [UR30], URZ ;`<br>`1438: /*3d50*/              @!P0 NANOSLEEP.SYNCS 0x989680 ;`<br>`982: /*29d0*/                   SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR9+0x34040], R3 ;`<br>`1012: /*2b80*/                   UTCHMMA gdesc[UR26], gdesc[UR28], tmem[UR32], tmem[UR24], idesc[UR25], UPT ;`<br>(+46 more) | SASS line info only |
| mbarrier (ch07); shared-memory store (ch06) | `cutile_MatMul.py:101` `ct.store(C, index=(bidx, bidy), tile=accumulator)` | none with this line info | `309: /*0e30*/                   STS.128 [R56], R64 ;`<br>`371: /*10c0*/                   SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR11+0x34070], RZ ;`<br>`1148: /*30c0*/                   UTMACCTL.PF [UR6] ;`<br>`1283: /*3630*/                   UTMASTG.2D [UR8], [UR6], desc[URZ] ;`<br>`1284: /*3640*/                   UTMACMDFLUSH ;`<br>`1396: /*3b70*/              @!P0 NANOSLEEP.SYNCS 0x989680 ;`<br>(+149 more) | SASS line info only |

## Instruction census

| PTX pattern | count in PTX | SASS opcode | count in SASS |
|---|---|---|---|
| `cp.async.bulk.tensor` | 0 | `UTMA` | 16 |
| `mbarrier.` | 0 | `SYNCS` | 84 |
| `fence.proxy.async` | 0 | `FENCE` | 6 |
| `wgmma.` | 0 | `HGMMA` | 0 |
| `tcgen05.` | 0 | `UTC` | 10 |
| `ld.shared` | 0 | `LDS` | 3 |
| `st.shared` | 0 | `STS` | 34 |
| `ld.global` | 0 | `LDG` | 0 |
| `st.global` | 0 | `STG` | 0 |
| `shfl` | 0 | `SHFL` | 0 |
| `bar.sync` | 0 | `BAR.SYNC` | 2 |
| `cp.async` | 0 | `LDGSTS` | 0 |
| `mma.sync` | 0 | `HMMA` | 0 |
| `ldmatrix` | 0 | `LDSM` | 0 |

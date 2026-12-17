# map: k2_rmsnorm_cutile

Python source: `kernels/k2_rmsnorm_cutile.py` ; PTX: none (cuTile emits no PTX) ; SASS: `sass/k2_rmsnorm_cutile.sass` (nvdisasm -g/-c or cuobjdump).
Link method: SASS line info only (nvdisasm `//## File ..., line N`). Python line numbers are lines of the file in `kernels/`.

| hardware idea (chapter) | Python line (file:line) | PTX lines (ptx line: text) | SASS lines (sass line: text) | how linked |
|---|---|---|---|---|
| mbarrier (ch07); proxy fence (ch03); CTA barrier (ch02/ch06) | `k2_rmsnorm_cutile.py:11` `def add_rmsnorm(X, R, W, Y, H, eps: ct.Constant[float], TILE_N: ConstInt):` | none with this line info | `33: /*0100*/                   FENCE.VIEW.ASYNC.S ;`<br>`35: /*0110*/                   SYNCS.EXCH.64 URZ, [UR8+0xa018], UR4 ;`<br>`71: /*0240*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;`<br>`37: /*0120*/                   SYNCS.EXCH.64 URZ, [UR8+0xa020], UR4 ;`<br>`39: /*0130*/                   SYNCS.EXCH.64 URZ, [UR8+0xa028], UR6 ;`<br>`41: /*0140*/                   SYNCS.EXCH.64 URZ, [UR8+0xa030], UR6 ;`<br>(+82 more) | SASS line info only |
| block index setup (ch02 grid/block indexing); the MUFU.RCP on this line is index arithmetic the compiler merged into it | `k2_rmsnorm_cutile.py:12` `row = ct.bid(0)                                                   # one block per row` | none with this line info | `775: /*21c0*/                   MUFU.RCP R4, R4 ;`<br>`1398: /*3c10*/                   MUFU.RCP R4, R4 ;`<br>`739: /*2020*/                   CS2R.32 R3, SR_CgaSize ;`<br>`740: /*2030*/                   IMAD R3, R3, -0xa0, RZ ;`<br>`741: /*2040*/                   LDC R3, c[0x0][R3+0x2a0] ;`<br>`742: /*2050*/                   S2R R0, SR_CTAID.X ;`<br>(+45 more) | SASS line info only |
| mbarrier (ch07); shared-memory load (ch06) | `k2_rmsnorm_cutile.py:13` `x = ct.load(X, index=(row, 0), shape=(1, TILE_N))                 # whole row as one tile` | none with this line info | `88: /*02e0*/                   LDS.128 R12, [R20] ;`<br>`791: /*2250*/                   UTMACCTL.PF [UR60] ;`<br>`922: /*2760*/                   UTMALDG.2D [UR4], [UR60], desc[URZ] ;`<br>`994: /*2a90*/               @P0 SYNCS.ARRIVE.TRANS64 RZ, [UR8+0xa018], R0 ;`<br>`1621: /*47c0*/              @!P1 NANOSLEEP.SYNCS 0x989680 ;`<br>`89: /*02f0*/                   LDS.128 R16, [R20+0x800] ;`<br>(+162 more) | SASS line info only |
| mbarrier (ch07); shared-memory load (ch06) | `k2_rmsnorm_cutile.py:14` `r = ct.load(R, index=(row, 0), shape=(1, TILE_N))` | none with this line info | `98: /*0340*/                   LDS.128 R24, [R20+0x1000] ;`<br>`798: /*2290*/                   UTMACCTL.PF [UR56] ;`<br>`999: /*2ad0*/                   UTMALDG.2D [UR68], [UR56], desc[URZ] ;`<br>`1126: /*2fa0*/               @P0 SYNCS.ARRIVE.TRANS64 RZ, [UR4+0xa020], R4 ;`<br>`1630: /*4820*/              @!P1 NANOSLEEP.SYNCS 0x989680 ;`<br>`99: /*0350*/                   LDS.128 R28, [R20+0x1800] ;`<br>(+151 more) | SASS line info only |
| mbarrier (ch07); shared-memory load (ch06) | `k2_rmsnorm_cutile.py:15` `w = ct.load(W, index=(0,), shape=(TILE_N,))` | none with this line info | `283: /*0b70*/                   LDS.128 R16, [R20+0x4000] ;`<br>`805: /*22d0*/                   UTMACCTL.PF [UR76] ;`<br>`1330: /*3870*/                   UTMALDG.1D [UR32], [UR76], desc[URZ] ;`<br>`1352: /*39d0*/               @P3 SYNCS.ARRIVE.TRANS64 RZ, [UR67+0xa058], R0 ;`<br>`1657: /*4940*/              @!P1 NANOSLEEP.SYNCS 0x989680 ;`<br>`288: /*0ba0*/                   LDS.128 R8, [R20+0x4800] ;`<br>(+129 more) | SASS line info only |
| warp shuffle (ch02); CTA barrier (ch02/ch06); shared-memory load (ch06); shared-memory store (ch06) | `k2_rmsnorm_cutile.py:18` `ms = ct.sum(hf * hf, axis=1) / TILE_N                             # row reduction` | none with this line info | `469: /*14b0*/                   SHFL.BFLY PT, R3, R54, 0x10, 0x1f ;`<br>`486: /*1580*/              @!P1 STS [R54+UR4+0xa000], R55 ;`<br>`488: /*1590*/                   BAR.SYNC.DEFER_BLOCKING 0x1, 0x80 ;`<br>`491: /*15c0*/              @!P2 LDS R56, [R3+0xa000] ;`<br>`473: /*14e0*/                   SHFL.BFLY PT, R56, R3, 0x8, 0x1f ;`<br>`477: /*1510*/                   SHFL.BFLY PT, R21, R56, 0x4, 0x1f ;`<br>(+73 more) | SASS line info only |
| reciprocal square root for RMSNorm (MUFU.RSQ; ch10 fused RMSNorm) | `k2_rmsnorm_cutile.py:19` `rstd = 1.0 / ct.sqrt(ms + eps)` | none with this line info | `517: /*1710*/                   MUFU.RSQ R21, R54 ;`<br>`521: /*1750*/                   CALL.REL.NOINC `($__internal_0_$__cuda_sm20_sqrt_rn_f32_slowpath) ;`<br>`529: /*17b0*/                   MUFU.RCP R0, R3 ;`<br>`515: /*16f0*/                   FADD R54, R21, 9.9999999747524270788e-07 ;`<br>`516: /*1700*/                   VIADD R0, R54, 0xf3000000 ;`<br>`518: /*1720*/                   ISETP.GT.U32.AND P0, PT, R0, 0x727fffff, PT ;`<br>(+19 more) | SASS line info only |
| mbarrier (ch07); shared-memory store (ch06) | `k2_rmsnorm_cutile.py:21` `ct.store(H, index=(row, 0), tile=h)` | none with this line info | `181: /*06c0*/                   STS.128 [R20+0x6000], R36 ;`<br>`187: /*06f0*/                   SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR4+0xa028], RZ ;`<br>`1404: /*3c40*/                   UTMACCTL.PF [UR12] ;`<br>`1443: /*3e10*/                   UTMASTG.2D [UR8], [UR12], desc[URZ] ;`<br>`1451: /*3e90*/                   UTMACMDFLUSH ;`<br>`1674: /*4a00*/              @!P0 NANOSLEEP.SYNCS 0x989680 ;`<br>(+114 more) | SASS line info only |
| mbarrier (ch07); shared-memory store (ch06) | `k2_rmsnorm_cutile.py:22` `ct.store(Y, index=(row, 0), tile=y.astype(Y.dtype))` | none with this line info | `676: /*1db0*/                   STS.128 [R20+0x8000], R4 ;`<br>`701: /*1ea0*/                   SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR4+0xa060], RZ ;`<br>`1406: /*3c50*/                   UTMACCTL.PF [UR4] ;`<br>`1530: /*42f0*/                   UTMASTG.2D [UR8], [UR4], desc[URZ] ;`<br>`1538: /*4370*/                   UTMACMDFLUSH ;`<br>`1707: /*4b80*/              @!P0 NANOSLEEP.SYNCS 0x989680 ;`<br>`1752: /*4dc0*/                   MUFU.RSQ R3, R0 ;`<br>`1803: /*50a0*/                   MUFU.RCP R55, R54 ;`<br>`1865: /*5430*/                   MUFU.RSQ R55, -QNAN  ;`<br>(+245 more) | SASS line info only |

## Instruction census

| PTX pattern | count in PTX | SASS opcode | count in SASS |
|---|---|---|---|
| `cp.async.bulk.tensor` | 0 | `UTMA` | 93 |
| `mbarrier.` | 0 | `SYNCS` | 84 |
| `fence.proxy.async` | 0 | `FENCE` | 15 |
| `wgmma.` | 0 | `HGMMA` | 0 |
| `tcgen05.` | 0 | `UTC` | 0 |
| `ld.shared` | 0 | `LDS` | 14 |
| `st.shared` | 0 | `STS` | 10 |
| `ld.global` | 0 | `LDG` | 0 |
| `st.global` | 0 | `STG` | 0 |
| `shfl` | 0 | `SHFL` | 7 |
| `bar.sync` | 0 | `BAR.SYNC` | 3 |
| `cp.async` | 0 | `LDGSTS` | 0 |
| `mma.sync` | 0 | `HMMA` | 0 |
| `ldmatrix` | 0 | `LDSM` | 0 |

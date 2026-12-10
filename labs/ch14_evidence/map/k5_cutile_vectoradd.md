# map: k5_cutile_vectoradd

Python source: `kernels/official/cutile_VectorAdd_quickstart.py` ; PTX: none (cuTile emits no PTX) ; SASS: `sass/k5_cutile_vectoradd.sass` (nvdisasm -g/-c or cuobjdump).
Link method: SASS line info only (nvdisasm `//## File ..., line N`). Python line numbers are lines of the file in `kernels/`.

| hardware idea (chapter) | Python line (file:line) | PTX lines (ptx line: text) | SASS lines (sass line: text) | how linked |
|---|---|---|---|---|
| block index setup (ch02 grid/block indexing); the MUFU.RCP on this line is index arithmetic the compiler merged into it | `cutile_VectorAdd_quickstart.py:18` `pid = ct.bid(0)` | none with this line info | `27: /*0080*/                   MUFU.RCP R2, R2 ;`<br>`18: /*0010*/                   CS2R.32 R0, SR_CgaSize ;`<br>`19: /*0020*/                   IMAD R0, R0, -0xa0, RZ ;`<br>`20: /*0030*/                   LDC R0, c[0x0][R0+0x2a0] ;`<br>`24: /*0050*/                   S2UR UR4, SR_CTAID.X ;`<br>`25: /*0060*/                   I2FP.F32.U32 R2, R0 ;`<br>(+18 more) | SASS line info only |
| global load (ch02) | `cutile_VectorAdd_quickstart.py:21` `a_tile = ct.load(a, index=(pid,), shape=(tile_size,))` | none with this line info | `75: /*02d0*/                   LDG.E.64 R2, desc[UR6][R2.64] ;`<br>`56: /*01c0*/                   IMAD.U32 R2, RZ, RZ, UR6 ;`<br>`61: /*01f0*/                   ISETP.LT.U32.AND P0, PT, R0, UR4, PT ;`<br>`62: /*0200*/                   ISETP.GT.U32.AND.EX P0, PT, R2, RZ, PT, P0 ;`<br>`63: /*0210*/              @!P0 BRA `(.L_x_0) ;`<br>`64: /*0220*/                   S2R R2, SR_TID.X ;`<br>(+12 more) | SASS line info only |
| global load (ch02) | `cutile_VectorAdd_quickstart.py:22` `b_tile = ct.load(b, index=(pid,), shape=(tile_size,))` | none with this line info | `108: /*0470*/                   LDG.E.64 R4, desc[UR6][R6.64] ;`<br>`85: /*0320*/                   IMAD.MOV.U32 R5, RZ, RZ, 0x7ff80000 ;`<br>`92: /*0370*/                   ISETP.LT.U32.AND P0, PT, R0, UR4, PT ;`<br>`93: /*0380*/                   IMAD.U32 R4, RZ, RZ, UR5 ;`<br>`94: /*0390*/                   ISETP.GT.U32.AND.EX P0, PT, R4, RZ, PT, P0 ;`<br>`95: /*03a0*/                   IMAD.MOV.U32 R4, RZ, RZ, 0x0 ;`<br>(+12 more) | SASS line info only |
| global store (ch02) | `cutile_VectorAdd_quickstart.py:28` `ct.store(c, index=(pid, ), tile=result)` | none with this line info | `141: /*05c0*/                   STG.E.64 desc[UR6][R2.64], R4 ;`<br>`83: /*0310*/                   S2R R9, SR_TID.X ;`<br>`120: /*04e0*/                   LDCU.64 UR10, c[0x0][0x3a0] ;`<br>`121: /*04f0*/                   LOP3.LUT R6, R2, 0xf, R9, 0xf8, !PT ;`<br>`125: /*0510*/                   ISETP.GE.U32.AND P1, PT, R6, UR8, PT ;`<br>`129: /*0530*/                   ISETP.GE.U32.AND.EX P1, PT, R3, RZ, PT, P1 ;`<br>(+14 more) | SASS line info only |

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
| `ld.global` | 0 | `LDG` | 2 |
| `st.global` | 0 | `STG` | 1 |
| `shfl` | 0 | `SHFL` | 0 |
| `bar.sync` | 0 | `BAR.SYNC` | 0 |
| `cp.async` | 0 | `LDGSTS` | 0 |
| `mma.sync` | 0 | `HMMA` | 0 |
| `ldmatrix` | 0 | `LDSM` | 0 |

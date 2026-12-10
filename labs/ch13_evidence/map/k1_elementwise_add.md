# map/k1_elementwise_add: Python line -> PTX -> SASS

Source: `kernels/k1_elementwise_add.py` (original file with one origin comment line prepended, so a line number in the original example is the stored number minus 1). PTX: `ptx/k1_elementwise_add.ptx`. SASS: `sass/k1_elementwise_add.sass` (present).

**How the link is proven:** the dump was made with `CUTE_DSL_LINEINFO=1`. Every PTX instruction below sits under a `.loc <file> <line>` directive and every SASS instruction under a `//## File "...", line N` marker, and both name the same (file, line) of the Python source. Rows whose PTX or SASS side has no instruction at that (file, line) say so.

## Instruction census (counts of instruction lines in the dump)

| PTX instruction | count in ptx/k1_elementwise_add.ptx |
|---|---|
| cp.async.bulk.tensor | 0 |
| mbarrier.* | 0 |
| fence.proxy.async | 0 |
| wgmma.* | 0 |
| tcgen05.* | 0 |
| tcgen05.mma | 0 |
| ld.shared / st.shared | 0 |
| ld.global / st.global | 48 |
| shfl | 0 |
| bar.sync / barrier | 0 |
| cp.async (non-bulk) | 0 |

| SASS opcode family | count in sass/k1_elementwise_add.sass |
|---|---|
| UTMALDG/UTMASTG (TMA) | 0 |
| UTCHMMA/UTC* (tcgen05) | 0 |
| SYNCS (mbarrier) | 0 |
| FENCE | 0 |
| HMMA/QMMA/OMMA (mma.sync) | 0 |
| LDS/STS | 0 |
| LDG/STG | 1 |
| SHFL | 0 |
| BAR | 0 |
| MUFU.EX2 | 0 |
| LDTM/STTM (TMEM) | 0 |

PTX instruction lines in total: 308; SASS instruction lines: 408.

## Map rows (first two source lines per hardware idea, in order of appearance)

| hardware idea (taught in) | Python line (file:line, quoted) | PTX lines it became (ptx line: text) | SASS lines at the same file:line (sass line: text) | how we know |
|---|---|---|---|---|
| global load/store (ch02) | `elementwise_add.py:206` `cute.copy(copy_atom_load, thrA, frgA, pred=frgPred)` (stored `kernels/k1_elementwise_add.py:207`) | 162: `ld.global.b32 	%r60, [%rd2];`<br>166: `ld.global.b32 	%r62, [%rd2+4];`<br>171: `ld.global.b32 	%r64, [%rd2+8];`<br>(+13 more at this line) | no matching-family opcode at this line; other instructions of the line: 136: `@!P4 LDG.E R36, desc[UR16][R66.64+0x8]`<br>150: `IMAD.U32 R50, RZ, RZ, UR20` | PTX side proven by `.loc`; SASS opcode of this family not found at the same line: not proven |
| global load/store (ch02) | `elementwise_add.py:207` `cute.copy(copy_atom_load, thrB, frgB, pred=frgPred)` (stored `kernels/k1_elementwise_add.py:208`) | 250: `ld.global.b32 	%r92, [%rd3];`<br>254: `ld.global.b32 	%r94, [%rd3+4];`<br>259: `ld.global.b32 	%r96, [%rd3+8];`<br>(+13 more at this line) | no matching-family opcode at this line; other instructions of the line: 280: `@!P4 IADD3 R54, P3, PT, R52, R4, RZ`<br>284: `@!P4 IADD3.X R55, PT, PT, R53, R5, R7, P3, !PT` | PTX side proven by `.loc`; SASS opcode of this family not found at the same line: not proven |

## Per-source-line rows (generic: every line of the example file that produced PTX; first 14)

| Python line (file:line, quoted) | PTX lines (ptx line: text) | SASS lines at the same file:line | how we know |
|---|---|---|---|
| `elementwise_add.py:132` `@cute.kernel` (stored `kernels/k1_elementwise_add.py:133`) | 34: `ld.param.b64 	%rd32, [cutlass_dsl_elementwise_add_kernel_kernel_cutlass_elementwise_add_kernel_tensorptrf32gme`<br>35: `ld.param.b64 	%rd33, [cutlass_dsl_elementwise_add_kernel_kernel_cutlass_elementwise_add_kernel_tensorptrf32gme`<br>36: `ld.param.b64 	%rd1, [cutlass_dsl_elementwise_add_kernel_kernel_cutlass_elementwise_add_kernel_tensorptrf32gmem`<br>37: `ld.param.b32 	%r21, [cutlass_dsl_elementwise_add_kernel_kernel_cutlass_elementwise_add_kernel_tensorptrf32gmem`<br>(+13 more) | 16: `LDC R1, c[0x0][0x37c]`<br>22: `LDCU.U8 UR7, c[0x0][0x408]`<br>26: `LDCU.U8 UR8, c[0x0][0x409]` | same `.loc` line in PTX and same `//## File … line` in SASS |
| `elementwise_add.py:142` `tidx, _, _ = cute.arch.thread_idx()` (stored `kernels/k1_elementwise_add.py:143`) | 52: `mov.u32 	%r26, %tid.x;` | 62: `S2R R3, SR_TID.X` | same `.loc` line in PTX and same `//## File … line` in SASS |
| `elementwise_add.py:143` `bidx, _, _ = cute.arch.block_idx()` (stored `kernels/k1_elementwise_add.py:144`) | 54: `mov.u32 	%r27, %ctaid.x;` | 24: `S2UR UR6, SR_CTAID.X` | same `.loc` line in PTX and same `//## File … line` in SASS |
| `elementwise_add.py:148` `blkA = gA[blk_coord]  # (TileM,TileN)` (stored `kernels/k1_elementwise_add.py:149`) | 56: `div.s32 	%r28, %r27, %r21;`<br>57: `mul.lo.s32 	%r29, %r28, %r21;`<br>58: `sub.s32 	%r30, %r27, %r29;`<br>59: `cvt.u64.u32 	%rd34, %r30;`<br>(+2 more) | 18: `LDC R10, c[0x0][0x388]`<br>28: `LDCU.128 UR12, c[0x0][0x390]`<br>34: `IABS R5, R10`<br>35: `LDCU.64 UR16, c[0x0][0x358]`<br>(+27 more) | same `.loc` line in PTX and same `//## File … line` in SASS |
| `elementwise_add.py:149` `blkB = gB[blk_coord]  # (TileM,TileN)` (stored `kernels/k1_elementwise_add.py:150`) | 62: `div.s32 	%r31, %r27, %r17;`<br>63: `mul.lo.s32 	%r32, %r31, %r17;`<br>64: `sub.s32 	%r33, %r27, %r32;`<br>65: `cvt.u64.u32 	%rd36, %r33;`<br>(+2 more) | 46: `LDCU UR5, c[0x0][0x3a8]`<br>109: `ULOP3.LUT UR7, UR6, UR5, URZ, 0x3c, !UPT`<br>113: `UISETP.NE.AND UP0, UPT, UR5, URZ, UPT`<br>119: `IABS R5, UR5`<br>(+30 more) | same `.loc` line in PTX and same `//## File … line` in SASS |
| `elementwise_add.py:150` `blkC = gC[blk_coord]  # (TileM,TileN)` (stored `kernels/k1_elementwise_add.py:151`) | 68: `div.s32 	%r34, %r27, %r19;`<br>69: `mul.lo.s32 	%r35, %r34, %r19;`<br>70: `sub.s32 	%r36, %r27, %r35;`<br>71: `cvt.u64.u32 	%rd38, %r36;`<br>(+2 more) | 117: `LDCU.128 UR8, c[0x0][0x3d0]`<br>121: `LDC R8, c[0x0][0x3c8]`<br>138: `IABS R9, R8`<br>139: `I2F.RP R48, R9`<br>(+26 more) | same `.loc` line in PTX and same `//## File … line` in SASS |
| `elementwise_add.py:151` `blkCrd = cC[blk_coord]  # (TileM, TileN)` (stored `kernels/k1_elementwise_add.py:152`) | 74: `cvt.u32.u16 	%r37, %rs1;`<br>75: `cvt.u32.u16 	%r38, %rs2;`<br>76: `mul.hi.u32 	%r39, %r25, %r27;`<br>77: `sub.s32 	%r40, %r27, %r39;`<br>(+7 more) | 20: `LDCU.64 UR10, c[0x0][0x400]`<br>38: `UIMAD.WIDE.U32 UR4, UR6, UR11, URZ`<br>39: `UIADD3 UR4, UPT, UPT, -UR5, UR6, URZ`<br>40: `USHF.R.U32.HI UR4, URZ, UR7, UR4`<br>(+4 more) | same `.loc` line in PTX and same `//## File … line` in SASS |
| `elementwise_add.py:172` `thrA = thr_copy_A.partition_S(blkA)` (stored `kernels/k1_elementwise_add.py:173`) | 86: `shl.b32 	%r48, %r26, 2;`<br>87: `and.b32 	%r49, %r48, 124;`<br>88: `shr.u32 	%r50, %r26, 3;`<br>89: `and.b32 	%r51, %r50, 12;`<br>(+6 more) | 50: `LDCU.64 UR8, c[0x0][0x380]`<br>76: `IMAD.SHL.U32 R6, R3, 0x4, RZ`<br>77: `SHF.R.U32.HI R3, RZ, 0x3, R3`<br>83: `LOP3.LUT R6, R6, 0x7c, RZ, 0xc0, !PT`<br>(+6 more) | same `.loc` line in PTX and same `//## File … line` in SASS |
| `elementwise_add.py:173` `thrB = thr_copy_B.partition_S(blkB)` (stored `kernels/k1_elementwise_add.py:174`) | 102: `add.s64 	%rd47, %rd46, %rd37;`<br>103: `mad.lo.s64 	%rd48, %rd28, %rd36, %rd47;`<br>104: `shl.b64 	%rd49, %rd48, 2;`<br>105: `add.s64 	%rd3, %rd26, %rd49;` | 130: `LDCU.64 UR14, c[0x0][0x3a0]`<br>131: `ISETP.GE.OR P4, PT, R0, UR18, P5`<br>132: `P2R R11, PR, RZ, 0x10`<br>220: `IMAD.U32 R53, RZ, RZ, UR4`<br>(+7 more) | same `.loc` line in PTX and same `//## File … line` in SASS |
| `elementwise_add.py:174` `thrC = thr_copy_C.partition_S(blkC)` (stored `kernels/k1_elementwise_add.py:175`) | 109: `add.s64 	%rd51, %rd50, %rd39;`<br>110: `mad.lo.s64 	%rd52, %rd31, %rd38, %rd51;`<br>111: `shl.b64 	%rd53, %rd52, 2;`<br>112: `add.s64 	%rd4, %rd29, %rd53;` | 32: `LDCU.64 UR22, c[0x0][0x3c0]`<br>226: `IMAD.WIDE R6, R9, 0x80, R48`<br>237: `IMAD.WIDE.U32 R6, R3, UR10, R6`<br>242: `LEA R48, P0, R6, UR22, 0x2`<br>(+2 more) | same `.loc` line in PTX and same `//## File … line` in SASS |
| `elementwise_add.py:181` `thrCrd = thr_copy_C.partition_S(blkCrd)` (stored `kernels/k1_elementwise_add.py:182`) | 114: `or.b32 	%r52, %r46, %r51;`<br>115: `or.b32 	%r53, %r47, %r49;`<br>120: `or.pred 	%p1, %p17, %p18;`<br>121: `or.b32 	%r54, %r53, 1;`<br>(+4 more) | 72: `IMAD.U32 R5, RZ, RZ, UR4`<br>95: `IMAD R2, R5, 0x80, R6`<br>103: `IMAD.U32 R0, RZ, RZ, UR4`<br>111: `VIADD R11, R2, 0x2`<br>(+4 more) | same `.loc` line in PTX and same `//## File … line` in SASS |
| `elementwise_add.py:224` `@cute.jit` (stored `kernels/k1_elementwise_add.py:225`) | 117: `setp.ge.s32 	%p17, %r52, %r22;`<br>118: `setp.ge.s32 	%p18, %r53, %r23;`<br>123: `setp.ge.s32 	%p19, %r54, %r23;`<br>128: `setp.ge.s32 	%p20, %r55, %r23;`<br>(+5 more) | 30: `LDCU.64 UR18, c[0x0][0x3e8]`<br>128: `ISETP.GE.AND P5, PT, R11, UR19, PT`<br>252: `ISETP.GE.AND P1, PT, R2, UR19, PT`<br>298: `ISETP.GE.AND P3, PT, R4, UR19, PT`<br>(+21 more) | same `.loc` line in PTX and same `//## File … line` in SASS |
| `elementwise_add.py:191` `val = cute.elem_less(thrCrd[i], shape)` (stored `kernels/k1_elementwise_add.py:192`) | 135: `or.pred 	%p4, %p17, %p21;`<br>136: `or.b32 	%r57, %r52, 1;`<br>140: `or.pred 	%p5, %p22, %p18;`<br>141: `or.pred 	%p6, %p22, %p19;`<br>(+11 more) | 254: `VIADD R3, R0, 0x1`<br>260: `VIADD R10, R0, 0x2`<br>261: `ISETP.GE.OR P4, PT, R3, UR18, P1`<br>300: `VIADD R58, R0, 0x3`<br>(+2 more) | same `.loc` line in PTX and same `//## File … line` in SASS |
| `elementwise_add.py:206` `cute.copy(copy_atom_load, thrA, frgA, pred=frgPred)` (stored `kernels/k1_elementwise_add.py:207`) | 160: `or.pred 	%p16, %p24, %p21;`<br>161: `@%p1 bra 	$L__BB0_2;`<br>162: `ld.global.b32 	%r60, [%rd2];`<br>163: `mov.b64 	%rd89, {%r60, %r61};`<br>(+68 more) | 136: `@!P4 LDG.E R36, desc[UR16][R66.64+0x8]`<br>150: `IMAD.U32 R50, RZ, RZ, UR20`<br>191: `IMAD.U32 R10, RZ, RZ, UR13`<br>235: `IMAD.U32 R47, RZ, RZ, UR12`<br>(+98 more) | same `.loc` line in PTX and same `//## File … line` in SASS |

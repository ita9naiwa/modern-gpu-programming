# map/k7_layout_swizzle_swz: Python line -> PTX -> SASS

Source: `kernels/k7_layout_swizzle_swz.py` (original file with one origin comment line prepended, so a line number in the original example is the stored number minus 1). PTX: `ptx/k7_layout_swizzle_swz.ptx`. SASS: `sass/k7_layout_swizzle_swz.sass` (present).

**How the link is proven:** the dump was made with `CUTE_DSL_LINEINFO=1`. Every PTX instruction below sits under a `.loc <file> <line>` directive and every SASS instruction under a `//## File "...", line N` marker, and both name the same (file, line) of the Python source. Rows whose PTX or SASS side has no instruction at that (file, line) say so.

## Instruction census (counts of instruction lines in the dump)

| PTX instruction | count in ptx/k7_layout_swizzle_swz.ptx |
|---|---|
| cp.async.bulk.tensor | 0 |
| mbarrier.* | 0 |
| fence.proxy.async | 0 |
| wgmma.* | 0 |
| tcgen05.* | 0 |
| tcgen05.mma | 0 |
| ld.shared / st.shared | 64 |
| ld.global / st.global | 64 |
| shfl | 1 |
| bar.sync / barrier | 1 |
| cp.async (non-bulk) | 0 |

| SASS opcode family | count in sass/k7_layout_swizzle_swz.sass |
|---|---|
| UTMALDG/UTMASTG (TMA) | 0 |
| UTCHMMA/UTC* (tcgen05) | 0 |
| SYNCS (mbarrier) | 0 |
| FENCE | 0 |
| HMMA/QMMA/OMMA (mma.sync) | 0 |
| LDS/STS | 64 |
| LDG/STG | 64 |
| SHFL | 0 |
| BAR | 1 |
| MUFU.EX2 | 0 |
| LDTM/STTM (TMEM) | 0 |

PTX instruction lines in total: 362; SASS instruction lines: 312.

## Map rows (first two source lines per hardware idea, in order of appearance)

| hardware idea (taught in) | Python line (file:line, quoted) | PTX lines it became (ptx line: text) | SASS lines at the same file:line (sass line: text) | how we know |
|---|---|---|---|---|
| warp shuffle (ch02) | `k7_layout_swizzle.py:7` `@cute.kernel` (stored `kernels/k7_layout_swizzle_swz.py:8`) | 30: `shfl.sync.idx.b32 	%r2, %r1, 0, 31, -1;` | no matching-family opcode at this line; other instructions of the line: 16: `LDC R1, c[0x0][0x37c]`<br>56: `S2UR UR5, SR_CgaCtaId` | PTX side proven by `.loc`; SASS opcode of this family not found at the same line: not proven |
| global load/store (ch02) | `k7_layout_swizzle.py:15` `sX[(r, lane)] = gIn[(r, lane)]                                      # row write: lanes hit 32 consecutive words` (stored `kernels/k7_layout_swizzle_swz.py:16`) | 36: `ld.global.b32 	%r4, [%rd4];`<br>42: `ld.global.b32 	%r7, [%rd4+128];`<br>49: `ld.global.b32 	%r11, [%rd4+256];`<br>(+29 more at this line) | 23: `LDG.E R25, desc[UR6][R2.64]`<br>24: `LDG.E R27, desc[UR6][R2.64+0x80]`<br>25: `LDG.E R29, desc[UR6][R2.64+0x100]`<br>26: `LDG.E R31, desc[UR6][R2.64+0x180]`<br>(+28 more of this opcode family) | same `.loc` line in PTX; SASS opcode of the matching family under the same `//## File … line` marker |
| SMEM load/store (ch04/ch06) | `k7_layout_swizzle.py:15` `sX[(r, lane)] = gIn[(r, lane)]                                      # row write: lanes hit 32 consecutive words` (stored `kernels/k7_layout_swizzle_swz.py:16`) | 40: `st.shared.b32 	[%r6], %r4;`<br>47: `st.shared.b32 	[%r10], %r7;`<br>54: `st.shared.b32 	[%r14], %r11;`<br>(+29 more at this line) | 80: `STS [R26], R25`<br>81: `STS [R28+UR4], R27`<br>82: `STS [R30+UR4], R29`<br>84: `STS [R2+UR4], R31`<br>(+28 more of this opcode family) | same `.loc` line in PTX; SASS opcode of the matching family under the same `//## File … line` marker |
| CTA barrier (ch02/ch04) | `k7_layout_swizzle.py:16` `cute.arch.sync_threads()` (stored `kernels/k7_layout_swizzle_swz.py:17`) | 259: `bar.sync 	0;` | 237: `BAR.SYNC.DEFER_BLOCKING 0x0` | same `.loc` line in PTX; SASS opcode of the matching family under the same `//## File … line` marker |
| SMEM load/store (ch04/ch06) | `k7_layout_swizzle.py:18` `gOut[(c, lane)] = sX[(lane, c)]                                     # column read: lanes hit words 32 apart` (stored `kernels/k7_layout_swizzle_swz.py:19`) | 265: `ld.shared.b32 	%r135, [%r134];`<br>274: `ld.shared.b32 	%r140, [%r139];`<br>282: `ld.shared.b32 	%r145, [%r144];`<br>(+29 more at this line) | 251: `LDS R0, [R0]`<br>254: `LDS R11, [R11]`<br>257: `LDS R13, [R13]`<br>260: `LDS R15, [R15]`<br>(+28 more of this opcode family) | same `.loc` line in PTX; SASS opcode of the matching family under the same `//## File … line` marker |
| global load/store (ch02) | `k7_layout_swizzle.py:18` `gOut[(c, lane)] = sX[(lane, c)]                                     # column read: lanes hit words 32 apart` (stored `kernels/k7_layout_swizzle_swz.py:19`) | 268: `st.global.b32 	[%rd5], %r135;`<br>276: `st.global.b32 	[%rd5+128], %r140;`<br>284: `st.global.b32 	[%rd5+256], %r145;`<br>(+29 more at this line) | 302: `STG.E desc[UR6][R2.64], R0`<br>303: `STG.E desc[UR6][R2.64+0x80], R11`<br>304: `STG.E desc[UR6][R2.64+0x100], R13`<br>305: `STG.E desc[UR6][R2.64+0x180], R15`<br>(+28 more of this opcode family) | same `.loc` line in PTX; SASS opcode of the matching family under the same `//## File … line` marker |

## Per-source-line rows (generic: every line of the example file that produced PTX; first 14)

| Python line (file:line, quoted) | PTX lines (ptx line: text) | SASS lines at the same file:line | how we know |
|---|---|---|---|
| `k7_layout_swizzle.py:7` `@cute.kernel` (stored `kernels/k7_layout_swizzle_swz.py:8`) | 26: `ld.param.b64 	%rd1, [kernel_cutlass_transpose_via_smem_tensorptrf32gmemo3232321_tensorptrf32gmemo3232321_True_`<br>27: `ld.param.b64 	%rd2, [kernel_cutlass_transpose_via_smem_tensorptrf32gmemo3232321_tensorptrf32gmemo3232321_True_`<br>29: `mov.b32 	%r1, __dynamic_shmem__0;`<br>30: `shfl.sync.idx.b32 	%r2, %r1, 0, 31, -1;` | 16: `LDC R1, c[0x0][0x37c]`<br>56: `S2UR UR5, SR_CgaCtaId`<br>57: `UMOV UR4, 0x400`<br>76: `ULEA UR4, UR5, UR4, 0x18` | same `.loc` line in PTX and same `//## File … line` in SASS |
| `k7_layout_swizzle.py:9` `lane, _, _ = cute.arch.thread_idx()` (stored `kernels/k7_layout_swizzle_swz.py:10`) | 32: `mov.u32 	%r3, %tid.x;` | 18: `S2R R5, SR_TID.X` | same `.loc` line in PTX and same `//## File … line` in SASS |
| `k7_layout_swizzle.py:15` `sX[(r, lane)] = gIn[(r, lane)]                                      # row write: lanes hit 32 consecutive words` (stored `kernels/k7_layout_swizzle_swz.py:16`) | 34: `mul.wide.u32 	%rd3, %r3, 4;`<br>35: `add.s64 	%rd4, %rd1, %rd3;`<br>36: `ld.global.b32 	%r4, [%rd4];`<br>38: `shl.b32 	%r5, %r3, 2;`<br>(+157 more) | 20: `LDC.64 R2, c[0x0][0x380]`<br>21: `LDCU.64 UR6, c[0x0][0x358]`<br>22: `IMAD.WIDE.U32 R2, R5, 0x4, R2`<br>23: `LDG.E R25, desc[UR6][R2.64]`<br>(+127 more) | same `.loc` line in PTX and same `//## File … line` in SASS |
| `k7_layout_swizzle.py:16` `cute.arch.sync_threads()` (stored `kernels/k7_layout_swizzle_swz.py:17`) | 259: `bar.sync 	0;` | 237: `BAR.SYNC.DEFER_BLOCKING 0x0` | same `.loc` line in PTX and same `//## File … line` in SASS |
| `k7_layout_swizzle.py:18` `gOut[(c, lane)] = sX[(lane, c)]                                     # column read: lanes hit words 32 apart` (stored `kernels/k7_layout_swizzle_swz.py:19`) | 261: `shl.b32 	%r131, %r3, 5;`<br>262: `or.b32 	%r132, %r131, %r3;`<br>263: `shl.b32 	%r133, %r132, 2;`<br>264: `add.s32 	%r134, %r2, %r133;`<br>(+189 more) | 154: `LDC.64 R2, c[0x0][0x388]`<br>158: `IMAD.SHL.U32 R10, R5, 0x20, RZ`<br>162: `VIADD R12, R10, 0x1`<br>166: `VIADD R16, R10.reuse, 0x2`<br>(+158 more) | same `.loc` line in PTX and same `//## File … line` in SASS |
| `k7_layout_swizzle.py:20` `@cute.jit` (stored `kernels/k7_layout_swizzle_swz.py:21`) | 518: `ret;` | 336: `EXIT`<br>338: `BRA '(.L_x_0)`<br>339: `NOP`<br>340: `NOP`<br>(+9 more) | same `.loc` line in PTX and same `//## File … line` in SASS |

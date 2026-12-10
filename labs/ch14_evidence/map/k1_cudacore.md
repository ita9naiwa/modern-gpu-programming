# map: k1_cudacore

Python source: `kernels/k1_cudacore.py` (CUDA C++ string = `kernels/k1_cudacore_kernel.cu`, extracted verbatim); PTX: `ptx/k1_cudacore.ptx` (Program.compile('ptx')); SASS: `sass/k1_cudacore.sass` (nvdisasm -g -c of Program.compile('cubin')).
Link method: the Program's PTX carries no `.loc` line info here, so rows are linked per kernel (function section of the dump) and by the only instruction of its kind in that kernel; every row says so. Nothing is guessed.

| hardware idea (chapter) | CUDA C++ line (kernels/k1_cudacore_kernel.cu) | PTX lines | SASS lines | how linked |
|---|---|---|---|---|
| coalesced access: consecutive threads load/store consecutive 4-byte words (ch02) | `:3` `if (i < n) out[i] = in[i];` | `43: ld.global.nc.b32 	%r6, [%rd6];`<br>`45: st.global.b32 	[%rd7], %r6;` | `278: /*00c0*/                   LDG.E.CONSTANT R3, desc[UR4][R2.64] ;`<br>`280: /*00e0*/                   STG.E desc[UR4][R4.64], R3 ;` | `out[i] = in[i]` is the only global load/store pair in copy_coalesced (function section copy_coalesced) |
| strided access: address = (i*stride)%n, one 128B sector per thread (ch02) | `:7` `if (i < n) { long j = ((long)i * stride) % n; out[j] = in[j]; }` | `84: rem.u32 	%r9, %r8, %r7;`<br>`88: rem.s64 	%rd12, %rd1, %rd2;`<br>`95: ld.global.nc.b32 	%r10, [%rd9];`<br>`100: st.global.b32 	[%rd11], %r10;` | `144: /*02e0*/                   LDG.E.CONSTANT R3, desc[UR6][R2.64] ;`<br>`147: /*0310*/                   STG.E desc[UR6][R4.64], R3 ;` | only global load/store pair of copy_strided (kernel `copy_strided` section of both dumps) (function section copy_strided) |
| warp-shuffle reduction, no shared memory (ch02/ch03) | `:12` `for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);` | `138: shfl.sync.down.b32 	%r7|%p2, %r18, 16, 31, -1;`<br>`140: shfl.sync.down.b32 	%r9|%p3, %r8, 8, 31, -1;`<br>`142: shfl.sync.down.b32 	%r11|%p4, %r10, 4, 31, -1;`<br>`144: shfl.sync.down.b32 	%r13|%p5, %r12, 2, 31, -1;` | `40: /*0100*/                   SHFL.DOWN PT, R3, R2, 0x10, 0x1f ;`<br>`46: /*0130*/                   SHFL.DOWN PT, R0, R3, 0x8, 0x1f ;`<br>`49: /*0150*/                   SHFL.DOWN PT, R5, R0, 0x4, 0x1f ;`<br>`52: /*0170*/                   SHFL.DOWN PT, R4, R5, 0x2, 0x1f ;` | `__shfl_down_sync` appears only in warp_sum; the loop is unrolled, one PTX shfl and one SASS SHFL.DOWN per offset 16,8,4,2,1 (function section warp_sum) |
| one atomicAdd per warp (ch02) | `:13` `if ((threadIdx.x & 31) == 0) atomicAdd(out, v);` | `155: atom.global.add.f32 	%r17, [%rd6], %r3;` | `63: /*01d0*/                   REDG.E.ADD.F32.FTZ.RN.STRONG.GPU desc[UR4][R2.64], R7 ;` | `atomicAdd` only in warp_sum (function section warp_sum) |

## Instruction census (whole PTX file)

| PTX pattern | count |
|---|---|
| `cp.async.bulk.tensor` | 0 |
| `mbarrier.` | 0 |
| `fence.proxy.async` | 0 |
| `wgmma.` | 0 |
| `tcgen05.` | 0 |
| `ld.shared` | 0 |
| `st.shared` | 0 |
| `ld.global` | 3 |
| `st.global` | 2 |
| `shfl` | 5 |
| `bar.sync` | 0 |

Absence of cp.async.bulk.tensor / mbarrier / wgmma / tcgen05 / shared-memory ops: this kernel set uses only plain global loads/stores, shuffles and one atomic, so the generic proxy is the only memory path.

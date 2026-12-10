# written for this book: cuda.core Program + launch; coalesced vs strided copy, warp-shuffle reduction (ch01/ch02/ch03 concepts)
import os, sys, numpy as np, torch
from cuda.core import Device, Program, ProgramOptions, LaunchConfig, launch
CODE = r'''
extern "C" __global__ void copy_coalesced(const float* __restrict__ in, float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = in[i];
}
extern "C" __global__ void copy_strided(const float* __restrict__ in, float* __restrict__ out, int n, int stride) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { long j = ((long)i * stride) % n; out[j] = in[j]; }
}
extern "C" __global__ void warp_sum(const float* __restrict__ in, float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float v = (i < n) ? in[i] : 0.f;
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    if ((threadIdx.x & 31) == 0) atomicAdd(out, v);
}
'''
dev = Device(0); dev.set_current()
print("device", dev.name, "cc", dev.compute_capability)
arch = "sm_%d%d" % dev.compute_capability.__iter__().__next__() if False else "sm_%d%d" % tuple(dev.compute_capability)
opts = ProgramOptions(arch=arch, std="c++17", lineinfo=True)
prog = Program(CODE, "c++", options=opts)
ptx = prog.compile("ptx"); cubin = prog.compile("cubin")
_out = os.environ.get("B300_OUT", "/tmp/gbe-ch14-out")
os.makedirs(os.path.join(_out, "ptx"), exist_ok=True)
open(os.path.join(_out, "ptx", "k1_cudacore.ptx"), "wb").write(ptx.code if isinstance(ptx.code, bytes) else ptx.code.encode())
open(os.path.join(_out, "k1.cubin"), "wb").write(cubin.code)
class TorchStream:
    def __init__(s, st): s.st = st
    def __cuda_stream__(s): return (0, s.st.cuda_stream)
ts = torch.cuda.current_stream(); stream = dev.create_stream(ts)
n = 1 << 26
x = torch.randn(n, device="cuda"); y = torch.empty_like(x); acc = torch.zeros(1, device="cuda")
def L(name): return cubin_k[name]
mod = cubin  # ObjectCode
ker = {k: mod.get_kernel(k) for k in ("copy_coalesced","copy_strided","warp_sum")}
cfg = LaunchConfig(grid=(n+255)//256, block=256)
def timeit(fn, trials=9, warm=3):
    for _ in range(warm): fn()
    torch.cuda.synchronize(); ts_=[]
    for _ in range(trials):
        a=torch.cuda.Event(enable_timing=True); b=torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); torch.cuda.synchronize(); ts_.append(a.elapsed_time(b))
    return sorted(ts_)
def run_co(): launch(stream, cfg, ker["copy_coalesced"], x.data_ptr(), y.data_ptr(), np.int32(n)); stream.sync()
def run_st(): launch(stream, cfg, ker["copy_strided"], x.data_ptr(), y.data_ptr(), np.int32(n), np.int32(33)); stream.sync()
def run_ws(): acc.zero_(); launch(stream, cfg, ker["warp_sum"], x.data_ptr(), acc.data_ptr(), np.int32(n)); stream.sync()
run_co(); print("coalesced copy max abs err", (y-x).abs().max().item())
run_ws(); ref = x.double().sum().item(); print("warp_sum", acc.item(), "ref(fp64)", ref, "rel err", abs(acc.item()-ref)/abs(ref) if ref else 0)
for nm, fn in (("copy_coalesced",run_co),("copy_strided(stride=33)",run_st),("warp_sum",run_ws)):
    t = timeit(fn); med=t[len(t)//2]
    gb = 2*n*4/1e9 if "copy" in nm else n*4/1e9
    print(f"{nm}: n={n} fp32 trials={len(t)} median {med:.4f} ms min {t[0]:.4f} max {t[-1]:.4f}  {gb/(med/1e3):.1f} GB/s ({gb:.3f} GB moved)")

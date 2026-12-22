"""One causal attention head. Run with PyTorch, CUDA and nvidia-cutlass-dsl.
Keep FA4's reverse tile order and delayed correction. Use scalar loops and
block barriers in place of asynchronous MMAs, TMEM and specialized warps.
"""
import torch
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack

TILE, D = 128, 64
SCALE = 1 / 8  # 1 / sqrt(D) here, also the explicit scale of the FA4 probe
LOG2_E = 1.4426950408889634


@cute.kernel
def causal_fwd(Q: cute.Tensor, K: cute.Tensor, V: cute.Tensor,
               O: cute.Tensor, LSE: cute.Tensor, n: cutlass.Int32):
    tid, _, _ = cute.arch.thread_idx()
    block, _, _ = cute.arch.block_idx()
    row = block * TILE + tid
    smem = cutlass.memory.SmemAllocator()
    tile = cute.make_layout((TILE, D), stride=(D, 1))
    sK = smem.allocate_tensor(cutlass.Float16, tile, 16)
    sV = smem.allocate_tensor(cutlass.Float16, tile, 16)
    q = cute.make_rmem_tensor(cute.make_layout((D,)), cutlass.Float32)
    u = cute.make_rmem_tensor(cute.make_layout((D,)), cutlass.Float32)
    scores = cute.make_rmem_tensor(cute.make_layout((TILE,)), cutlass.Float32)
    for d in cutlass.range_constexpr(D):
        q[d] = cutlass.Float32(Q[row, d]) if row < n else cutlass.Float32(0)
        u[d] = cutlass.Float32(0)
    m = cutlass.Float32(-1.0e38)
    ell = cutlass.Float32(0)

    # All threads visit the same tiles, starting at the diagonal.
    left = block + 1
    while left > 0:
        left = left - 1
        start = left * TILE
        if start + tid < n:
            for d in cutlass.range_constexpr(D):
                sK[tid, d] = K[start + tid, d]
                sV[tid, d] = V[start + tid, d]
        cute.arch.sync_threads()

        if row < n:
            # QK: only visible keys may affect the maximum or either sum.
            peak = m
            for j in range(TILE):
                if start + j <= row:
                    dot = cutlass.Float32(0)
                    for d in cutlass.range_constexpr(D):
                        dot = dot + q[d] * cutlass.Float32(sK[j, d])
                    score = dot * SCALE
                    scores[j] = score
                    if score > peak:
                        peak = score

            # The 16-bit path we study keeps m until the rise exceeds 8 log2 units.
            if (peak - m) * LOG2_E > 8.0:
                alpha = cute.math.exp(m - peak)
                ell = alpha * ell
                for d in cutlass.range_constexpr(D):
                    u[d] = alpha * u[d]
                m = peak

            # PV: weights share the reference m. Divide after the last tile.
            for j in range(TILE):
                if start + j <= row:
                    w = cute.math.exp(scores[j] - m)
                    ell = ell + w
                    for d in cutlass.range_constexpr(D):
                        u[d] = u[d] + w * cutlass.Float32(sV[j, d])
        cute.arch.sync_threads()  # All readers finish before K and V change.

    if row < n:
        for d in cutlass.range_constexpr(D):
            O[row, d] = u[d] / ell
        LSE[row] = m + cute.math.log(ell)


@cute.jit
def launch(Q: cute.Tensor, K: cute.Tensor, V: cute.Tensor,
           O: cute.Tensor, LSE: cute.Tensor, n: cutlass.Int32):
    causal_fwd(Q, K, V, O, LSE, n).launch(
        grid=((n + TILE - 1) // TILE, 1, 1), block=(TILE, 1, 1)
    )


def main():
    torch.manual_seed(0)
    n = 131  # Last tile has three real keys. Query 129 may use only two.
    q, k, v = (torch.empty((n, D), device="cuda", dtype=torch.float16) for _ in range(3))
    out = torch.empty_like(q, dtype=torch.float32)
    lse = torch.empty(n, device=q.device, dtype=torch.float32)
    args = [from_dlpack(x) for x in (q, k, v, out, lse)]
    run = cute.compile(launch, *args, n)
    for score in (5, 9, None):
        if score is None:
            for x in (q, k, v):
                x.normal_()
        else:
            for x in (q, k, v):
                x.zero_()
            q[129, 0] = 8
            k[:, 0] = -64
            for j, s, value in [(128, 1, 2), (129, 3, -1), (0, 2, 4), (1, score, 0.5), (130, 32, 9)]:
                k[j, 0], v[j, 0] = s, value
        out.fill_(torch.nan)  # A missing store must fail even on a repeated run.
        lse.fill_(torch.nan)
        run(*args, n)
        raw = (q.double() @ k.double().T) * SCALE
        raw.masked_fill_(torch.ones_like(raw, dtype=torch.bool).triu(1), -torch.inf)
        ref = raw.softmax(dim=1) @ v.double()
        torch.testing.assert_close(out, ref.float(), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(lse, raw.logsumexp(dim=1).float(), atol=1e-5, rtol=1e-5)
        case = "random" if score is None else f"score={score}"
        print(f"{case}  O[129,0]={out[129, 0].item():.6f}  LSE={lse[129].item():.6f}  PASS")


if __name__ == "__main__":
    main()

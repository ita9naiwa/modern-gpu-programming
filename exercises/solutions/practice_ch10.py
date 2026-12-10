"""Answer module for the chapter 10 practice problems (standard library and NumPy; no GPU run needed).

The problem text is in the fusion traffic exercise file, in the practice section.
The chapter 10 practice section has the same problems.

Hardware constants. The module uses only the values that the chapter 10 text uses:
  - B300 (SM103): HBM bandwidth 8 TB/s (vendor). Achieved efficiency 0.8 (an assumption), so the model rate is 6.4 TB/s.
    The measured copy rate is 6.2217 TB/s (6221.7 GB/s). It is used only as a cross-check in Practice 1.
    Kernel launch overhead 5 us (an assumption).
  - Element size: bf16 is 2 bytes, fp32 is 4 bytes.
  - torch._dynamo.config.recompile_limit default value 8 (from the PyTorch documentation quoted in chapter 10, section 3.1).
"""
from __future__ import annotations

import math

import numpy as np

HBM_TBS = 8.0                    # B300 vendor HBM bandwidth, TB/s
MEASURED_COPY_TBS = 6.2217       # B300 measured copy rate (6221.7 GB/s), used as a cross-check only
EFF = 0.8
LAUNCH_US = 5.0
RECOMPILE_LIMIT = 8


def _us(nbytes, bw_tbps=HBM_TBS, eff=EFF):
    """Memory-bound time in microseconds: bytes / (efficiency x bandwidth).

    Bandwidth is in TB/s, so multiply by 1e12 to get B/s, and then by 1e6 to get microseconds.
    """
    return nbytes / (bw_tbps * 1e12 * eff) * 1e6


# ---------------------------------------------------------------- Practice 1: bytes hidden by the fp32 upcast
def upcast_rmsnorm_report(m, d, bw_tbps=HBM_TBS, eff=EFF):
    """HBM bytes of the chain that the eager reference runs. The inputs x and r and the outputs y and h are bf16.
    The reference casts h to float (h.float()) and computes in fp32.

    Each operation is one kernel. The function counts the reads and writes of each operation.
    The small vectors ms and w (with M or D values, and their casts) are dropped, because they are 1/D of the MD term.
    This is the same choice as dropping the 2M + D terms from 8MD + 2M + D in the chapter text (section 1.1).

      step                         read (bytes)    write (bytes)   sum (in units of MD bytes)
      h  = x + r        (bf16)      2MD x 2          MD x 2          6
      hf = h.float()                MD x 2           MD x 4          6
      sq = hf.pow(2)                MD x 4           MD x 4          8
      ms = sq.mean(-1)              MD x 4           (M values)      4
      n  = hf * rsqrt(ms+eps)       MD x 4           MD x 4          8
      nw = n * w.float()            MD x 4           MD x 4          8
      y  = nw.to(bf16)              MD x 4           MD x 2          6
                                                               total  46
    Fused: reading x and r takes 4MD bytes. Writing y and h takes 4MD bytes. Total 8MD bytes.
    The fp32 values exist only in registers.
    If the whole chain runs in bf16 (chapter text, section 1.1), it moves 8MD elements x 2 bytes = 16MD bytes.
    This model groups the four steps together.
    The same 7-step split with bf16 steps gives 20MD bytes: add 6, pow 4, mean 2, norm 4, and the weight multiply 4.
    """
    md = m * d
    steps = [("h=x+r", 6 * md), ("hf=h.float()", 6 * md), ("sq=hf.pow(2)", 8 * md), ("ms=mean", 4 * md),
             ("n=hf*rsqrt", 8 * md), ("nw=n*w.float()", 8 * md), ("y=nw.to(bf16)", 6 * md)]
    unfused = sum(b for _, b in steps)
    fused = 8 * md
    bf16_chain = 16 * md
    bf16_same_steps = 20 * md
    return {
        "steps": steps, "unfused": unfused, "fused": fused, "bf16_chain": bf16_chain, "bf16_same_steps": bf16_same_steps,
        "ratio": unfused / fused, "upcast_penalty": unfused / bf16_chain, "upcast_penalty_same_steps": unfused / bf16_same_steps,
        "t_unfused_us": _us(unfused, bw_tbps, eff), "t_fused_us": _us(fused, bw_tbps, eff),
        "t_bf16_us": _us(bf16_chain, bw_tbps, eff),
        "t_unfused_measured_us": _us(unfused, MEASURED_COPY_TBS, 1.0),
    }


def achieved_efficiency(nbytes, t_us, bw_tbps=HBM_TBS):
    """If nbytes were moved in the measured time t_us, how many times the nominal bandwidth that run achieved."""
    return nbytes / (t_us * 1e-6) / (bw_tbps * 1e12)


# ---------------------------------------------------------------- Practice 2: RoPE, expanded cos/sin or a table
def rope_traffic(batch, seq, heads, head_dim, bpe=2, bw_tbps=HBM_TBS, eff=EFF):
    """M = batch * seq tokens, and D = heads * head_dim. RoPE is applied to one tensor (q or k).

    unfused (chapter text, section 1.2): 11 MD elements. Assumes cos and sin are expanded to M x D.
    fused_expanded: read x, cos and sin, and write out: 4 MD.
    fused_table: read cos and sin only from a (seq x head_dim) table: 2 MD + 2 * seq * head_dim.
    """
    m, d = batch * seq, heads * head_dim
    md = m * d
    unfused = 11 * md
    fused_expanded = 4 * md
    table = seq * head_dim
    fused_table = 2 * md + 2 * table
    return {
        "m": m, "d": d, "md": md, "table_elems": table,
        "unfused_elems": unfused, "fused_expanded_elems": fused_expanded, "fused_table_elems": fused_table,
        "unfused_bytes": unfused * bpe, "fused_expanded_bytes": fused_expanded * bpe,
        "fused_table_bytes": fused_table * bpe,
        "ratio_expanded": unfused / fused_expanded, "ratio_table": unfused / fused_table,
        "t_unfused_us": _us(unfused * bpe, bw_tbps, eff), "t_expanded_us": _us(fused_expanded * bpe, bw_tbps, eff),
        "t_table_us": _us(fused_table * bpe, bw_tbps, eff),
    }


# ---------------------------------------------------------------- Practice 3: decode, where the batch size is limited by launch cost
def rmsnorm_chain_us(m, d, n_kernels, fused, launch_us=LAUNCH_US, bpe=2, bw_tbps=HBM_TBS, eff=EFF):
    """Time = number of kernels x launch cost + bytes / (efficiency x bandwidth).

    If fused, the elements are 4MD + D. Otherwise they are 8MD + 2M + D.
    """
    elems = 4 * m * d + d if fused else 8 * m * d + 2 * m + d
    return n_kernels * launch_us + _us(elems * bpe, bw_tbps, eff)


def decode_speedup_table(d, ms, launch_us=LAUNCH_US):
    """For each batch size M, the row (M, unfused time in us, fused time in us, speedup). Unfused uses 4 kernels, fused uses 1."""
    rows = []
    for m in ms:
        u = rmsnorm_chain_us(m, d, 4, False, launch_us)
        f = rmsnorm_chain_us(m, d, 1, True, launch_us)
        rows.append((m, u, f, u / f))
    return rows


def launch_crossover_m(d, launch_us=LAUNCH_US, bpe=2, bw_tbps=HBM_TBS, eff=EFF):
    """Batch size M where the byte time of one fused kernel equals the launch overhead.

    (4MD + D) x bpe / (efficiency x bandwidth) = launch cost. Solve for M.
    """
    budget_elems = launch_us * 1e-6 * bw_tbps * 1e12 * eff / bpe
    return (budget_elems - d) / (4 * d)


def model_decode_overhead_us(layers, chains_per_layer, d, launch_us=LAUNCH_US, graph_launch_us=None):
    """Time of all the add and RMSNorm chains in one decoded token, with M = 1 (unfused and fused).

    If graph_launch_us is given, the function assumes that a CUDA Graph lowers the launch cost per kernel to that value.
    This is an assumed value (chapter text, section 1.3).
    """
    n = layers * chains_per_layer
    lu = graph_launch_us if graph_launch_us is not None else launch_us
    return n * rmsnorm_chain_us(1, d, 4, False, lu), n * rmsnorm_chain_us(1, d, 1, True, lu)


# ---------------------------------------------------------------- Practice 4: Triton kernel with BLOCK smaller than D, or the wrong denominator
def triton_row_sim(h, w, block, denom=None, eps=0.0):
    """Imitate in NumPy what one program (one row) of the single-pass RMSNorm kernel from the chapter text does.

    cols = arange(0, block). mask = cols < D.
    Steps: load, then sum(h * h) / denom, then write y only at the masked positions.
    Positions that are not written stay NaN (an uninitialized output buffer). The default denom is D, which is the correct kernel.
    """
    d = len(h)
    cols = np.arange(block)
    m = cols < d
    hh = np.zeros(block)
    ww = np.zeros(block)
    hh[m] = np.asarray(h, dtype=np.float64)[cols[m]]
    ww[m] = np.asarray(w, dtype=np.float64)[cols[m]]
    rstd = 1.0 / math.sqrt(float((hh * hh).sum()) / (d if denom is None else denom) + eps)
    out = np.full(d, np.nan)
    out[cols[m]] = (hh * rstd * ww)[m]
    return out, rstd


def row_coverage(d, block):
    """Fraction of the columns of a row that one program really processes."""
    return min(block, d) / d


def rstd_scale_error(d, block):
    """If the denominator is BLOCK instead of D, the scale error of rstd (the output) is sqrt(BLOCK / D)."""
    return math.sqrt(block / d)


# ---------------------------------------------------------------- Practice 5: shape bucketing and recompile_limit
def pow2_buckets(lo, hi):
    """Buckets that are powers of 2, from lo up to hi."""
    out, b = [], lo
    while b <= hi:
        out.append(b)
        b *= 2
    return out


def linear_buckets(step, hi):
    """Buckets that are multiples of step, from step up to hi."""
    return list(range(step, hi + 1, step))


def bucket_plan(lengths, buckets, limit=RECOMPILE_LIMIT):
    """Pad each length to the smallest bucket that is at least as large as it.

    Returns (number of buckets used, waste ratio, whether the count is within the limit).
    Waste ratio = (total padded length - total real length) / total real length. For elementwise chains, the bytes scale with length.
    """
    used, padded, real = set(), 0, 0
    for n in lengths:
        b = next(x for x in buckets if x >= n)
        used.add(b)
        padded += b
        real += n
    return len(used), (padded - real) / real, len(used) <= limit


# ---------------------------------------------------------------- Practice 6: checking the autograd.Function backward
def fused_add_rmsnorm_fwd(x, r, w, eps=1e-6):
    """Values that the chapter's fused kernel computes: h = x + r, rstd, and y = h * rstd * w."""
    h = x + r
    rstd = 1.0 / np.sqrt((h * h).mean(axis=-1) + eps)
    y = h * rstd[:, None] * w
    return y, h, rstd


def fused_add_rmsnorm_bwd(gy, gh, h, rstd, w, with_gh=True, fix_d=True):
    """The same formulas as the backward pass in the chapter. Returns (dx, dr, dw).

    with_gh=False and fix_d=False reproduce bugs.
    """
    d = h.shape[-1]
    gw_ = gy * w
    dot = (gw_ * h).sum(-1, keepdims=True)
    dh = rstd[:, None] * gw_ - rstd[:, None] ** 3 * h * dot / (d if fix_d else 1)
    if with_gh:
        dh = dh + gh
    dw = (gy * h * rstd[:, None]).sum(0)
    return dh, dh.copy(), dw


def loss_fn(x, r, w, gy, gh, eps=1e-6):
    """L = sum(gy * y) + sum(gh * h). This makes a scalar loss in which the backward pass receives (gy, gh)."""
    y, h, _ = fused_add_rmsnorm_fwd(x, r, w, eps)
    return float((gy * y).sum() + (gh * h).sum())


def numeric_grad(f, a, step=1e-6):
    """Central difference (f(a + step) - f(a - step)) / (2 step), computed for each element."""
    g = np.zeros_like(a)
    it = np.nditer(a, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        old = a[i]
        a[i] = old + step
        fp = f()
        a[i] = old - step
        fm = f()
        a[i] = old
        g[i] = (fp - fm) / (2 * step)
    return g


def gradcheck_case():
    """Fixed input with M = 2 and D = 4. Returns the analytic and numeric gradients, and the errors between them."""
    x = np.array([[1.0, -2.0, 3.0, -4.0], [0.5, 1.5, -1.0, 2.0]])
    r = np.array([[0.5, 0.5, -1.0, 1.0], [1.0, -1.0, 0.5, 0.5]])
    w = np.array([1.0, 2.0, 0.5, 1.5])
    gy = np.array([[1.0, 0.0, -1.0, 2.0], [0.5, 0.5, 0.5, -1.0]])
    gh = np.array([[0.1, 0.2, 0.3, 0.4], [-0.1, 0.0, 0.1, 0.2]])
    _, h, rstd = fused_add_rmsnorm_fwd(x, r, w)
    dx, dr, dw = fused_add_rmsnorm_bwd(gy, gh, h, rstd, w)
    nx = numeric_grad(lambda: loss_fn(x, r, w, gy, gh), x)
    nr = numeric_grad(lambda: loss_fn(x, r, w, gy, gh), r)
    nw = numeric_grad(lambda: loss_fn(x, r, w, gy, gh), w)
    dx_nogh, _, _ = fused_add_rmsnorm_bwd(gy, gh, h, rstd, w, with_gh=False)
    dx_nod, _, _ = fused_add_rmsnorm_bwd(gy, gh, h, rstd, w, fix_d=False)
    return {
        "h": h, "rstd": rstd, "dx": dx, "dr": dr, "dw": dw, "nx": nx, "nr": nr, "nw": nw,
        "err_dx": float(np.abs(dx - nx).max()), "err_dr": float(np.abs(dr - nr).max()),
        "err_dw": float(np.abs(dw - nw).max()),
        "err_no_gh": float(np.abs(dx_nogh - nx).max()), "no_gh_diff": dx - dx_nogh, "gh": gh,
        "err_no_d": float(np.abs(dx_nod - nx).max()),
    }


# ---------------------------------------------------------------- Practice 7: D = 32768, the two-pass kernel and bytes
class Hbm:
    """Counter of the HBM bytes accessed."""

    def __init__(self):
        self.bytes = 0

    def load(self, a):
        """Count the bytes read from HBM and return a copy of the data."""
        self.bytes += a.nbytes
        return a.copy()

    def store(self, a):
        """Count the bytes written to HBM and return a copy of the data."""
        self.bytes += a.nbytes
        return a.copy()


def two_pass_elems(m, d, strategy="store_h"):
    """HBM elements of a fused RMSNorm with residual, when a row does not fit in registers.

    store_h: pass 1 reads x and r and writes h. Pass 2 reads h and writes y. Total 5MD + D.
    recompute: pass 2 reads x and r again and recomputes h (h is written in pass 1 as well). Total 6MD + D.
    """
    md = m * d
    return {"store_h": 5 * md + d, "recompute": 6 * md + d}[strategy]


def rmsnorm_two_pass_sim(x, r, w, block, eps=1e-6):
    """Imitate a fused kernel that sweeps the columns twice, in chunks of block. No full row is ever kept in registers.

    Pass 1: for each chunk, read x and r, compute h = x + r, write h, and accumulate the sum of squares.
    Pass 2: for each chunk, read h and w, and write y.
    The function assumes that w stays in L2, so it is read from HBM only once. This is the same assumption as the 5MD + D model
    in chapter text section 1.3(b).
    The bytes are counted with the itemsize of the array dtype. To count 4 B per element as the chapter text does,
    pass float32 arrays (float64 arrays give twice the bytes).
    Returns (y, h, bytes).
    """
    hbm = Hbm()
    m, d = x.shape
    h = np.empty_like(x)
    acc = np.zeros(m, dtype=np.float32)
    for s in range(0, d, block):
        e = min(s + block, d)
        hc = hbm.load(x[:, s:e]) + hbm.load(r[:, s:e])
        h[:, s:e] = hbm.store(hc)
        acc += (hc.astype(np.float32) ** 2).sum(axis=1)
    rstd = 1.0 / np.sqrt(acc / d + eps)
    y = np.empty_like(x)
    for s in range(0, d, block):
        e = min(s + block, d)
        hc = hbm.load(h[:, s:e])
        wc = hbm.load(w[s:e])
        y[:, s:e] = hbm.store(hc * rstd[:, None] * wc)
    return y, h, hbm.bytes


def two_pass_report(m, d, bpe=2, bw_tbps=HBM_TBS, eff=EFF):
    """The numbers of chapter text section 1.3(b), plus the time of each strategy."""
    unfused = 8 * m * d + 2 * m + d
    store_h, recompute = two_pass_elems(m, d, "store_h"), two_pass_elems(m, d, "recompute")
    return {
        "unfused_elems": unfused, "store_h_elems": store_h, "recompute_elems": recompute,
        "ratio_store_h": unfused / store_h, "ratio_recompute": unfused / recompute,
        "t_store_h_us": _us(store_h * bpe, bw_tbps, eff), "t_recompute_us": _us(recompute * bpe, bw_tbps, eff),
        "t_unfused_us": _us(unfused * bpe, bw_tbps, eff),
    }


def optimal_buckets(lengths, k):
    """Given a length distribution, the k buckets that give the least padding waste (total padded - total real).

    The method is dynamic programming. The sorted distinct lengths v[0..n-1] are split into k contiguous ranges.
    The largest length in each range becomes its bucket.
    The waste of the range (i..j) = sum(count[t] * (v[j] - v[t])).
    """
    cnt = {}
    for n in lengths:
        cnt[n] = cnt.get(n, 0) + 1
    v = sorted(cnt)
    c = [cnt[x] for x in v]
    n = len(v)
    pc = [0] * (n + 1)          # prefix sum of counts
    pw = [0] * (n + 1)          # prefix sum of count * length
    for i in range(n):
        pc[i + 1] = pc[i] + c[i]
        pw[i + 1] = pw[i] + c[i] * v[i]

    def cost(i, j):             # pad v[i..j] up to v[j]
        return (pc[j + 1] - pc[i]) * v[j] - (pw[j + 1] - pw[i])

    inf = float("inf")
    best = [[inf] * (n + 1) for _ in range(k + 1)]
    cut = [[0] * (n + 1) for _ in range(k + 1)]
    best[0][0] = 0
    for g in range(1, k + 1):
        for j in range(1, n + 1):
            for i in range(g - 1, j):
                val = best[g - 1][i] + cost(i, j - 1)
                if val < best[g][j]:
                    best[g][j], cut[g][j] = val, i
    buckets, j = [], n
    for g in range(k, 0, -1):
        buckets.append(v[j - 1])
        j = cut[g][j]
    return sorted(buckets)

# -*- coding: utf-8 -*-
"""ex11: Nsight Compute (ncu) metric triage and determinism audit (solution module, NumPy). Problem file: `exercises/problems/ex11_ncu_triage.md`.

The ncu tables here are *numbers made up for practice*, not real measurements. The thresholds are adjustable rules of thumb (heuristics).
"""
import math
import re
import struct


def _f32(v):
    """Round a float value to float32. Use this to imitate float32 addition without numpy."""
    return struct.unpack("<f", struct.pack("<f", float(v)))[0]

# ---------------------------------------------------------------------------------------
# Problem 1. Classify memory-bound, compute-bound, and latency-bound
# ---------------------------------------------------------------------------------------


def classify_bound(sm_pct, dram_pct):
    """First-pass classification from two numbers in the SpeedOfLight section:
    Compute (SM) Throughput and DRAM Throughput, both as % of peak.

    Solution: if both are low (< 40), no resource is saturated, so the kernel is latency-bound.
    Then look at the stalls, the occupancy, and the launch overhead.
    If dram ≥ 60 and dram is higher than sm, the kernel is memory-bound.
    If sm ≥ 60 and sm ≥ dram (dram is not higher), the kernel is compute-bound.
    Anything else (both high, or medium) is balanced.
    Examples: (sm 12, dram 87) is memory. (85, 30) is compute. (18, 22) is latency. (75, 80) is memory, because dram is higher and ≥ 60.
    (50, 50) is balanced.
    Apply the rules in the order given above.
    """
    if sm_pct < 40 and dram_pct < 40:
        return "latency-bound"
    if dram_pct >= 60 and dram_pct > sm_pct:
        return "memory-bound"
    if sm_pct >= 60 and sm_pct >= dram_pct:
        return "compute-bound"
    return "balanced"


# ---------------------------------------------------------------------------------------
# Problem 2. Occupancy limiter
# ---------------------------------------------------------------------------------------
SM_REGS, SM_SMEM, SM_THREADS, SM_BLOCKS, SM_WARPS = 65536, 233472, 2048, 32, 64  # B300 SM: 228 KiB = 233,472 B of SMEM per SM
SMEM_RESERVED_PER_BLOCK = 1024


def occupancy_limiter(threads, regs_per_thread, smem_per_block):
    """Return (blocks per SM, limiting factor, theoretical occupancy). This simple model ignores the register allocation granularity.
    If there is a tie, join the names of the limiting factors with '+' (for example, 'registers+smem').

    Solution: threads = 256, regs = 128, smem = 48 KiB.
      Registers: 65536 // (128 · 256) = 2 blocks.
      SMEM: 233472 // (49152 + 1024) = 4 blocks. Here 1024 bytes (1 KiB) is reserved per block.
      Threads: 2048 // 256 = 8 blocks.
      Result: the minimum is 2 blocks, so registers are the bottleneck. Occupancy = 2 · 8 warps / 64 = 25%.
    """
    limits = {
        "registers": SM_REGS // (regs_per_thread * threads),
        "smem": SM_SMEM // (smem_per_block + SMEM_RESERVED_PER_BLOCK) if smem_per_block else SM_BLOCKS,
        "threads": SM_THREADS // threads,
        "blocks": SM_BLOCKS,
    }
    blocks = min(limits.values())
    name = "+".join(k for k in limits if limits[k] == blocks)      # on a tie, more than one resource limits the blocks
    warps = blocks * math.ceil(threads / 32)
    return blocks, name, min(warps, SM_WARPS) / SM_WARPS


# ---------------------------------------------------------------------------------------
# Problem 3. Warp stall reason → fix
# ---------------------------------------------------------------------------------------
STALL_FIX = {
    "long_scoreboard": "prefetch_cp_async_or_improve_locality",   # global memory latency: cp.async/TMA pipeline, reuse data
    "short_scoreboard": "reduce_smem_sfu_dependency",             # SMEM/SFU latency: more ILP, change the tiling
    "barrier": "fix_sync_imbalance_or_use_warp_specialization",   # waiting at cute.arch.sync_threads(): uneven work
    "mio_throttle": "reduce_smem_instructions_vectorize",         # SMEM/special instruction queue is full: vector loads
    "lg_throttle": "vectorize_global_loads",                      # global load/store instruction queue is full
    "math_pipe_throttle": "use_tensor_cores_or_lower_precision",  # ALU pipe is full
    "wait": "increase_ilp",                                       # fixed-latency dependency
    "no_instructions": "check_icache_branching",
    "branch_resolving": "reduce_divergence_simplify_branches",    # waiting for a branch to resolve: less divergence, simpler branches
    "not_selected": "none_issue_slots_busy",                      # healthy signal: other warps are issuing
}


def top_stall_fix(stalls):
    """Pick the largest entry in the stall dictionary, and its fix. 'not_selected' and 'selected' are not bottlenecks, so skip them.
    A value of 0 is not a cause either. If no candidate is left, return ('none', 'unknown').
    """
    cand = {k: v for k, v in stalls.items() if k not in ("selected", "not_selected") and v > 0}
    if not cand:
        return "none", "unknown"
    reason = max(cand, key=lambda k: cand[k])
    return reason, STALL_FIX.get(reason, "unknown")


# ---------------------------------------------------------------------------------------
# Problem 4. Coalescing (sectors per request) and SMEM bank conflicts
# ---------------------------------------------------------------------------------------


def sectors_per_request(stride_elems, elem_bytes=4, warp=32, sector=32):
    """Number of 32 B sectors that a warp touches when it reads `a[tid * stride]` (this is the sectors/request value of ncu).

    Solution: stride 1 with 4 B per value gives 32 × 4 = 128 B contiguous, which is 4 sectors (the ideal).
    Stride 2 spans 256 B, which is 8 sectors. Stride 32 puts each thread 128 B apart, which is 32 sectors.
    Efficiency = 4 / actual sectors.
    """
    addrs = [t * stride_elems * elem_bytes for t in range(warp)]
    return len({a // sector for a in addrs})


def bank_conflict_ways(stride_words, banks=32):
    """n-way conflict count for a warp access `s[tid * stride]` to shared memory in 4 B words = gcd(stride, 32).
    An odd stride has no conflict (1-way).
    A stride of 0 is a broadcast, where all lanes read the same word, so it is 1-way.
    (8 B and 16 B elements follow different phase rules, so this formula is not used for them.)
    """
    if stride_words == 0:
        return 1                      # stride 0 is a broadcast (all lanes read the same word), so it is 1-way
    return math.gcd(stride_words, banks)


# ---------------------------------------------------------------------------------------
# Problem 5. Overall triage
# ---------------------------------------------------------------------------------------


def triage(t):
    """Map an ncu table (dict) to (classification, fix key).

    Input keys: sm_pct, dram_pct, duration_us, sectors_per_request, and stalls (dict).
    Order of the checks:
      1. If duration < 10 µs and both percentages are below 40%, the kernel is launch-bound.
         Fix: fuse kernels or use a CUDA graph.
      2. classify_bound.
      3. Memory-bound: if sectors/request > 4.5, coalescing is poor, so use fix_coalescing.
         Otherwise, reduce the bytes (fuse or compress).
      4. Compute-bound: use the fix for the top stall.
      5. Latency-bound: use the fix for the top stall, and also check the occupancy.
    """
    sm, dram, dur = t["sm_pct"], t["dram_pct"], t["duration_us"]
    if dur < 10 and sm < 40 and dram < 40:
        return "launch-bound", "fuse_kernels_or_cuda_graph"
    kind = classify_bound(sm, dram)
    if kind == "memory-bound":
        if t.get("sectors_per_request", 4.0) > 4.5:
            return kind, "fix_coalescing"
        return kind, "reduce_bytes_fuse_or_compress"
    return kind, top_stall_fix(t["stalls"])[1]


# ---------------------------------------------------------------------------------------
# Problem 6. Determinism audit
# ---------------------------------------------------------------------------------------


def float_sum_distinct_results(n=20000, trials=30, seed=0):
    """Number of different results when the same float32 array is summed in different orders.
    This imitates the arrival order of cute.arch.atomic_add (PTX atom.global.add.f32).

    Solution: floating-point addition is not associative. Changing the order changes the last bits.
    If there are 2 or more results, an atomic_add-based reduction is non-deterministic.
    """
    import numpy as np                              # only this function uses the numpy random sequence

    rng = np.random.default_rng(seed)
    x = (rng.normal(size=n) * np.logspace(-3, 3, n)).astype(np.float32)
    results = set()
    for _ in range(trials):
        p = rng.permutation(n)
        s = np.float32(0)
        for v in x[p]:                               # sequential float32 accumulation (np.add.reduce is not used, because it sums in pairs)
            s = np.float32(s + v)
        results.add(float(s))
    return len(results)


def fixed_tree_sum(x):
    """Pairwise tree sum with a fixed order. The same input always gives the same bits. This is the shape of a deterministic reduction."""
    v = [_f32(t) for t in x]
    while len(v) > 1:
        if len(v) % 2:
            v.append(0.0)
        v = [_f32(v[i] + v[i + 1]) for i in range(0, len(v), 2)]   # float32 + float32 → float32
    return float(v[0])


def determinism_audit(source):
    """Return a sorted list of the non-determinism risk ids found in the source string.
    This is a keyword check (lint), not a proof. The function removes '#' comments first,
    so a commented-out setting does not count as a setting.
    """
    source = re.sub(r"#.*", "", source)
    f = []
    has_cpp_float_atomic = bool(
        re.search(r"atomicAdd\s*\(", source)
        and re.search(r"\b(float|half|__half|__nv_bfloat16|bfloat16)\b", source)
    )
    has_cute_float_atomic = bool(
        re.search(r"\b(?:cute\.)?arch\.atomic_add\s*\(", source)
        and not re.search(r"\b(?:Int32|Int64|UInt32|UInt64)\b", source)
    )
    if has_cpp_float_atomic or has_cute_float_atomic:
        f.append("float_atomicAdd")
    if re.search(r"scatter_add_|index_add_|index_put_\(.*accumulate\s*=\s*True", source):
        f.append("scatter_add")
    if re.search(r"cudnn\.benchmark\s*=\s*True", source):
        f.append("cudnn_benchmark")
    if "use_deterministic_algorithms(True)" not in source:
        f.append("missing_deterministic_flag")
    if re.search(r"matmul|nn\.Linear|@", source) and "CUBLAS_WORKSPACE_CONFIG" not in source:
        f.append("missing_cublas_workspace_config")
    if "manual_seed" not in source:
        f.append("unseeded")
    return sorted(f)

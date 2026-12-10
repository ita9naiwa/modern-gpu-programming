#!/usr/bin/env python3
"""make_ch09_gifs.py -- four animated figures for FlashAttention (chapters/ch09.tex -> New Ch 11, deterministic, Pillow only).

  python3 scripts/make_ch09_gifs.py [--out-dir DIR] [--sheet-dir DIR]

  ch09-fig02             Online softmax 2-tile streaming trace matching §2.4 (s = [1, 3 | 2, 5], v = [2, -1 | 4, 0.5],
                         exact O / l = 0.498941 vs unrescaled bug -0.0138; asserted)
  ch09-loop-order        FlashAttention-1 (K/V outer, Q inner) vs FlashAttention-2 (Q outer, K/V inner): N = 8192, d = 128,
                         FP16, 64 blocks of 128 tokens; HBM tally per outer step, 388 MiB vs 260 MiB (asserted)
  ch09-fig05             8x8 block mask (Q0..Q7 x K0..K7, sink + 2-tile local window): 21 computed, 15 causal-only skipped, 28 upper-diagonal skipped
  ch09-fig03             FlashAttention-3 ping-pong schedule: Producer TMA + 2 Consumer warpgroups alternating Tensor Core GEMM and MUFU exp
"""
from anim_common import *


# ------------------------------------------------------------------ 0. Online softmax 2-tile trace (ch09-fig02, §2.4)
def online_softmax_panels():
    s = [1.0, 3.0, 2.0, 5.0]
    v = [2.0, -1.0, 4.0, 0.5]
    # Tile 0: s=[1, 3], v=[2, -1]
    m0 = 3.0
    p0 = [math.exp(1.0 - m0), math.exp(3.0 - m0)]
    l0 = sum(p0)
    O0 = p0[0] * v[0] + p0[1] * v[1]
    # Tile 1: s=[2, 5], v=[4, 0.5]
    m1 = 5.0
    alpha = math.exp(m0 - m1)
    p1 = [math.exp(2.0 - m1), math.exp(5.0 - m1)]
    l1 = alpha * l0 + sum(p1)
    O1 = alpha * O0 + (p1[0] * v[2] + p1[1] * v[3])
    out_online = O1 / l1
    # Single-pass exact & unrescaled bug
    w_exact = [math.exp(x - 5.0) for x in s]
    out_exact = sum(w * val for w, val in zip(w_exact, v)) / sum(w_exact)
    l_bug = l0 + sum(p1)
    O_bug = O0 + (p1[0] * v[2] + p1[1] * v[3])
    out_bug = O_bug / l_bug
    assert abs(l0 - 1.135335) < 1e-5 and abs(O0 - (-0.729329)) < 1e-5
    assert abs(alpha - 0.135335) < 1e-5
    assert abs(l1 - 1.203438) < 1e-5 and abs(O1 - 0.600444) < 1e-5
    assert abs(out_online - out_exact) < 1e-12 and abs(out_online - 0.498941) < 1e-6
    assert abs(out_bug - (-0.013812)) < 1e-5

    def draw_tiles(p, active_tile=None, weights=None, m_val=None):
        for idx in range(4):
            tj = idx // 2
            x = 18 + idx * 96 + (14 if tj == 1 else 0)
            hi = (active_tile is None) or (tj == active_tile) or (active_tile == 2)
            col = BLUE if tj == 0 else GREEN
            p.rect(x, 60, 90, 54, fill=tint(col, 0.16 if hi else 0.05), outline=col if hi else MUTED, width=1.5 if hi else 1.0)
            p.text(x + 45, 74, "s[%d]=%g" % (idx, s[idx]), 15, bold=hi, mono=True, anchor="mm")
            p.text(x + 45, 98, "v[%d]=%g" % (idx, v[idx]), 15, fill=MUTED, mono=True, anchor="mm")
            if weights is not None and weights[idx] is not None:
                bh = max(4, round(weights[idx] * 64))
                p.rect(x + 17, 186 - bh, 56, bh, fill=tint(col, 0.55), outline=col, width=1.1)
                p.text(x + 45, 198, "%.4f" % weights[idx], 15, mono=True, anchor="mm")
        p.text(111, 42, "Tile 0 (j = 0..1)", 15, bold=True, fill=BLUE, anchor="mm")
        p.text(317, 42, "Tile 1 (j = 2..3)", 15, bold=True, fill=GREEN, anchor="mm")
        if m_val is not None:
            p.rect(430, 56, 196, 154, fill=CELL, outline=MUTED, width=1.2)
            for k, (lbl, val, c) in enumerate(m_val):
                p.text(442, 72 + k * 32, lbl, 15, fill=MUTED)
                p.text(614, 72 + k * 32, val, 15, bold=True, mono=True, fill=c, anchor="ra")

    panels = []
    # Frame 0: Start
    p = Panel("Online softmax: stream two tiles without storing S",
              ["Worked trace (§2.4): scores s = [1, 3 | 2, 5], values v = [2, -1 | 4, 0.5], tile size = 2.",
               "Registers hold only running max m, sum l, and unnormalized output O."])
    draw_tiles(p, active_tile=None, m_val=[("m", "-∞", TEXT), ("α", "–", MUTED), ("l", "0", TEXT), ("O", "0", TEXT)])
    p.text(24, 244, "Update rule per tile: m_new = max(m, tile_max),  α = exp(m - m_new)", 15, mono=True)
    p.text(24, 272, "l = α·l + Σ exp(s - m_new),   O = α·O + Σ exp(s - m_new)·v", 15, mono=True, fill=BLUE)
    panels.append(p)

    # Frame 1: Tile 0
    p = Panel("Step 1 — Tile 0 (s = [1, 3]): m = 3, α = 0",
              ["Local weights relative to m = 3: exp([1-3, 3-3]) = [0.1353, 1.0000].",
               "Running state: l = 1.135335, O = 0.135335·2 + 1·(-1) = -0.729329."])
    draw_tiles(p, active_tile=0, weights=[p0[0], p0[1], None, None],
               m_val=[("m_new", "3", BLUE), ("α", "0", MUTED), ("l", "1.135335", TEXT), ("O", "-0.729329", TEXT)])
    p.text(24, 238, "p_0 = [e^-2, e^0] = [0.135335, 1.000000]", 15, mono=True, fill=BLUE)
    p.text(24, 266, "O_0 = 0.135335×2 + 1×(-1) = -0.729329  (kept unnormalized)", 15, mono=True)
    panels.append(p)

    # Frame 2: Rescale when Tile 1 raises max 3 -> 5 (Static Keyframe Top)
    p = Panel("Step 2a — Tile 1 raises max 3 → 5: rescale Tile 0 by α",
              ["New tile [2, 5] raises m from 3 to 5, so α = exp(3 - 5) = e^-2 = 0.135335.",
               "Both old l and old O shrink by α to shift onto the new reference m = 5."])
    draw_tiles(p, active_tile=2, weights=[alpha * p0[0], alpha * p0[1], p1[0], p1[1]],
               m_val=[("m: 3 → 5", "5", AMBER), ("α = e^(3-5)", "0.135335", AMBER),
                      ("α · l_0", "0.153651", BLUE), ("α · O_0", "-0.098704", BLUE)])
    p.rect(18, 230, 608, 68, fill=tint(AMBER, 0.15), outline=AMBER, width=1.3)
    p.text(30, 244, "Tile 0 rescaled: [0.1353, 1.0000] × 0.135335 → [0.0183, 0.1353]", 15, bold=True, fill=AMBER)
    p.text(30, 270, "Tile 1 weights:  exp([2 - 5, 5 - 5])         = [0.0498, 1.0000]", 15, mono=True)
    panels.append(p)

    # Frame 3: Accumulate Tile 1
    p = Panel("Step 2b — Accumulate Tile 1 into rescaled (l, O)",
              ["Add Tile 1's sum (1.049787) and weighted V (0.699148) to rescaled (α·l_0, α·O_0).",
               "Every term now shares the exact global reference m = 5."])
    draw_tiles(p, active_tile=2, weights=[alpha * p0[0], alpha * p0[1], p1[0], p1[1]],
               m_val=[("m_final", "5", GREEN), ("α", "0.135335", AMBER),
                      ("l_final", "1.203438", GREEN), ("O_final", "0.600444", GREEN)])
    p.text(24, 238, "l = 0.153651 + (0.049787 + 1.000000)   = 1.203438", 15, mono=True)
    p.text(24, 266, "O = -0.098704 + (0.049787×4 + 1×0.5)   = 0.600444", 15, mono=True, fill=GREEN)
    panels.append(p)

    # Frame 4: Final normalize O / l == exact naive vs unrescaled bug (Static Keyframe Bottom)
    p = Panel("Final epilogue: O / l = 0.498941 (exact, 0 approximation)",
              ["Dividing O / l once at the end matches single-pass softmax·V exactly.",
               "Omitting α mixes m = 3 and m = 5 bases and flips the sign to -0.0138."])
    p.rect(20, 56, 294, 150, fill=tint(GREEN, 0.14), outline=GREEN, width=1.6)
    p.text(167, 78, "Online softmax (with α rescale)", 15, bold=True, fill=GREEN, anchor="mm")
    p.text(167, 112, "O / l = 0.600444 / 1.203438", 15, mono=True, anchor="mm")
    p.text(167, 146, "= 0.498941", 22, bold=True, mono=True, fill=GREEN, anchor="mm")
    p.text(167, 182, "Exact naive: 0.498941 (|err| = 0)", 15, fill=TEXT, anchor="mm")

    p.rect(328, 56, 294, 150, fill=tint(ROSE, 0.14), outline=ROSE, width=1.6)
    p.text(475, 78, "Bug: omit rescale (α = 1)", 15, bold=True, fill=ROSE, anchor="mm")
    p.text(475, 112, "O / l = -0.030181 / 2.185122", 15, mono=True, anchor="mm")
    p.text(475, 146, "= -0.013812", 22, bold=True, mono=True, fill=ROSE, anchor="mm")
    p.text(475, 182, "Wrong sign! Tile 0 7.39× too heavy", 15, fill=ROSE, anchor="mm")

    p.rect(20, 226, 602, 66, fill=CELL, outline=MUTED, width=1.1)
    p.text(32, 242, "Saved for bwd: L = m + ln(l) = 5 + ln(1.203438) = 5.185183", 15, mono=True)
    p.text(32, 268, "Rebuilds P = exp(s - L) = [0.0152, 0.1125, 0.0414, 0.8310] in SRAM", 15, fill=MUTED)
    panels.append(p)
    return panels


# ------------------------------------------------------------------ 1. loop order
NB = 64                      # blocks of 128 tokens at N = 8192
TENSOR = 2.0                 # MiB per tensor (8192 x 128 x 2 B)


def tally(order, n):
    """HBM MiB after n of 64 outer steps: (Q, K/V, O)"""
    blk = TENSOR / NB
    if order == 1:           # K/V outer: per step one K/V block; Q re-read; O read and written
        return TENSOR * n, 2 * blk * n, 2 * TENSOR * n
    return blk * n, 2 * TENSOR * n, blk * n      # Q outer: per step one Q block; K and V read in full; O block written once


def check_loop():
    q, kv, o = tally(1, NB)
    assert (q, kv, o) == (128.0, 4.0, 256.0) and q + kv + o == 388.0       # table of the chapter
    q, kv, o = tally(2, NB)
    assert (q, kv, o) == (2.0, 256.0, 2.0) and q + kv + o == 260.0


def loop_panel(n, labels=False, ratio=False):
    p = Panel("Loop order and HBM traffic",
              ["One head, N = 8192, d = 128, FP16. Outer step %d of 64." % n,
               "FA-1 re-reads Q and re-reads and writes O; FA-2 re-reads K and V, writes O once."] if not ratio else
              ["388 ÷ 260 ≈ 1.5× less traffic (uncached, (m, ℓ) ignored). FA-2 also gives",
               "each CTA its own query rows, so the work spreads over all SMs."])
    for i, (nm, c) in enumerate((("Q", BLUE), ("K, V", AMBER), ("O", GREEN))):
        p.rect(420 + i * 66, 14, 12, 12, fill=tint(c, 0.7)); p.text(436 + i * 66, 11, nm, 15)
    for order, gx in ((1, 40), (2, 368)):
        gy, cs = 62, 3.0
        p.text(gx, 38, "FA-1: K/V outer, Q inner" if order == 1 else "FA-2: Q outer, K/V inner", 15, bold=True)
        p.rect(gx, gy, NB * cs, NB * cs, fill=CELL, outline=MUTED, width=1.0)
        if order == 1:
            p.rect(gx, gy, (n - 1) * cs, NB * cs, fill=tint(MUTED, 0.22))
            p.rect(gx + (n - 1) * cs, gy, cs, NB * cs, fill=AMBER)
        else:
            p.rect(gx, gy, NB * cs, (n - 1) * cs, fill=tint(MUTED, 0.22))
            p.rect(gx, gy + (n - 1) * cs, NB * cs, cs, fill=BLUE)
        p.text(gx, gy + NB * cs + 2, "j: K/V block, i: Q block", 15, fill=MUTED)
        q, kv, o = tally(order, n)
        sc = 0.56
        x = gx
        for v, c in ((q, BLUE), (kv, AMBER), (o, GREEN)):
            if v * sc >= 0.5:
                p.rect(x, 278, v * sc, 26, fill=tint(c, 0.7))
            x += v * sc
        if labels:
            p.text(x + 6, 291, "%d MiB" % round(q + kv + o), 17, bold=True, anchor="lm")
    p.text(618, 290, "", 15)
    return p


def loop_panels():
    check_loop()
    out = [loop_panel(n) for n in (1, 16, 32, 48, 64)]
    out.append(loop_panel(64, labels=True))
    out.append(loop_panel(64, labels=True, ratio=True))
    return out


# ------------------------------------------------------------------ 2. block-sparse skip
T = 8


def mask():
    """sink (tile 0) + local window of 2 tiles (own tile and the one before it), causal"""
    return [[1 if (j <= i and (j == 0 or j >= i - 1)) else 0 for j in range(T)] for i in range(T)]


def sparse_panel(r):
    M = mask()
    per = [sum(row) for row in M]
    assert per == [1, 2, 3, 3, 3, 3, 3, 3] and sum(per) == 21                  # chapter: 1, 2, 3, 3, 3, 3, 3, 3 = 21 tiles
    assert sum(1 for i in range(T) for j in range(T) if j <= i) == 36           # causal tiles
    cs, gx, gy = 26, 44, 68
    final = r is None
    rr = T - 1 if final else r
    title = "Block-sparse mask over an 8 × 8 tile grid" if final else "Query tile Q%d: which K/V tiles does the loop visit?" % r
    p = Panel(title, ["Sink (tile 0) + local window (own tile and the one before): 21 of 64 tiles = 32.8 %",
                      "(causal alone: 36 = 56.25 %)."] if final else
              ["if not block_mask[i][j]: continue  → no HBM load, no MMA for that tile."])
    for j in range(T):
        p.text(gx + j * cs + cs / 2, gy - 12, "K%d" % j, 15, fill=MUTED, anchor="mm")
    for i in range(T):
        p.text(gx - 8, gy + i * cs + cs / 2, "Q%d" % i, 15, fill=TEXT if (not final and i == r) else MUTED,
               bold=(not final and i == r), anchor="rm")
        for j in range(T):
            if i > rr:
                fill = CELL
            elif M[i][j]:
                fill = tint(GREEN, 0.65)
            elif j <= i:
                fill = tint(BLUE, 0.35)
            else:
                fill = tint(MUTED, 0.28)
            p.rect(gx + j * cs, gy + i * cs, cs, cs, fill=fill, outline=MUTED, width=1.0)
    if not final:
        p.rect(gx, gy + r * cs, T * cs, cs, outline=ROSE, width=2.4)
        done = sum(per[: r + 1])
        for j in range(T):
            y = 68 + j * 22
            if M[r][j]:
                p.text(274, y, "K%d: load K, V tile + MMA" % j, 15, fill=GREEN, bold=True)
            else:
                p.text(274, y, "K%d: continue (skipped)" % j, 15, fill=MUTED)
        p.text(274, 68 + 8 * 22 + 8, "tiles computed so far: %d" % done, 17, bold=True)
    else:
        for k, (txt, col) in enumerate((("21 sink + local: computed", tint(GREEN, 0.65)),
                                        ("15 causal only: skipped here", tint(BLUE, 0.35)),
                                        ("28 gray upper-diagonal: never", tint(MUTED, 0.28)))):
            p.rect(274, 72 + k * 36, 22, 22, fill=col, outline=MUTED, width=1.0)
            p.text(306, 83 + k * 36, txt, 17, anchor="lm")
        p.text(274, 192, "21 + 15 = 36 causal tiles", 17, fill=MUTED)
        p.text(274, 232, "21 / 64 = 32.8 %", 28, fill=GREEN, bold=True)
    return p


def sparse_panels():
    out = [sparse_panel(r) for r in range(T)]
    out.append(sparse_panel(None))
    return out


# ------------------------------------------------------------------ 3. ping-pong
PX, X0 = 36.5, 128


def pp_schedule():
    wg1 = [("G", 0, 2), ("S", 2, 3), ("G", 4, 6), ("S", 6, 7), ("G", 8, 10), ("S", 10, 11)]
    wg2 = [("G", 2, 4), ("S", 4, 5), ("G", 6, 8), ("S", 8, 9), ("G", 10, 12), ("S", 12, 13)]
    prod = [("T", 0, 2), ("T", 2, 4), ("T", 4, 6), ("T", 6, 8), ("T", 8, 10), ("T", 10, 12)]
    return prod, wg1, wg2


def pp_bars(p, y, bars, t):
    for kind, a, b in bars:
        if a >= t:
            continue
        b = min(b, t)
        col = BLUE if kind == "T" else (GREEN if kind == "G" else AMBER)
        p.rect(X0 + a * PX, y, (b - a) * PX, 28, fill=tint(col, 0.52), outline=col, width=1.1)
        if (kind == "T" and b - a >= 1.2) or (kind == "G" and b - a >= 1.5) or (kind == "S" and b - a >= 0.99):
            lbl = ("TMA K,V" if b - a >= 1.9 else "TMA") if kind == "T" else ("GEMM" if kind == "G" else "exp")
            p.text(X0 + (a + b) / 2 * PX, y + 14, lbl, 15, anchor="mm")


def pp_panel(title, cap, t, two=True, summary=False):
    p = Panel(title, cap)
    p.rect(14, 38, 12, 12, fill=tint(BLUE, 0.52), outline=BLUE); p.text(30, 35, "Producer TMA", 15)
    p.rect(164, 38, 12, 12, fill=tint(GREEN, 0.52), outline=GREEN); p.text(180, 35, "GEMM (Tensor Cores)", 15)
    p.rect(376, 38, 12, 12, fill=tint(AMBER, 0.52), outline=AMBER); p.text(392, 35, "softmax exp (MUFU)", 15)
    prod, wg1, wg2 = pp_schedule()
    if not summary:
        single = [("G", 0, 2), ("S", 2, 3), ("G", 3, 5), ("S", 5, 6), ("G", 6, 8), ("S", 8, 9), ("G", 9, 11), ("S", 11, 12)]
        if two:
            p.text(X0 - 8, 76, "Producer", 15, bold=True, fill=BLUE, anchor="rm")
            pp_bars(p, 62, prod, t)
        y1 = 104 if two else 84
        p.text(X0 - 8, y1 + 14, "Cons WG 1", 15, bold=True, anchor="rm")
        pp_bars(p, y1, single if not two else wg1, t)
        if two:
            p.text(X0 - 8, 160, "Cons WG 2", 15, bold=True, anchor="rm")
            pp_bars(p, 146, wg2, t)
        ty = 198 if two else 148
        p.text(X0 - 8, ty + 14, "Tensor Cores", 15, fill=GREEN, bold=True, anchor="rm")
        busy = [(a, b) for k, a, b in (single if not two else wg1 + wg2) if k == "G"]
        for a, b in busy:
            if a < t:
                p.rect(X0 + a * PX, ty, (min(b, t) - a) * PX, 28, fill=tint(GREEN, 0.55), outline=GREEN, width=1.0)
        p.line(X0 + t * PX, 58, X0 + t * PX, ty + 32, ROSE, 1.4)
        if two and t >= 5:
            for tt in (2, 4, 6, 8):
                if tt < t:
                    p.arrow(X0 + tt * PX, 134 if tt % 4 == 2 else 172, X0 + tt * PX, 144 if tt % 4 == 2 else 134, ROSE, 1.2)
            p.text(X0, 242, "bar.sync alternates Tensor Core turns between WG 1 & WG 2", 15, fill=ROSE)
    else:
        single = [("G", 0, 2), ("S", 2, 3), ("G", 3, 5), ("S", 5, 6), ("G", 6, 8), ("S", 8, 9), ("G", 9, 11), ("S", 11, 12)]
        p.text(X0 - 8, 84, "(a) 1 WG", 15, bold=True, anchor="rm")
        p.text(X0 - 8, 104, "TC lane", 15, fill=GREEN, anchor="rm")
        for k, a, b in single:
            if k == "G":
                p.rect(X0 + a * PX, 88, (b - a) * PX, 28, fill=tint(GREEN, 0.55), outline=GREEN, width=1.0)
            else:
                p.rect(X0 + a * PX, 88, (b - a) * PX, 28, fill=tint(ROSE, 0.16), outline=ROSE, width=1.0)
        p.text(X0 + 2.0 * PX, 126, "Tensor Core idle gaps while MUFU evaluates exp", 15, fill=ROSE)
        p.text(X0 - 8, 204, "(b) Ping-pong", 15, bold=True, anchor="rm")
        p.text(X0 - 8, 224, "TC lane", 15, fill=GREEN, anchor="rm")
        p.rect(X0, 208, 12 * PX, 28, fill=tint(GREEN, 0.55), outline=GREEN, width=1.2)
        p.text(320, 252, "100% Tensor Core occupancy: MUFU exp hides behind peer WG GEMM", 15, fill=GREEN, bold=True, anchor="ma")
    return p


def pp_panels():
    out = [pp_panel("One warpgroup: the Tensor Cores wait during softmax", ["GEMM, then exp on the MUFU, then the next GEMM.",
                                                                            "The Tensor Cores idle while the exp runs."], 12, two=False),
           pp_panel("Ping-pong: WG 2 GEMM runs while WG 1 runs softmax", ["Producer TMA prefetches K, V tiles; WG 1 runs GEMM then MUFU exp,", "while WG 2 immediately occupies the Tensor Cores."], 3.5),
           pp_panel("Ping-pong: the turns alternate", ["Each warpgroup waits for its turn on a named barrier (bar.sync).", ""], 6.5),
           pp_panel("Ping-pong: steady-state overlap", ["While one consumer warpgroup evaluates exp on MUFU (amber),", "the other occupies the Tensor Cores (green)."], 10.5),
           pp_panel("Ping-pong: both warpgroups, same pattern", ["The schedule repeats for every K/V tile.", ""], 13),
           pp_panel("Ping-pong schedule: eliminate Tensor Core idle gaps",
                    ["Producer TMA feeds SMEM ring; bar.sync alternates WG 1 and WG 2",
                     "so MUFU softmax hides behind the peer warpgroup's WGMMA."], 13, summary=True)]
    return out


def main():
    a = cli()
    emit(a.out_dir, "ch09-fig02", online_softmax_panels(), [2, 4], a.sheet_dir, static=True)
    emit(a.out_dir, "ch09-loop-order", loop_panels(), [2, 6], a.sheet_dir)
    emit(a.out_dir, "ch09-fig05", sparse_panels(), [3, 8], a.sheet_dir, static=True)
    emit(a.out_dir, "ch09-fig03", pp_panels(), [4, 5], a.sheet_dir, static=True)


if __name__ == "__main__":
    main()

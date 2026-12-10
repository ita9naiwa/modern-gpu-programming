#!/usr/bin/env python3
"""make_ch08_gifs.py -- animated figures & lab static views for New Ch 09 (old ch08) (deterministic, Pillow/SVG).

  python3 scripts/make_ch08_gifs.py [--out-dir DIR] [--sheet-dir DIR]

  ch08-fig03             1-CTA (CtaGroup.ONE, 48 KiB/CTA, 85.3 FLOP/B) vs 2-CTA Pair-UMMA (CtaGroup.TWO, 32 KiB/CTA, 128 FLOP/B)
  ch08-mcast-masks       multicast masks of CTA 0 in a 4x4 cluster with a 2-CTA MMA atom (2,1): A 0x1111, B 0x0005, C 0x333f, arr 5
  ch08-tmem-lifecycle    5-step CuTe Python TMEM lifecycle (labs/ch08_tmem_lifecycle_cute_b300.py): mma_mbar, TmemAllocator, warps 0..3
  web/color/ch08-fig04.svg   static default-state diagram for interactive lab ch08-fig04
  web/color/ch08-fig05.svg   static default-state diagram for interactive lab ch08-fig05
"""
import math
from anim_common import *


# ------------------------------------------------------------------ 0. ch08-fig03 (1-CTA vs 2-CTA Pair-UMMA & SMEM intensity)
def _sm_pair_card(p, x, y, w, h, hdr, a_lbl, b_lbl, b_col, tmem_lbl, smem_lbl, accent):
    p.rect(x, y, w, h, fill=tint(accent, 0.05), outline=accent, width=1.5)
    p.text(x + 10, y + 7, hdr, 15, bold=True, fill=accent)
    p.rect(x + 10, y + 32, w - 20, 34, fill=tint(BLUE, 0.16), outline=BLUE, width=1.1)
    p.text(x + w / 2, y + 49, a_lbl, 15, bold=True, fill=BLUE, anchor="mm")
    p.rect(x + 10, y + 72, w - 20, 38, fill=tint(b_col, 0.16), outline=b_col, width=1.1)
    p.text(x + w / 2, y + 91, b_lbl, 15, bold=True, fill=b_col, anchor="mm")
    p.text(x + w / 2, y + 120, smem_lbl, 15, mono=True, fill=TEXT, anchor="mm")
    p.rect(x + 10, y + 136, w - 20, 36, fill=tint(GREEN, 0.14), outline=GREEN, width=1.1)
    p.text(x + w / 2, y + 154, tmem_lbl, 15, bold=True, fill=GREEN, anchor="mm")


def fig03_panels():
    """White-paper 4-frame progression for §6.1: 1-CTA (85.3 FLOP/B) -> TMA mcast -> 2-CTA CtaGroup.TWO (128 FLOP/B) -> B300 TFLOP/s."""
    out = []

    # Frame 0: (a) 1-CTA Mode (CtaGroup.ONE)
    p = Panel("(a) 1-CTA Mode (CtaGroup.ONE, 128×256, bK=64)",
              ["Each CTA loads full B (32 KiB) + A (16 KiB) = 48 KiB/CTA (96 KiB total).",
               "4,194,304 FLOP / 49,152 B = 85.3 FLOP/B; TMEM: 256/512 cols/SM (0 regs)."])
    p.box(160, 36, 320, 28, "HBM / L2: 96 KiB across 2 CTAs", fill=CELL, outline=MUTED, bold=True)
    _sm_pair_card(p, 20, 78, 282, 182, "SM 0 · CTA 0 (independent)",
                  "SMEM A0: 128×64 (16 KiB)", "SMEM B: 256×64 (32 KiB)", AMBER,
                  "TMEM D0: 256 / 512 cols/SM", "48 KiB/CTA · 85.3 FLOP/B", BLUE)
    _sm_pair_card(p, 338, 78, 282, 182, "SM 1 · CTA 1 (independent)",
                  "SMEM A1: 128×64 (16 KiB)", "B (dup): 256×64 (32 KiB)", ROSE,
                  "TMEM D1: 256 / 512 cols/SM", "48 KiB/CTA · 85.3 FLOP/B", BLUE)
    p.arrow(260, 64, 161, 78, AMBER, 1.5)
    p.arrow(380, 64, 479, 78, ROSE, 1.5)
    p.box(20, 272, 600, 38, "2 separate 1-CTA MMAs · duplicate 32 KiB B in SMEM",
          fill=tint(ROSE, 0.08), outline=ROSE, color=ROSE, bold=True)
    out.append(p)

    # Frame 1: 1-CTA + TMA Multicast
    p = Panel("1-CTA + TMA Multicast: Saves L2, Not SMEM",
              ["TMA multicast sends B once from L2 (64 KiB total), yet both SMs store",
               "the full 32 KiB B tile in SMEM -> 48 KiB/CTA and 85.3 FLOP/B."])
    p.box(150, 36, 340, 28, "L2 TMA Multicast: 64 KiB (B once)", fill=tint(BLUE, 0.12), outline=BLUE, color=BLUE, bold=True)
    _sm_pair_card(p, 20, 78, 282, 182, "SM 0 · CTA 0 (CtaGroup.ONE)",
                  "SMEM A0: 128×64 (16 KiB)", "SMEM B: 256×64 (32 KiB)", AMBER,
                  "TMEM D0: 256 / 512 cols/SM", "Still 48 KiB/CTA SMEM", BLUE)
    _sm_pair_card(p, 338, 78, 282, 182, "SM 1 · CTA 1 (CtaGroup.ONE)",
                  "SMEM A1: 128×64 (16 KiB)", "SMEM B: 256×64 (32 KiB)", AMBER,
                  "TMEM D1: 256 / 512 cols/SM", "Still 48 KiB/CTA SMEM", BLUE)
    p.arrow(260, 64, 161, 78, BLUE, 1.6)
    p.arrow(380, 64, 479, 78, BLUE, 1.6)
    p.box(20, 272, 600, 38, "L2 drops 96 -> 64 KiB, yet SMEM stays 48 KiB/stage/CTA",
          fill=CELL, outline=MUTED, bold=True)
    out.append(p)

    # Frame 2: (b) 2-CTA Pair-UMMA (CtaGroup.TWO)
    p = Panel("(b) 2-CTA Pair-UMMA (CtaGroup.TWO, 256×256)",
              ["Each CTA loads A (16 KiB) + half B (16 KiB) = 32 KiB/CTA (64 KiB total).",
               "4,194,304 FLOP / 32,768 B = 128 FLOP/B (1.5x SMEM intensity; more stages)."])
    p.box(140, 36, 360, 28, "CTA 0 (elect_one) issues 1 Pair-UMMA", fill=tint(GREEN, 0.14), outline=GREEN, color=GREEN, bold=True)
    _sm_pair_card(p, 20, 78, 282, 182, "SM 0 · CTA 0 (Leader, rank 0)",
                  "SMEM A0: 128×64 (16 KiB)", "B_left: 128×64 (16 KiB)", GREEN,
                  "TMEM D_top: 256/512 cols/SM", "32 KiB/CTA · 128 FLOP/B", GREEN)
    _sm_pair_card(p, 338, 78, 282, 182, "SM 1 · CTA 1 (Peer, rank 1)",
                  "SMEM A1: 128×64 (16 KiB)", "B_right: 128×64 (16 KiB)", GREEN,
                  "TMEM D_bot: 256/512 cols/SM", "32 KiB/CTA · 128 FLOP/B", GREEN)
    p.arrow(302, 169, 338, 169, GREEN, 2.0)
    p.arrow(338, 169, 302, 169, GREEN, 2.0)
    p.box(20, 272, 600, 38, "DSMEM pair: B split 16 + 16 KiB · commit mcast 0x0003",
          fill=tint(GREEN, 0.12), outline=GREEN, color=GREEN, bold=True)
    out.append(p)

    # Frame 3: B300 Measured Throughput (8192^3 BF16, CuTe Python DenseGemmKernel)
    p = Panel("B300 (SM103): 8192³ BF16 DenseGemmKernel",
              ["Source: labs/ch08_cluster_mcast_cute_b300.py on NVIDIA B300 (148 SMs).",
               "Cutting SMEM from 48 -> 32 KiB/CTA unlocks 1.52x higher GEMM TFLOP/s."])
    rows = [
        ("1×1 CtaGroup.ONE", "48 KiB · 85.3 FLOP/B", 1200.2, BLUE),
        ("2×1 CtaGroup.TWO", "32 KiB · 128 FLOP/B", 1823.2, GREEN),
        ("2×2 TWO + mcast", "32 KiB · A=0x5 B=0x1", 1619.7, AMBER),
        ("4×4 TWO + mcast", "32 KiB · A=0x1111 B=0x5", 1452.8, MUTED),
    ]
    bx0, bw_max = 248, 250.0
    for i, (lbl, sub, tf, col) in enumerate(rows):
        ry = 62 + i * 62
        p.text(18, ry + 4, lbl, 15, bold=True, fill=TEXT)
        p.text(18, ry + 25, sub, 15, fill=MUTED)
        w = bw_max * (tf / 2000.0)
        p.rect(bx0, ry + 6, bw_max, 30, fill=CELL, outline=GRID, width=0.8)
        p.rect(bx0, ry + 6, w, 30, fill=tint(col, 0.78), outline=col, width=1.0)
        p.text(bx0 + w + 8, ry + 21, "%.1f TFLOP/s" % tf, 15, bold=True, fill=col, anchor="lm")
    out.append(p)
    return out


# ------------------------------------------------------------------ multicast masks
def masks(X, Y, x0, y0, Ax=2, Ay=1):
    rank = lambda x, y: x + X * y
    cells = [(x, y) for y in range(Y) for x in range(X)]
    a = {rank(x, y) for x, y in cells if x == x0}                                        # same x: shares the M slice
    b = {rank(x, y) for x, y in cells if y == y0 and x % 2 == x0 % 2}                    # same y, same x parity
    c = {rank(x, y) for x, y in cells if x // Ax == x0 // Ax or y // Ay == y0 // Ay}     # same MMA column or row
    arr = X // Ax + Y // Ay - 1
    return a, b, c, arr


def to_mask(s):
    return sum(1 << r for r in s)


def check_masks():
    a, b, c, arr = masks(4, 4, 0, 0)
    assert (to_mask(a), to_mask(b), to_mask(c), arr) == (0x1111, 0x0005, 0x333f, 5)
    a, b, c, arr = masks(4, 2, 0, 0)
    assert (to_mask(a), to_mask(b), to_mask(c), arr) == (0x11, 0x05, 0x3f, 3)
    a, b, c, arr = masks(4, 2, 1, 1)
    assert (to_mask(a), to_mask(b), to_mask(c), arr) == (0x22, 0xa0, 0xf3, 3)
    a, b, c, arr = masks(2, 4, 1, 1)
    assert (to_mask(a), to_mask(b), to_mask(c), arr) == (0xaa, 0x08, 0xff, 4)


def cluster(p, sel_sets, ring=None, cell=50, x0=34, y0=76):
    """4x4 cluster; sel_sets = [(set, colour)], later sets paint over earlier ones"""
    p.text(x0 - 6, y0 - 22, "x →", 15, fill=MUTED, anchor="la")
    p.text(x0 + 4 * cell + 6, y0 + 2, "y ↓", 15, fill=MUTED, anchor="la")
    for y in range(4):
        for x in range(4):
            r = x + 4 * y
            fill = None
            for s, col in sel_sets:
                if r in s:
                    fill = tint(col, 0.55)
            p.rect(x0 + x * cell, y0 + y * cell, cell, cell, fill=fill, outline=MUTED, width=1.0)
            p.text(x0 + x * cell + cell / 2, y0 + y * cell + cell / 2, str(r), 17, bold=(r == 0), anchor="mm")
    p.rect(x0, y0, cell, cell, outline=ROSE, width=2.6)
    for r in (ring or []):
        p.rect(x0 + (r % 4) * cell + 3, y0 + (r // 4) * cell + 3, cell - 6, cell - 6, outline=TEXT, width=1.8)


def bits(p, y, mask, col, name):
    x0, w = 296, 20
    p.text(x0, y - 22, name, 15, bold=True, fill=col)
    for i in range(16):
        b = 15 - i
        on = (mask >> b) & 1
        p.rect(x0 + i * w, y, w, 24, fill=tint(col, 0.6) if on else None, outline=MUTED, width=0.8)
        p.text(x0 + i * w + w / 2, y + 12, str(on), 15, anchor="mm", bold=bool(on))
    for n in range(4):
        p.text(x0 + n * 4 * w + 2 * w, y + 28, "%x" % ((mask >> (12 - 4 * n)) & 15), 15, fill=MUTED, anchor="ma")


def mcast_panels():
    check_masks()
    a, b, c, arr = masks(4, 4, 0, 0)
    out = []
    p = Panel("Multicast masks of CTA 0 (cluster 4 × 4, CtaGroup.TWO)", ["Rank r = x + 4y. Each mask has one bit per rank:",
                                                                          "bit r = 1 puts rank r in the mask (A, B: gets tile; C: commit arrival)."])
    cluster(p, [])
    p.text(296, 90, "16 bits, bit 15 … bit 0", 15, fill=MUTED)
    p.text(296, 114, "A mask: TMA multicast of A", 15)
    p.text(296, 134, "B mask: TMA multicast of B", 15)
    p.text(296, 154, "C mask: MMA completion (commit)", 15)
    out.append(p)
    p = Panel("A mask: the CTAs with the same x", ["CTA 0 has x = 0: ranks {0, 4, 8, 12} share its M slice."])
    cluster(p, [(a, BLUE)]); bits(p, 110, to_mask(a), BLUE, "A mask = 0x%04x" % to_mask(a))
    out.append(p)
    p = Panel("B mask: same y, same x parity", ["Each CTA of a pair loads half of B: even x loads the front half.",
                                                "Row y = 0, even x: ranks {0, 2}."])
    cluster(p, [(b, AMBER)]); bits(p, 110, to_mask(b), AMBER, "B mask = 0x%04x" % to_mask(b))
    out.append(p)
    p = Panel("C mask: same x // 2, or same y", ["Atom (2, 1): the CTAs in MMA column x // 2 = 0 (x = 0, 1) or in row y = 0",
                                                  "must learn that the MMA finished: bits 0..3 plus {4, 5, 8, 9, 12, 13}."])
    cluster(p, [(c, GREEN)]); bits(p, 110, to_mask(c), GREEN, "C mask = 0x%04x" % to_mask(c))
    out.append(p)
    p = Panel("All three masks for CTA 0", ["Read each hex digit as 4 bits, bit 0 on the right,",
                                            "and bit r as rank r."])
    cluster(p, [(c, GREEN), (a, BLUE), (b, AMBER)])
    bits(p, 90, to_mask(a), BLUE, "A mask = 0x%04x" % to_mask(a))
    bits(p, 160, to_mask(b), AMBER, "B mask = 0x%04x" % to_mask(b))
    bits(p, 230, to_mask(c), GREEN, "C mask = 0x%04x" % to_mask(c))
    out.append(p)
    lead = sorted(a | b)
    assert len(lead) == arr == 5
    p = Panel("Consumer arrival count = 5", ["X / 2 + Y / 1 − 1 = 4 / 2 + 4 / 1 − 1 = 5, the union of the",
                                             "A leaders {0, 4, 8, 12} and the B leaders {0, 2}."])
    cluster(p, [(a, BLUE), (b, AMBER)], ring=lead)
    p.text(296, 100, "empty-barrier arrivals", 17, bold=True)
    p.text(296, 130, "per consumer warpgroup:", 17, bold=True)
    p.text(296, 168, "5", 60, fill=TEXT, bold=True)
    p.text(296, 250, "ranks %s" % ", ".join(map(str, lead)), 17, fill=MUTED)
    out.append(p)
    return out


# ------------------------------------------------------------------ TMEM life cycle
TX0, TY0, TW, TH = 56, 78, 292, 192      # TMEM: 128 lanes tall, 512 columns wide
AW = TW * 256 // 512                      # 256 allocated columns
QH = TH // 4


def tmem_panel(title, cap, alloc=False, acc=0.0, bar=0, bar_hi=False, quad=False, lines=(), drained=False):
    p = Panel(title, cap)
    p.text(TX0, TY0 - 6, "TMEM (256 KiB/SM)", 15, bold=True, anchor="lb")
    p.text(TX0 + TW, TY0 - 6, "512 cols/SM", 15, fill=MUTED, anchor="rb")
    p.rect(TX0, TY0, TW, TH, fill=CELL, outline=MUTED, width=1.0)
    for q in range(4):
        p.text(TX0 - 6, TY0 + q * QH + 2, str(32 * q), 15, fill=MUTED, anchor="ra")
    p.text(TX0 - 6, TY0 + TH - 14, "128", 15, fill=MUTED, anchor="ra")
    p.text(TX0 - 6, TY0 - 30, "lane", 15, fill=MUTED, anchor="ra")
    if alloc:
        p.rect(TX0, TY0, AW, TH, fill=tint(BLUE, acc) if acc else WHITE, outline=BLUE, width=2.0)
        p.text(TX0 + AW / 2, TY0 + TH + 6, "256 cols allocated", 15, fill=BLUE, anchor="ma")
    if quad:
        for q in range(4):
            y = TY0 + q * QH
            p.rect(TX0, y, AW, QH, fill=tint(AMBER, 0.45 if not drained else 0.12) if q % 2 == 0 else tint(AMBER, 0.25 if not drained else 0.06),
                   outline=AMBER, width=1.0)
            p.text(TX0 + AW / 2, y + QH / 2, "warp %d (q=%d)" % (q, q), 15, anchor="mm", bold=True)
    bx = 372
    p.text(bx, 62, "mma_mbar", 15, bold=True, mono=True)
    p.rect(bx, 84, 60, 44, outline=GREEN if bar_hi else MUTED, fill=tint(GREEN, 0.15) if bar_hi else None, width=2.0 if bar_hi else 1.0)
    p.text(bx + 30, 106, str(bar), 30, fill=GREEN if bar else TEXT, bold=True, anchor="mm")
    p.text(bx + 70, 106, "phase bit", 15, fill=MUTED, anchor="lm")
    for i, ln in enumerate(lines):
        p.text(bx, 150 + i * 22, ln, 15, mono=True)
    return p


def tmem_panels():
    out = []
    out.append(tmem_panel("(0) mbarrier init + fence",
                          ["Elected thread: arch.mbarrier_init(mma_mbar, 1) + mbarrier_init_fence();",
                           "arch.sync_threads() publishes mma_mbar before any warp waits."],
                          lines=["mbarrier_init(1)", "mbarrier_init_fence()"]))
    out.append(tmem_panel("(1) TmemAllocator.allocate(256)",
                          ["Warp 0 runs tcgen05.alloc (256 cols of 512/SM for 128×256 FP32)",
                           "and shares tmem_ptr across NamedBarrier (128 threads = warps 0..3)."],
                          alloc=True, lines=["TmemAllocator", "allocate(256 cols)"]))
    out.append(tmem_panel("(2) cute.gemm kblk = 0: ACCUMULATE = False",
                          ["Warp 0 issues 4 UMMA steps per K-tile (bK = 64, K_inst = 16);",
                           "first slice sets Field.ACCUMULATE = False to overwrite TMEM."],
                          alloc=True, acc=0.3, lines=["cute.gemm (kblk=0)", "ACCUMULATE = False"]))
    out.append(tmem_panel("(2) cute.gemm kblk = 1..3: ACCUMULATE = True",
                          ["Slices 1..3 (and later k_tiles) set Field.ACCUMULATE = True,",
                           "accumulating into the 256 TMEM columns with 0 GPR accumulators."],
                          alloc=True, acc=0.75, lines=["cute.gemm (kblk=1..3)", "ACCUMULATE = True"]))
    out.append(tmem_panel("(3) tcgen05.commit(mma_mbar)",
                          ["Elected lane calls tcgen05.commit(mma_mbar); when the async",
                           "UMMA pipe drains, hardware flips mma_mbar phase bit 0 -> 1."],
                          alloc=True, acc=0.75, bar=1, bar_hi=True, lines=["tcgen05.commit", "-> mma_mbar bit = 1"]))
    out.append(tmem_panel("(4) Warps 0..3 read quadrant q = warp_id % 4",
                          ["After mbarrier_wait(mma_mbar, 0), each warp reads only its",
                           "32-lane quadrant (lanes 32q .. 32q + 31) via make_tmem_copy."],
                          alloc=True, acc=0.0, bar=1, quad=True,
                          lines=["warp 0: lanes 0..31", "warp 1: lanes 32..63", "warp 2: lanes 64..95", "warp 3: lanes 96..127"]))
    out.append(tmem_panel("(4) Ld32x32bOp(x8) + fence + autovec_copy",
                          ["make_tmem_copy(Ld32x32bOp(x8)) + fence_view_async_tmem_load()",
                           "(tcgen05.wait::ld) before autovec_copy writes GMEM output."],
                          alloc=True, acc=0.0, bar=1, quad=True, drained=True,
                          lines=["Ld32x32bOp(x8)", "fence_view_async_tmem", "autovec_copy -> GMEM"]))
    out.append(tmem_panel("(5) sync_threads + tmem.free(tmem_ptr)",
                          ["After arch.sync_threads(), warp 0 calls tmem.free(tmem_ptr)",
                           "(tcgen05.dealloc, 256 cols) before the CTA exits."],
                          alloc=False, bar=1, lines=["arch.sync_threads()", "tmem.free(tmem_ptr)"]))
    return out


def write_lab_svgs(out_dir):
    """Write crisp static default-state SVGs for interactive labs ch08-fig04 and ch08-fig05 into web/color/."""
    cdir = os.path.join(out_dir, "web", "color")
    os.makedirs(cdir, exist_ok=True)

    # --- ch08-fig04: (A) Hopper WGMMA vs Blackwell tcgen05/TMEM (BF16 128x256, 2 stages) + (B) 4x4 2-CTA Multicast Masks ---
    a_set, b_set, c_set, arr = masks(4, 4, 0, 0)
    svg4 = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 336" style="background:#ffffff;font-family:-apple-system,BlinkMacSystemFont,\'Segoe UI\',Helvetica,Arial,sans-serif;color:#111827">',
        '<rect width="760" height="336" fill="#ffffff"/>',
        '<text x="18" y="22" font-size="13.2" font-weight="700" fill="#111827">(A) WGMMA vs tcgen05/TMEM Comparator &amp; (B) 4×4 2-CTA Multicast — Default State</text>',
        '<rect x="18" y="34" width="364" height="286" rx="8" fill="#f8fafc" stroke="#cbd5e1"/>',
        '<text x="30" y="55" font-size="10.8" font-weight="700" fill="#1e3a8a">BF16 128×256 · bK = 64 · CtaGroup.ONE · 2 stages</text>',
        '<text x="30" y="80" font-size="10.5" font-weight="600" fill="#334155">Hopper wgmma m64n256k16 (255 regs/thread max)</text>',
        '<rect x="30" y="87" width="338" height="22" rx="4" fill="#ffffff" stroke="#cbd5e1"/>',
        '<rect x="30" y="87" width="170" height="22" rx="4" fill="#ef4444" opacity="0.82"/>',
        '<text x="115" y="102" text-anchor="middle" font-size="10" font-weight="700" fill="#ffffff">128 / 255 regs/thread</text>',
        '<text x="208" y="102" font-size="9.8" fill="#64748b">128 issuers/WG</text>',
        '<text x="30" y="130" font-size="10.1" font-weight="600" fill="#334155">Blackwell tcgen05.mma (TMEM: 512 cols/SM = 256 KiB/SM)</text>',
        '<rect x="30" y="137" width="338" height="22" rx="4" fill="#ffffff" stroke="#cbd5e1"/>',
        '<rect x="30" y="137" width="169" height="22" fill="#2563eb" opacity="0.85"/>',
        '<rect x="199" y="137" width="169" height="22" fill="#059669" opacity="0.85"/>',
        '<text x="114" y="152" text-anchor="middle" font-size="10" font-weight="700" fill="#ffffff">stage 0: 256 cols</text>',
        '<text x="283" y="152" text-anchor="middle" font-size="10" font-weight="700" fill="#ffffff">stage 1: 256 cols</text>',
        '<rect x="30" y="172" width="162" height="58" rx="6" fill="#ffffff" stroke="#dfe1e6"/>',
        '<text x="40" y="191" font-size="10" fill="#64748b">Blackwell accum GPRs</text>',
        '<text x="40" y="214" font-size="14" font-weight="700" fill="#059669">0 regs/thread</text>',
        '<rect x="206" y="172" width="162" height="58" rx="6" fill="#ffffff" stroke="#dfe1e6"/>',
        '<text x="216" y="191" font-size="10" fill="#64748b">TMEM used / alloc</text>',
        '<text x="216" y="214" font-size="14" font-weight="700" fill="#1d4ed8">512 / 512 cols/SM</text>',
        '<rect x="30" y="240" width="338" height="66" rx="6" fill="#ffffff" stroke="#dfe1e6"/>',
        '<text x="40" y="259" font-size="10.2" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" fill="#334155">SMEM/stage: A 16 KiB + B 32 KiB = 48 KiB</text>',
        '<text x="40" y="277" font-size="10.2" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" fill="#334155">4 MMAs/K-tile (K_inst=16) · 1 elected issuer</text>',
        '<text x="40" y="295" font-size="10.2" font-weight="700" fill="#059669">SMEM Arithmetic Intensity = 85.3 FLOP/B</text>',
        '<rect x="396" y="34" width="346" height="286" rx="8" fill="#f8fafc" stroke="#cbd5e1"/>',
        '<text x="408" y="55" font-size="11.5" font-weight="700" fill="#5b21b6">Cluster 4×4 · CtaGroup.TWO (atom 2×1) · CTA 0</text>',
    ]
    gx, gy, cs = 412, 70, 38
    for yy in range(4):
        for xx in range(4):
            r = xx + 4 * yy
            fill = "#ffffff"
            if r in c_set:
                fill = "#fef3c7"
            if r in a_set:
                fill = "#dbeafe"
            if r in b_set:
                fill = "#d1fae5"
            stroke = "#dc2626" if r == 0 else "#94a3b8"
            sw = "2.2" if r == 0 else "1"
            svg4.append(f'<rect x="{gx+xx*cs}" y="{gy+yy*cs}" width="{cs-3}" height="{cs-3}" rx="4" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')
            svg4.append(f'<text x="{gx+xx*cs+(cs-3)/2:.1f}" y="{gy+yy*cs+22}" text-anchor="middle" font-size="10.5" font-weight="{"700" if r==0 else "500"}" fill="#111827">{r}</text>')
    lx = 574
    svg4.extend([
        f'<rect x="{lx-4}" y="70" width="160" height="154" rx="6" fill="#ffffff" stroke="#dfe1e6"/>',
        f'<text x="{lx+6}" y="89" font-size="10.2" font-weight="700" fill="#1d4ed8">A mcast: 0x1111</text>',
        f'<text x="{lx+6}" y="104" font-size="9.5" fill="#64748b">same x: ranks 0, 4, 8, 12</text>',
        f'<text x="{lx+6}" y="124" font-size="10.2" font-weight="700" fill="#059669">B mcast: 0x0005</text>',
        f'<text x="{lx+6}" y="139" font-size="9.5" fill="#64748b">same y &amp; parity: 0, 2</text>',
        f'<text x="{lx+6}" y="159" font-size="10.2" font-weight="700" fill="#b45309">C commit: 0x333f</text>',
        f'<text x="{lx+6}" y="174" font-size="9.5" fill="#64748b">x//2 == 0 or y == 0 (10)</text>',
        f'<text x="{lx+6}" y="196" font-size="10.2" font-weight="700" fill="#111827">Arrivals = {arr}</text>',
        f'<text x="{lx+6}" y="211" font-size="9.4" fill="#64748b">PipelineTmaUmma</text>',
        '<rect x="408" y="232" width="322" height="74" rx="6" fill="#ffffff" stroke="#dfe1e6"/>',
        '<text x="418" y="252" font-size="10" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" fill="#334155">CTA 0 = (x=0, y=0) · leader of pair {0, 1}</text>',
        '<text x="418" y="271" font-size="10" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" fill="#334155">arrivals = 4/2 + 4/1 - 1 = 5 ({0,2,4,8,12})</text>',
        '<text x="418" y="290" font-size="9.5" font-weight="700" fill="#059669">✓ Verified on B300: ch08_cluster_mcast_cute_b300.py</text>',
        '</svg>',
    ])
    open(os.path.join(cdir, "ch08-fig04.svg"), "w", encoding="utf-8").write("\n".join(svg4))

    # --- ch08-fig05: (C) MXFP8 / MXFP4 / NVFP4 Microscaling Quantization Explorer — Default Hand-Worked Example 2 ---
    w16 = [10, 0.3, -2.2, 1.1, 0.05, -0.7, 4.4, 0.9, -1.6, 0.25, 2.7, -0.4, 0.15, 3.3, -5.1, 0.6]
    x32 = w16 + [v * 0.05 for v in w16]
    nv_deq = [
        10.0, 0.0, -2.5, 0.833333, 0.0, -0.833333, 5.0, 0.833333,
        -1.666667, 0.0, 2.5, 0.0, 0.0, 3.333333, -5.0, 0.833333,
        0.491071, 0.0, -0.122768, 0.040923, 0.0, -0.040923, 0.245536, 0.040923,
        -0.081845, 0.0, 0.122768, 0.0, 0.0, 0.16369, -0.245536, 0.040923,
    ]
    svg5 = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 324" style="background:#ffffff;font-family:-apple-system,BlinkMacSystemFont,\'Segoe UI\',Helvetica,Arial,sans-serif;color:#111827">',
        '<rect width="760" height="324" fill="#ffffff"/>',
        '<text x="18" y="22" font-size="13.2" font-weight="700" fill="#111827">(C) Microscaling Quantization Explorer — Hand-Worked Example 2 (NVFP4 Default)</text>',
        '<rect x="18" y="34" width="724" height="158" rx="8" fill="#f8fafc" stroke="#cbd5e1"/>',
        '<text x="30" y="52" font-size="9.9" fill="#475569">32 values: Block 0 (amax=10, UE4M3 S=448) + Block 1 (×0.05, amax=0.5, UE4M3 S=22) · s_enc = 268.8 · rose dot = zeroed</text>',
    ]
    X0, Y0, CW, CH = 36, 62, 688, 102
    mid = Y0 + CH / 2.0
    k_scale = (CH * 0.45) / 10.0
    bw = CW / 32.0
    svg5.append(f'<line x1="{X0}" y1="{mid:.1f}" x2="{X0+CW}" y2="{mid:.1f}" stroke="#94a3b8" stroke-width="1"/>')
    svg5.append(f'<line x1="{X0+16*bw:.1f}" y1="{Y0}" x2="{X0+16*bw:.1f}" y2="{Y0+CH}" stroke="#64748b" stroke-dasharray="3,3"/>')
    for j in range(32):
        xo = X0 + j * bw + bw * 0.14
        ww = bw * 0.72
        ho = x32[j] * k_scale
        hd = nv_deq[j] * k_scale
        svg5.append(f'<rect x="{xo:.1f}" y="{min(mid, mid-hd):.1f}" width="{ww:.1f}" height="{max(0.8, abs(hd)):.1f}" fill="#7c3aed" opacity="0.68"/>')
        svg5.append(f'<rect x="{xo:.1f}" y="{min(mid, mid-ho):.1f}" width="{ww:.1f}" height="{max(0.8, abs(ho)):.1f}" fill="none" stroke="#475569" stroke-width="1"/>')
        if x32[j] != 0 and nv_deq[j] == 0:
            svg5.append(f'<circle cx="{xo+ww/2:.1f}" cy="{mid:.1f}" r="2.6" fill="#dc2626"/>')
    svg5.append(f'<text x="{X0+8*bw:.1f}" y="{Y0+CH+18}" text-anchor="middle" font-size="10.5" font-weight="600" fill="#1e3a8a">block 0 (0..15): UE4M3 S = 448</text>')
    svg5.append(f'<text x="{X0+24*bw:.1f}" y="{Y0+CH+18}" text-anchor="middle" font-size="10.5" font-weight="600" fill="#5b21b6">block 1 (16..31): UE4M3 S = 22 (preserves ×0.05 block!)</text>')
    ty = 204
    svg5.extend([
        f'<rect x="18" y="{ty}" width="724" height="106" rx="8" fill="#ffffff" stroke="#cbd5e1"/>',
        f'<rect x="18" y="{ty}" width="724" height="24" rx="8" fill="#f1f5f9"/>',
        f'<text x="32" y="{ty+16}" font-size="10.5" font-weight="700" fill="#111827">Format</text>',
        f'<text x="230" y="{ty+16}" font-size="10.5" font-weight="700" fill="#111827">Block &amp; Scale</text>',
        f'<text x="420" y="{ty+16}" font-size="10.5" font-weight="700" fill="#111827">MSE</text>',
        f'<text x="530" y="{ty+16}" font-size="10.5" font-weight="700" fill="#111827">SQNR (dB)</text>',
        f'<text x="640" y="{ty+16}" font-size="10.5" font-weight="700" fill="#111827">Zeroed / 32</text>',
    ])
    trows = [
        ("MXFP8 (E4M3)", "32 · UE8M0 (X = 2^-5)", "9.53e-4", "37.6 dB", "0 / 32", "#334155", False),
        ("MXFP4 (E2M1)", "32 · UE8M0 (X = 2^1)", "0.200", "14.4 dB", "21 / 32 (×0.05 wiped)", "#dc2626", False),
        ("NVFP4 (E2M1 + s_enc)", "16 · UE4M3 (448, 22)", "0.0310", "22.4 dB (+8.1 dB)", "10 / 32", "#059669", True),
        ("NVFP4 (s_enc = 1)", "16 · UE4M3 (1.625, 0.086)", "0.0299", "22.6 dB", "10 / 32", "#475569", False),
    ]
    for idx, (f_nm, b_sc, mse, sqnr, zr, col, hi) in enumerate(trows):
        ry = ty + 40 + idx * 18
        if hi:
            svg5.append(f'<rect x="22" y="{ry-12}" width="716" height="17" rx="3" fill="#ecfdf5"/>')
        fw = "700" if hi else "400"
        svg5.append(f'<text x="32" y="{ry}" font-size="10.2" font-weight="{fw}" fill="{col}">{f_nm}</text>')
        svg5.append(f'<text x="230" y="{ry}" font-size="10.2" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" fill="#334155">{b_sc}</text>')
        svg5.append(f'<text x="420" y="{ry}" font-size="10.2" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" fill="#334155">{mse}</text>')
        svg5.append(f'<text x="530" y="{ry}" font-size="10.2" font-weight="{fw}" fill="{col}">{sqnr}</text>')
        svg5.append(f'<text x="640" y="{ry}" font-size="10.2" fill="{col}">{zr}</text>')
    svg5.append('</svg>')
    open(os.path.join(cdir, "ch08-fig05.svg"), "w", encoding="utf-8").write("\n".join(svg5))


def main():
    a = cli()
    f3 = fig03_panels()
    emit(a.out_dir, "ch08-fig03", f3, [0, 2], a.sheet_dir)
    m = mcast_panels()
    emit(a.out_dir, "ch08-mcast-masks", m, [4, 5], a.sheet_dir)
    t = tmem_panels()
    emit(a.out_dir, "ch08-tmem-lifecycle", t, [3, 5], a.sheet_dir)
    write_lab_svgs(a.out_dir)


if __name__ == "__main__":
    main()

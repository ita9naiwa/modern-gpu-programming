#!/usr/bin/env python3
"""make_ch07_gifs.py -- animated figures & lab static views for New Ch 08 (old ch07) (deterministic, Pillow/SVG).

  python3 scripts/make_ch07_gifs.py [--out-dir DIR] [--sheet-dir DIR]

  ch07-fig04                  S = 3 circular PipelineTmaAsync simulation (8 tiles, 48 KiB/stage, full/empty phase flips)
  ch07-stage-timeline         timing model of §6: t_load = 8, t_mma = 2, 6 tiles, S = 1, 2, 5 -> 60, 32, 20 units
  ch07-persistent-waves       wave quantization: 512 tiles on 148 SMs -> 4 waves, 86.5 %; 149 tiles -> 50.3 %
  ch07-pipelinestate-carry    persistent PipelineState carry-over: S = 2, k_tiles = 3, phase bits of full[0], full[1]
  web/color/ch07-fig06.svg    static default-state diagram for interactive lab ch07-fig06
  web/color/ch07-fig07.svg    static default-state diagram for interactive lab ch07-fig07
"""
import math
from anim_common import *

# ------------------------------------------------------------------ 0. ch07-fig04 (S=3, 8 tiles, 48 KiB/stage)
def fig04_panels():
    """Discrete-event S=3 PipelineTmaAsync trace matching §5.2 & §10 preset 'gif' (N=8, S=3, tL=4, tM=2, 48 KiB/stage)."""
    S3, NT, TL3, TM3 = 3, 8, 4, 2
    st, ar, ms, md = schedule(S3, n=NT, tl=TL3, tm=TM3, tx=0)
    assert md[-1] == 20, md
    snapshots = [
        (0, "t = 0: Prologue issues tiles 0..2 (PipelineTmaAsync)",
         [(0, 49152, 0, "tile 0 TMA"), (0, 49152, 0, "tile 1 TMA"), (0, 49152, 0, "tile 2 TMA")],
         [(2, 0), (2, 0), (2, 0)],
         "prod_state: k=3 -> stage 0, wait empty[0] parity 0",
         "cons_state: k=0 -> stage 0, wait full[0] parity 0",
         ["Producer acquires stages 0..2 (empty bit 0 != parity 1 passes immediately)",
          "and issues 48 KiB TMA loads; stage 0 blocks tile 3 until tile 0 MMA finishes."]),
        (4, "t = 4: Tile 0 arrives (48 KiB); full[0] 0 -> 1",
         [(1, 0, 1, "tile 0 in MMA"), (1, 0, 1, "tile 1 ready"), (1, 0, 1, "tile 2 ready")],
         [(2, 0), (2, 0), (2, 0)],
         "prod_state: k=3 -> stage 0, wait empty[0] parity 0 (waiting)",
         "cons_state: tile 0 in MMA (stage 0); next: wait full[1] parity 0",
         ["TMA complete_tx zeroes full[0..2] tx_count, flipping full phase bits 0 -> 1.",
          "Consumer passes consumer_wait(cons_state) on stage 0 and launches tile 0 MMA."]),
        (6, "t = 6: Tile 0 MMA ends; 2 WGs release empty[0]",
         [(0, 49152, 1, "tile 3 TMA"), (1, 0, 1, "tile 1 in MMA"), (1, 0, 1, "tile 2 ready")],
         [(2, 1), (2, 0), (2, 0)],
         "prod_state: k=4 -> stage 1, wait empty[1] parity 0 (waiting)",
         "cons_state: tile 1 in MMA (stage 1); next: wait full[2] parity 0",
         ["Both consumer warpgroups call consumer_release -> empty[0] flips 0 -> 1.",
         "Producer acquires stage 0 for tile 3 while Consumer starts tile 1 MMA."]),
        (10, "t = 10: Lap 2 steady state — tile 3 arrives",
         [(1, 0, 0, "tile 3 in MMA"), (0, 49152, 1, "tile 4 TMA"), (0, 49152, 1, "tile 5 TMA")],
         [(2, 1), (2, 1), (2, 1)],
         "prod_state: k=6 -> stage 0, wait empty[0] parity 1 (waiting)",
         "cons_state: k=3 in MMA (s=0, p=1); next: wait full[1] p=1",
         ["On lap 2 (tiles 3..5), cons_state.phase = 1 waits for full[s] bit 1 -> 0.",
          "Tensor Cores stay 100% busy back-to-back from t = 4 through t = 20."]),
        (14, "t = 14: Tile 5 in MMA; tiles 6 & 7 in flight",
         [(1, 0, 0, "tile 6 ready"), (0, 49152, 0, "tile 7 TMA"), (1, 0, 0, "tile 5 in MMA")],
         [(2, 0), (2, 0), (2, 1)],
         "prod_state: all 8 tiles issued (producer_tail)",
         "cons_state: k=5 in MMA (s=2); next: wait full[0] p=0",
         ["Tile 5 passed wait full[2] parity 1 and runs MMA on stage 2;",
          "next consumer step wraps to stage 0 with cons_state.phase = 0 for tile 6."]),
        (20, "t = 20: All 8 tiles done (20 vs 48 seq units)",
         [(1, 0, 1, "tile 6 done"), (1, 0, 1, "tile 7 done"), (1, 0, 0, "tile 5 done")],
         [(2, 1), (2, 1), (2, 0)],
         "prod_state: done (8/8 tiles, 48 KiB/stage)",
         "cons_state: done (8/8 tiles, 80.0% TC util incl. prologue)",
         ["S = 3 = ceil((4 + 2) / 2) completely hides TMA load latency after tile 0:",
          "total time = 4 + 8 * 2 = 20 units (2.4x faster than S = 1's 48 units)."]),
    ]
    out = []
    gx0, px = 76, 26.0
    for t_cur, title, fbars, ebars, p_txt, c_txt, cap in snapshots:
        p = Panel(title, cap)
        # Gantt strip (stages 0..2 + MMA)
        p.rect(14, 34, 12, 10, fill=tint(BLUE, 0.65)); p.text(30, 32, "TMA 48 KiB (4)", 15)
        p.rect(176, 34, 12, 10, fill=tint(GREEN, 0.45)); p.text(192, 32, "ready in SMEM", 15)
        p.rect(334, 34, 12, 10, fill=tint(AMBER, 0.75)); p.text(350, 32, "MMA (2)", 15)
        y0, rh = 52, 24
        for s in range(S3):
            p.text(gx0 - 6, y0 + s * rh + 11, "stage %d" % s, 15, fill=MUTED, anchor="rm")
            p.rect(gx0, y0 + s * rh, 20 * px, 20, fill=WHITE, outline=GRID, width=0.8)
        ym = y0 + S3 * rh + 4
        p.text(gx0 - 6, ym + 11, "MMA", 15, fill=AMBER, bold=True, anchor="rm")
        p.rect(gx0, ym, 20 * px, 20, fill=WHITE, outline=GRID, width=0.8)
        for k in range(NT):
            ys = y0 + (k % S3) * rh
            a0, a1 = st[k], min(ar[k], t_cur)
            if a1 > a0:
                p.rect(gx0 + a0 * px, ys + 2, (a1 - a0) * px, 16, fill=tint(BLUE, 0.65))
                if (a1 - a0) * px >= 22:
                    p.text(gx0 + (a0 + a1) * 0.5 * px, ys + 10, "k%d" % k, 15, fill=WHITE, bold=True, anchor="mm")
            w0, w1 = ar[k], min(ms[k], t_cur)
            if w1 > w0:
                p.rect(gx0 + w0 * px, ys + 2, (w1 - w0) * px, 16, fill=tint(GREEN, 0.45))
            m0, m1 = ms[k], min(md[k], t_cur)
            if m1 > m0:
                p.rect(gx0 + m0 * px, ys + 2, (m1 - m0) * px, 16, fill=tint(AMBER, 0.8))
                p.rect(gx0 + m0 * px, ym + 2, (m1 - m0) * px, 16, fill=tint(AMBER, 0.8))
                if (m1 - m0) * px >= 22:
                    p.text(gx0 + (m0 + m1) * 0.5 * px, ym + 10, "k%d" % k, 15, fill=WHITE, bold=True, anchor="mm")
        p.line(gx0 + t_cur * px, y0 - 2, gx0 + t_cur * px, ym + 22, ROSE, 1.6)
        # Stage barrier cards
        cy = 158
        for s in range(S3):
            cx = 14 + s * 206
            fp, ftx, fbit, st_lbl = fbars[s]
            ep, ebit = ebars[s]
            active = "in MMA" in st_lbl
            p.rect(cx, cy, 198, 92, fill=tint(AMBER if active else BLUE, 0.08),
                   outline=AMBER if active else MUTED, width=1.6 if active else 1.0)
            p.text(cx + 8, cy + 5, "stage %d: %s" % (s, st_lbl), 15, bold=True)
            tx_str = "%d KiB" % (ftx // 1024) if ftx else "0 B"
            p.text(cx + 8, cy + 28, "full: b=%d tx=%s" % (fbit, tx_str), 15, mono=True, fill=BLUE)
            p.text(cx + 8, cy + 50, "empty: b=%d p=%d/2" % (ebit, ep), 15, mono=True, fill=GREEN)
            p.text(cx + 8, cy + 71, "48 KiB (16 + 32 KiB)", 15, fill=MUTED)
        # Producer & consumer state lines
        p.text(14, 260, p_txt, 15, mono=True, fill=BLUE)
        p.text(14, 282, c_txt, 15, mono=True, fill=TEXT)
        out.append(p)
    return out


# ------------------------------------------------------------------ 1. stage timeline
TL, TM, TX, N = 8, 2, 0, 6


def schedule(S, n=N, tl=TL, tm=TM, tx=TX):
    """the three-line recurrence of the chapter"""
    start, arrive, mstart, mdone = [], [], [], []
    for k in range(n):
        s = 0 if k == 0 else start[k - 1]
        if k >= S:
            s = max(s, mdone[k - S])
        a = s + tl
        if k > 0:
            a = max(a, arrive[k - 1] + tx)
        ms = max(a, mdone[k - 1] if k > 0 else 0)
        start.append(s); arrive.append(a); mstart.append(ms); mdone.append(ms + tm)
    return start, arrive, mstart, mdone


def check_timeline():
    st, ar, ms, md = schedule(2)
    assert st == [0, 0, 10, 12, 20, 22], st                       # the table of the chapter
    assert ar == [8, 8, 18, 20, 28, 30], ar
    assert ms == [8, 10, 18, 20, 28, 30] and md == [10, 12, 20, 22, 30, 32]
    assert [schedule(s)[3][-1] for s in range(1, 7)] == [60, 32, 24, 22, 20, 20]   # "60, 32, 24, 22, 20, 20 units"
    assert math.ceil((TL + TM) / TM) == 5                                           # S_min = 5


X0, PX = 72, 9.0


def tx_(t):
    return X0 + t * PX


def timeline_panel(S, t, title, cap):
    start, arrive, mstart, mdone = schedule(S)
    p = Panel(title, cap)
    # legend
    p.rect(14, 38, 12, 12, fill=tint(AMBER, 0.55)); p.text(30, 35, "load (8)", 15)
    p.rect(112, 38, 12, 12, fill=CELL, outline=MUTED, width=0.8); p.text(128, 35, "slot held, waiting", 15)
    p.rect(278, 38, 12, 12, fill=tint(BLUE, 0.8)); p.text(294, 35, "MMA (2)", 15)
    y0 = 62
    for s in range(S):
        p.text(X0 - 6, y0 + s * 34 + 14, "stage %d" % s, 15, fill=MUTED, anchor="rm")
    ly = y0 + S * 34 + 8
    p.text(X0 - 6, ly + 14, "MMA", 15, fill=BLUE, anchor="rm")

    def seg(a, b, y, fill, outline=None):
        b = min(b, t)
        if b > a:
            p.rect(tx_(a), y, (b - a) * PX, 28, fill=fill, outline=outline, width=0.8)

    for k in range(N):
        y = y0 + (k % S) * 34
        seg(start[k], arrive[k], y, tint(AMBER, 0.55))
        seg(arrive[k], mstart[k], y, CELL, MUTED)
        seg(mstart[k], mdone[k], y, tint(BLUE, 0.8))
        seg(mstart[k], mdone[k], ly, tint(BLUE, 0.8))
        if start[k] + 4 <= t:
            p.text(tx_(start[k]) + 4, y + 14, "k=%d" % k, 15, anchor="lm")
    ay = ly + 34
    p.line(X0, ay, tx_(60), ay, MUTED, 1.0)
    for u in range(0, 61, 10):
        p.line(tx_(u), ay, tx_(u), ay + 4, MUTED, 1.0)
        p.text(tx_(u), ay + 6, str(u), 15, fill=MUTED, anchor="ma")
    p.text(X0 - 16, ay + 6, "units", 15, fill=MUTED, anchor="ra")
    p.line(tx_(t), y0 - 4, tx_(t), ay, ROSE, 1.4)
    return p


def timeline_panels():
    out = []
    out.append(timeline_panel(1, 60, "S = 1: 6 × (8 + 2) = 60 units",
                              ["One slot: load, then compute, then load again.", "The Tensor Cores wait for every load."]))
    out.append(timeline_panel(2, 10, "S = 2, t = 10: the MMA of k = 0 ends",
                              ["Stage 0 is empty only now, so the load of k = 2 is issued at t = 10.", "k = 1 started at t = 0 with k = 0."]))
    out.append(timeline_panel(2, 20, "S = 2, t = 20",
                              ["k = 2 arrives at 18 and runs 18–20; k = 3 was issued at 12.", "Between the MMAs the consumer waits 6 units."]))
    out.append(timeline_panel(2, 32, "S = 2: total 32 units",
                              ["Busy 6 × 2 = 12 units of 32: 37.5 % Tensor Core utilization.", "Each load is 4× an MMA but only 2 tiles are in flight."]))
    out.append(timeline_panel(5, 10, "S = 5, t = 10",
                              ["Five slots: all of k = 0..4 are issued at t = 0.", "The MMAs of k = 0, 1, … follow each other from t = 8."]))
    out.append(timeline_panel(5, 20, "S = 5: total 20 units = the lower bound",
                              ["tload + 6 × tmma = 8 + 12 = 20 units; the MMA never waits again.", "S_min = ⌈(8 + 2) / 2⌉ = 5."]))
    p = Panel("Total time for 6 tiles, S = 1 … 6", ["S = 5 is the first S that reaches the bound of 20 units;",
                                                    "S = 6 gains nothing (same recurrence)."])
    tots = [schedule(s)[3][-1] for s in range(1, 7)]
    for i, tot in enumerate(tots):
        y = 50 + i * 40
        p.text(70, y + 12, "S = %d" % (i + 1), 15, anchor="rm")
        p.rect(80, y, tot * 8.5, 28, fill=tint(BLUE if tot > 20 else GREEN, 0.7))
        p.text(80 + tot * 8.5 + 6, y + 14, "%d" % tot, 15, bold=True, anchor="lm")
    p.line(80 + 20 * 8.5, 44, 80 + 20 * 8.5, 292, ROSE, 1.4)
    p.text(80 + 20 * 8.5 + 4, 292, "bound 20", 15, fill=ROSE, anchor="la")
    out.append(p)
    return out


# ------------------------------------------------------------------ 2. persistent waves
SMS, TILES = 148, 512


def sm_grid(p, busy, y0=62, label_busy=None):
    cols, cell, pitch, x0 = 37, 14, 16, 24
    for i in range(SMS):
        x, y = x0 + (i % cols) * pitch, y0 + (i // cols) * pitch
        if i < busy:
            p.rect(x, y, cell, cell, fill=tint(BLUE, 0.8))
        else:
            p.rect(x, y, cell, cell, fill=WHITE, outline=ROSE, width=0.8)
    p.text(x0, y0 - 4, "148 SMs", 15, fill=MUTED, anchor="lb")


def waves_panels():
    waves = math.ceil(TILES / SMS)
    last = TILES - (waves - 1) * SMS
    assert (waves, last) == (4, 68) and round(100 * TILES / (waves * SMS), 1) == 86.5
    assert round(100 * 149 / (2 * SMS), 1) == 50.3
    out = []
    p = Panel("Wave quantization: 4096 × 4096 output, 128 × 256 tiles", ["32 × 16 = 512 tiles = 512 CTAs on 148 SMs,",
                                                                         "handed out in rounds (waves): ⌈512 / 148⌉ = 4."])
    sm_grid(p, 0)
    p.text(24, 150, "512 tiles, 148 SMs → 4 waves", 17, bold=True)
    out.append(p)
    for w in range(waves):
        lo = w * SMS
        hi = min(TILES, lo + SMS)
        n = hi - lo
        if w < waves - 1:
            cap = ["Every SM has a tile; the next wave starts when this one ends."]
        else:
            cap = ["512 − 3 × 148 = 68 tiles: the last wave is not full. A persistent",
                   "loop (tile = tile + gdim) does not change this."]
        p = Panel("Wave %d of %d" % (w + 1, waves), cap)
        sm_grid(p, n)
        p.text(24, 206, "tiles %d–%d: %d CTAs" % (lo, hi - 1, n), 22, bold=True)
        for q in range(waves):
            x = 24 + q * 148
            col = tint(BLUE, 0.8) if q < w else (tint(BLUE, 0.8) if q == w else CELL)
            p.rect(x, 150, 142, 26, fill=col, outline=MUTED, width=0.8)
            p.text(x + 71, 163, "wave %d" % (q + 1), 15, anchor="mm")
        out.append(p)
    p = Panel("Efficiency = tiles / (waves × SMs)", ["512 / (4 × 148) = 512 / 592 = 86.5 %: the loss is wave quantization.",
                                                    "At 8192 × 8192: 2,048 / (14 × 148) = 98.8 %, so big problems lose less."])
    sm_grid(p, last)
    p.text(24, 150, "86.5 %", 34, fill=BLUE, bold=True)
    out.append(p)
    p = Panel("A worse case: 149 tiles", ["Wave 2 holds a single tile; the job takes as long as 296 tiles."])
    sm_grid(p, 1)
    p.text(24, 150, "149 / 296 = 50.3 %", 34, fill=ROSE, bold=True)
    out.append(p)
    return out


# ------------------------------------------------------------------ 3. PipelineState carry-over
S2, KT = 2, 3


def carry_panel(title, cap, comp, stage, parity, kind, state, note, bit_hi=None, who=""):
    """comp[s] = phases completed so far by full[s]; kind in ok / wait / race"""
    p = Panel(title, cap)
    for s in range(S2):
        x = 24 + s * 150
        hi = (bit_hi == s)
        col = {"ok": GREEN, "wait": GREEN, "race": ROSE}.get(kind, MUTED) if hi else MUTED
        p.rect(x, 52, 136, 112, fill=tint(col, 0.1) if hi else None, outline=col, width=2.0 if hi else 1.0)
        p.text(x + 68, 60, "full[%d]" % s, 15, bold=True, anchor="ma")
        p.text(x + 68, 94, str(comp[s] % 2), 38, fill=BLUE, bold=True, anchor="mm")
        p.text(x + 68, 122, "phase bit", 15, fill=MUTED, anchor="ma")
        p.text(x + 68, 140, "%d phase%s done" % (comp[s], "" if comp[s] == 1 else "s"), 15, fill=MUTED, anchor="ma")
    p.text(334, 54, "consumer " + who, 15, bold=True)
    if state is not None:
        p.text(334, 76, "cons_state: index=%d, phase=%d" % state[:2], 15, mono=True)
    if stage is not None:
        p.text(334, 100, "wait full[%d], parity %d" % (stage, parity), 15, mono=True)
        bit = comp[stage] % 2
        if kind == "wait":
            p.text(334, 126, "bit %d = parity %d: keep waiting" % (bit, parity), 15, fill=GREEN, bold=True)
        elif kind == "ok":
            p.text(334, 126, "bit %d ≠ parity %d: phase ended" % (bit, parity), 15, fill=GREEN, bold=True)
        elif kind == "race":
            p.text(334, 126, "bit %d ≠ parity %d: passes now!" % (bit, parity), 15, fill=ROSE, bold=True)
    for i, ln in enumerate(note):
        p.text(24, 184 + i * 20, ln[0], 15, fill=ln[1] if len(ln) > 1 else TEXT)
    return p


def carry_panels():
    comp = [0, 0]
    out = []
    out.append(carry_panel("S = 2, k_tiles = 3: the consumer waits on full[s]", ["Rule: if the bit equals the parity, keep waiting;",
                                                                                 "if it differs, the phase has ended."],
                           comp, None, None, "", None, [("Both barriers start with phase bit 0.",),
                                                       ("Tile 0 has K steps k = 0, 1, 2 on stages 0, 1, 0.",)], who="(state starts at 0, 0)"))
    # tile 0, three K steps: stage = k % S2, parity = (k // S2) % 2, the data arrives and ends the phase
    for k in range(KT):
        s, par = k % S2, (k // S2) % 2
        comp[s] += 1                                 # the data of K step k arrives: full[s] ends its phase
        idx, ph = s, par
        note = [("K step k = %d uses stage %d (lap %d)." % (k, s, k // S2 + 1),)]
        if k == KT - 1:
            note.append(("After tile 0: full[0] has 2 phases done, full[1] has 1.", ROSE))
        out.append(carry_panel("Tile 0, k = %d: wait full[%d] with parity %d" % (k, s, par),
                               ["Data arrives, the phase of full[%d] ends, the wait passes." % s],
                               list(comp), s, par, "ok", (idx, ph), note, bit_hi=s, who="(running)"))
    assert comp == [2, 1]                                       # the chapter: "full[0] completes 2 phases, full[1] completes 1"
    # tile 1 with a fresh PipelineState: {0, 0}
    out.append(carry_panel("Tile 1, fresh state: k = 0 waits full[0], parity 0",
                           ["A new make_pipeline_state per tile restarts at (index=0, phase=0)."],
                           list(comp), 0, 0, "wait", (0, 0), [("full[0] bit = 0 (2 phases), parity = 0: waits. Correct, by luck.",)],
                           bit_hi=0, who="(reset)"))
    out.append(carry_panel("Tile 1, fresh state: k = 1 waits full[1], parity 0",
                           ["The bit of full[1] is still 1 from tile 0."],
                           list(comp), 1, 0, "race", (1, 0), [("The wait passes before the data of tile 1 arrives: a race",),
                                                              ("(stale data of tile 0 is read; no hang, no error).", )],
                           bit_hi=1, who="(reset)"))
    # carried state: global k = 3 -> stage 3 % 2 = 1, parity (3 // 2) % 2 = 1
    out.append(carry_panel("Tile 1, carried state: first wait is full[1], parity 1",
                           ["cons_state (index=1, phase=1, count=3) after tile 0 (the ★ line)."],
                           list(comp), 3 % S2, (3 // S2) % 2, "wait", (1, 1), [("bit 1 = parity 1: waits until the data of tile 1 arrives.",)],
                           bit_hi=1, who="(carried)"))
    p = Panel("When does a reset per tile work?", ["Reset per tile is harmless only if k_tiles is a multiple of 2 × S.",
                                                   "S = 2: k_tiles = 4 is fine; k_tiles = 2 and 3 give a wrong wait."])
    for i, (kt, ok) in enumerate(((4, True), (3, False), (2, False))):
        y = 60 + i * 56
        p.text(40, y + 14, "k_tiles = %d" % kt, 17, bold=True, anchor="lm")
        p.text(200, y + 14, "stage phases returned to 0" if ok else "phase bits left out of step",
               17, fill=GREEN if ok else ROSE, anchor="lm")
    return p, out


def write_lab_svgs(out_dir):
    """Write crisp static default-state SVGs for interactive labs ch07-fig06 and ch07-fig07 into web/color/."""
    cdir = os.path.join(out_dir, "web", "color")
    os.makedirs(cdir, exist_ok=True)

    # ch07-fig06: Default S=5=S_min, N=12 tiles, t_load=8, t_mma=2, t_xfer=0 -> total=32 units, util=75.0%, 48 KiB/stage
    st, ar, ms, md = schedule(5, n=12, tl=8, tm=2, tx=0)
    assert md[-1] == 32
    W, H = 760, 342
    L, R, top, rh = 96, 20, 74, 24
    sx = lambda x: L + (W - L - R) * x / 32.0
    svg6 = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" style="background:#ffffff;font-family:-apple-system,BlinkMacSystemFont,\'Segoe UI\',Helvetica,Arial,sans-serif;color:#111827">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        '<text x="18" y="22" font-size="13.5" font-weight="700" fill="#111827">PipelineTmaAsync Gantt &amp; Phase-Flip Simulator — Default State (S = 5 = S_min, N = 12 tiles)</text>',
        '<rect x="18" y="32" width="724" height="28" rx="5" fill="#f8fafc" stroke="#dfe1e6"/>',
        '<text x="30" y="50" font-size="10.4" fill="#334155">Status: <tspan fill="#059669" font-weight="700">OK</tspan> · Total: <tspan font-weight="700">32 units</tspan> (= recurrence ✓) · S_min = 5 · TC util: <tspan font-weight="700">75.0%</tspan> · expect_tx: <tspan font-weight="700">49,152 B</tspan> · SMEM: <tspan fill="#b45309" font-weight="700">240.0 KiB (&gt; 227 KiB)</tspan></text>',
    ]
    for s in range(5):
        y = top + s * rh
        svg6.append(f'<text x="{L-8}" y="{y+15}" text-anchor="end" font-size="10.8" fill="#475569">stage {s}</text>')
        svg6.append(f'<rect x="{L}" y="{y+2}" width="{W-L-R}" height="{rh-5}" fill="#f8fafc" stroke="#e2e8f0"/>')
    ym = top + 5 * rh + 4
    svg6.append(f'<text x="{L-8}" y="{ym+15}" text-anchor="end" font-size="10.8" font-weight="700" fill="#7c3aed">Tensor Core</text>')
    svg6.append(f'<rect x="{L}" y="{ym+2}" width="{W-L-R}" height="{rh-5}" fill="#f8fafc" stroke="#cbd5e1"/>')
    for k in range(12):
        ys = top + (k % 5) * rh
        x0, x1, x2, x3 = sx(st[k]), sx(ar[k]), sx(ms[k]), sx(md[k])
        svg6.append(f'<rect x="{x0:.1f}" y="{ys+3}" width="{x1-x0:.1f}" height="{rh-7}" rx="2" fill="#3b82f6" opacity="0.88"/>')
        svg6.append(f'<text x="{(x0+x1)/2:.1f}" y="{ys+15}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#ffffff">{k}</text>')
        if x2 > x1 + 0.5:
            svg6.append(f'<rect x="{x1:.1f}" y="{ys+3}" width="{x2-x1:.1f}" height="{rh-7}" fill="#10b981" opacity="0.45"/>')
        svg6.append(f'<rect x="{x2:.1f}" y="{ys+3}" width="{x3-x2:.1f}" height="{rh-7}" rx="2" fill="#7c3aed"/>')
        svg6.append(f'<rect x="{x2:.1f}" y="{ym+3}" width="{x3-x2:.1f}" height="{rh-7}" rx="2" fill="#7c3aed"/>')
        svg6.append(f'<text x="{(x2+x3)/2:.1f}" y="{ym+15}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#ffffff">{k}</text>')
    ay = ym + rh + 12
    for tv in range(0, 33, 4):
        svg6.append(f'<text x="{sx(tv):.1f}" y="{ay}" text-anchor="middle" font-size="10" fill="#64748b">{tv}</text>')
    # Compact state.advance() parity strip at bottom
    ty = ay + 14
    svg6.append(f'<rect x="18" y="{ty}" width="724" height="72" rx="5" fill="#f8fafc" stroke="#dfe1e6"/>')
    svg6.append(f'<text x="28" y="{ty+17}" font-size="10.5" font-weight="700" fill="#111827">state.advance() trace (S = 5):</text>')
    r1 = "   |   ".join([f"k={k:2d}: s={k%5}, p_c={(k//5)%2}, p_p={((k//5)%2)^1}" for k in range(0, 4)])
    r2 = "   |   ".join([f"k={k:2d}: s={k%5}, p_c={(k//5)%2}, p_p={((k//5)%2)^1}" for k in range(4, 8)])
    r3 = "   |   ".join([f"k={k:2d}: s={k%5}, p_c={(k//5)%2}, p_p={((k//5)%2)^1}" for k in range(8, 12)])
    svg6.append(f'<text x="28" y="{ty+34}" font-size="9.3" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" fill="#334155">{r1}</text>')
    svg6.append(f'<text x="28" y="{ty+49}" font-size="9.3" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" fill="#334155">{r2}</text>')
    svg6.append(f'<text x="28" y="{ty+64}" font-size="9.3" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" fill="#334155">{r3}</text>')
    svg6.append('</svg>')
    open(os.path.join(cdir, "ch07-fig06.svg"), "w", encoding="utf-8").write("\n".join(svg6))

    # ch07-fig07: Register budget (40 / 232 / 232 -> 64,512 / 65,536) + Wave quantization (4096x4096 on 148 SMs -> 512 tiles, 4 waves, 86.5%)
    svg7 = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 236" style="background:#ffffff;font-family:-apple-system,BlinkMacSystemFont,\'Segoe UI\',Helvetica,Arial,sans-serif;color:#111827">',
        '<rect width="760" height="236" fill="#ffffff"/>',
        '<text x="18" y="22" font-size="13.5" font-weight="700" fill="#111827">Register Budget (warpgroup_reg_dealloc/alloc) &amp; B300 Wave Quantization — Default State</text>',
        '<rect x="18" y="36" width="354" height="182" rx="8" fill="#f8fafc" stroke="#cbd5e1"/>',
        '<text x="32" y="58" font-size="12" font-weight="700" fill="#1d4ed8">(1) CTA Register Budget (384 threads)</text>',
        '<text x="32" y="80" font-size="10.8" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" fill="#334155">Producer WG0: 128 ×  40 =  5,120 regs</text>',
        '<text x="32" y="98" font-size="10.8" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" fill="#334155">Consumer WG1: 128 × 232 = 29,696 regs</text>',
        '<text x="32" y="116" font-size="10.8" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" fill="#334155">Consumer WG2: 128 × 232 = 29,696 regs</text>',
        '<rect x="32" y="130" width="326" height="22" rx="4" fill="#ffffff" stroke="#cbd5e1"/>',
        '<rect x="32" y="130" width="26" height="22" fill="#93c5fd"/>',
        '<rect x="58" y="130" width="148" height="22" fill="#ddd6fe"/>',
        '<rect x="206" y="130" width="147" height="22" fill="#c4b5fd"/>',
        '<text x="32" y="172" font-size="11.2" font-weight="700" fill="#059669">✓ 64,512 / 65,536 regs/SM (1,024 free)</text>',
        '<text x="32" y="192" font-size="10.2" fill="#64748b">All counts ∈ [24, 256] and multiples of 8</text>',
        '<rect x="388" y="36" width="354" height="182" rx="8" fill="#f8fafc" stroke="#cbd5e1"/>',
        '<text x="402" y="58" font-size="12" font-weight="700" fill="#5b21b6">(2) Persistent Wave Quantization (B300)</text>',
        '<text x="402" y="80" font-size="10.8" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" fill="#334155">M = 4096, N = 4096 · tile 128 × 256</text>',
        '<text x="402" y="98" font-size="10.8" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" fill="#334155">Tiles = 32 × 16 = 512 · SMs = 148</text>',
        '<rect x="402" y="114" width="76" height="24" rx="3" fill="#dbeafe" stroke="#2563eb"/><text x="440" y="130" text-anchor="middle" font-size="10" font-weight="600" fill="#1e3a8a">W1: 148</text>',
        '<rect x="484" y="114" width="76" height="24" rx="3" fill="#dbeafe" stroke="#2563eb"/><text x="522" y="130" text-anchor="middle" font-size="10" font-weight="600" fill="#1e3a8a">W2: 148</text>',
        '<rect x="566" y="114" width="76" height="24" rx="3" fill="#dbeafe" stroke="#2563eb"/><text x="604" y="130" text-anchor="middle" font-size="10" font-weight="600" fill="#1e3a8a">W3: 148</text>',
        '<rect x="648" y="114" width="76" height="24" rx="3" fill="#fee2e2" stroke="#dc2626"/><text x="686" y="130" text-anchor="middle" font-size="10" font-weight="600" fill="#991b1b">W4: 68</text>',
        '<text x="402" y="164" font-size="11.2" font-weight="700" fill="#111827">Waves = ⌈512 / 148⌉ = 4 (last wave: 68 CTAs)</text>',
        '<text x="402" y="186" font-size="11.2" font-weight="700" fill="#2563eb">Wave efficiency = 512 / 592 = 86.5%</text>',
        '</svg>',
    ]
    open(os.path.join(cdir, "ch07-fig07.svg"), "w", encoding="utf-8").write("\n".join(svg7))


def main():
    a = cli()
    check_timeline()
    f4 = fig04_panels()
    emit(a.out_dir, "ch07-fig04", f4, [2, 4], a.sheet_dir)
    t = timeline_panels()
    emit(a.out_dir, "ch07-stage-timeline", t, [3, 5], a.sheet_dir)
    w = waves_panels()
    emit(a.out_dir, "ch07-persistent-waves", w, [4, 6], a.sheet_dir)
    last, c = carry_panels()
    c.append(last)
    emit(a.out_dir, "ch07-pipelinestate-carry", c, [5, 6], a.sheet_dir)
    write_lab_svgs(a.out_dir)


if __name__ == "__main__":
    main()

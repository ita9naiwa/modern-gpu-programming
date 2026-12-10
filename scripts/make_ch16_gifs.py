#!/usr/bin/env python3
"""make_ch16_gifs.py -- animations for Chapter 16 (ch16-wave-streamk).

  python3 scripts/make_ch16_gifs.py [--out-dir DIR]
"""
import math
import os
import re
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gifkit import *

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def fmt(n):
    return "{:,}".format(n)



# ------------------------------------------------------------------ ch16
NSM, TT_, KI = 148, 160, 128
TDP = (TT_ // NSM) * NSM
TREM = TT_ % NSM
SLICES = TREM * KI
EXTRA_LO, EXTRA_HI = SLICES // NSM, -(-SLICES // NSM)
KMAX = (TT_ // NSM) * KI + EXTRA_HI
W_ = -(-TT_ // NSM)
assert (W_, W_ * NSM - TT_, round(100 * TT_ / (NSM * W_), 2)) == (2, 136, 54.05)
assert (TDP, TREM, SLICES, EXTRA_LO, EXTRA_HI, KMAX) == (148, 12, 1536, 10, 11, 139)
assert round(100 * TT_ * KI / (NSM * KMAX), 2) == 99.55 and round(W_ * KI / KMAX, 2) == 1.84


def wave_streamk():
    TT = "Wave quantization: 160 tiles on 148 SMs, 128 K-iterations each"
    X0, PITCH, BW, BASE = 20, 4.0, 3.0, 296
    SC = 0.62

    def bars(p, heights, cols, idle=()):
        for s in range(NSM):
            x = X0 + s * PITCH
            y = BASE
            for h, c in zip(heights[s], cols[s]):
                p.rect(x, y - h * SC, BW, h * SC, fill=c)
                y -= h * SC
        p.line(X0 - 4, BASE + 1, X0 + NSM * PITCH, BASE + 1, MUTED, 1.0)
        p.text(X0, BASE + 4, "SM 0", 13, fill=MUTED, anchor="la")
        p.text(X0 + NSM * PITCH, BASE + 4, "SM 147", 13, fill=MUTED, anchor="ra")

    def ref(p, it, label, col):
        y = BASE - it * SC
        p.line(X0, y, X0 + NSM * PITCH, y, col, 1.0)
        p.text(X0 + NSM * PITCH, y - 4, label, 13, fill=col, anchor="rb")

    b1, a1, g1, lt = tint(BLUE, 0.5), tint(AMBER, 0.55), tint(GREEN, 0.55), tint(ROSE, 0.0)
    fr = []
    h = [[KI] for _ in range(NSM)]
    p = Panel(TT, ["Whole-tile scheduling, wave 1: 148 of the 160 tiles start, one per SM.", "Bar height = K-iterations done on that SM."])
    bars(p, h, [[b1]] * NSM)
    fr.append((p, 2400))
    h = [[KI, KI] if s < TREM else [KI] for s in range(NSM)]
    c = [[b1, a1] if s < TREM else [b1] for s in range(NSM)]
    p = Panel(TT, ["Wave 2: the 12 remaining tiles run on 12 SMs; 136 SMs sit idle.", "Utilization = 160 / (148 × 2) = 160 / 296 = 54.05%."])
    bars(p, h, c)
    ref(p, 2 * KI, "256 iterations", ROSE)
    fr.append((p, 3200))
    h = [[KI] for _ in range(NSM)]
    p = Panel(TT, ["Two-phase Stream-K, phase 1: 148 full tiles, 128 iterations on every SM,", "no cross-SM synchronization."])
    bars(p, h, [[b1]] * NSM)
    ref(p, 2 * KI, "256 iterations", ROSE)
    fr.append((p, 2600))
    # an even split of the 1,536 slices: the first (1536 mod 148) SMs take 11, the rest 10
    nhi = SLICES - EXTRA_LO * NSM
    h = [[KI, EXTRA_HI if s < nhi else EXTRA_LO] for s in range(NSM)]
    p = Panel(TT, ["Phase 2: the 12 × 128 = 1,536 remaining K-slices are split over all 148 SMs:", "10 or 11 extra iterations each, 138 or 139 in total."])
    bars(p, h, [[b1, g1]] * NSM)
    ref(p, 2 * KI, "256 iterations", ROSE)
    fr.append((p, 3200))
    p = Panel(TT, ["Utilization 20,480 / (148 × 139) = 99.55%; ceiling speedup 256 / 139 = 1.84×", "(before the fix-up of the partial tiles)."])
    bars(p, h, [[b1, g1]] * NSM)
    ref(p, 2 * KI, "256 iterations", ROSE)
    ref(p, KMAX, "139", GREEN)
    fr.append((p, 3800))
    return fr




if __name__ == "__main__":
    out = out_dir_arg(__doc__)
    save_all(out, "ch16-wave-streamk", wave_streamk(), [4])

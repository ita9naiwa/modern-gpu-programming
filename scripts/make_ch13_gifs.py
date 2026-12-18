#!/usr/bin/env python3
"""Animate the Chapter 12 K4 pipeline (ch13-k4-pipeline).

  python3 scripts/make_ch13_gifs.py [--out-dir DIR]
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gifkit import *


def save_crisp(out_dir, name, frames, keys, hold_last=2600, hold=1100):
    """Save web/<name>.gif with 192-color FASTOCTREE palette (no green/rose collapse) and figures/<name>.png/.pdf."""
    ims = [p.im.resize((960, 546), Image.LANCZOS) for p, _ in frames]
    dur = [(ms if ms else hold) for _, ms in frames]
    dur[-1] = max(dur[-1], hold_last)
    sheet = Image.new("RGB", (960, 546 * len(ims)))
    for i, f in enumerate(ims):
        sheet.paste(f, (0, 546 * i))
    pal = sheet.quantize(colors=192, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in ims]
    gif = os.path.join(out_dir, "web", name + ".gif")
    os.makedirs(os.path.dirname(gif), exist_ok=True)
    q[0].save(gif, save_all=True, append_images=q[1:], duration=dur, loop=0, optimize=True, disposal=1)
    kims = [frames[k][0].im.resize((1280, 728), Image.LANCZOS) for k in keys]
    strip = Image.new("RGB", (1280, len(kims) * 728 + 6 * (len(kims) - 1)), (203, 213, 225))
    for i, kf in enumerate(kims):
        strip.paste(kf, (0, i * (728 + 6)))
    fig = os.path.join(out_dir, "figures")
    os.makedirs(fig, exist_ok=True)
    strip.save(os.path.join(fig, name + ".png"), optimize=True)
    strip.save(os.path.join(fig, name + ".pdf"), "PDF", resolution=1280 / 5.75,
               creationDate=time.gmtime(0), modDate=time.gmtime(0))
    print("%s: %d frames, %d bytes" % (gif, len(frames), os.path.getsize(gif)))


# ------------------------------------------------------------------ K4 pipeline
assert 32 * len((4, 5, 0, 1, 2, 3)) == 192 and 232448 - 2 * 1024 == 230400 and 230400 // 32768 == 7


def k4():
    T = "K4: TMA, MMA and epilogue warps in one CTA"
    X0, CW = 128, 98
    rows = [("TMA warp", "warp 5", 70, BLUE), ("MMA warp", "warp 4", 136, AMBER), ("epilogue", "warps 0–3", 202, GREEN)]
    plan = {0: [(0, 0, "load i", None)], 1: [(0, 1, "load i+1", None), (1, 1, "MMA i", 0)], 2: [(0, 2, "load i+2", None), (1, 2, "MMA i+1", 1), (2, 2, "drain i", 0)],
            3: [(1, 3, "MMA i+2", 0), (2, 3, "drain i+1", 1)], 4: [(2, 4, "drain i+2", 0)]}

    def draw(upto, cap, show_over=False):
        p = Panel(T, cap)
        for name, w, y, col in rows:
            p.text(14, y + 12, name, 14, bold=True)
            p.text(14, y + 30, w, 13, fill=MUTED)
        for t in range(5):
            p.text(X0 + t * CW + CW / 2 - 3, 52, "slot %d" % (t + 1), 13, anchor="mb", fill=MUTED)
        for t in range(5):
            for r in range(3):
                p.rect(X0 + t * CW, rows[r][2], CW - 6, 44, fill=WHITE, outline=GRID, width=0.8)
        for t in range(upto + 1):
            for (r, col, lab, acc) in plan[t]:
                c = rows[r][3]
                p.rect(X0 + col * CW, rows[r][2], CW - 6, 44, fill=tint(c, 0.22), outline=c, width=1.3)
                p.text(X0 + col * CW + (CW - 6) / 2, rows[r][2] + (16 if acc is not None else 22), lab, 14, anchor="mm", bold=True)
                if acc is not None:
                    p.text(X0 + col * CW + (CW - 6) / 2, rows[r][2] + 33, "TMEM acc %d" % acc, 13, anchor="mm", fill=MUTED)
        if show_over:
            x = X0 + 2 * CW - 3
            p.rect(x, 130, CW, 122, outline=ROSE, width=2.0)
            p.text(x + CW / 2, 262, "overlap", 14, fill=ROSE, bold=True, anchor="mt")
        return p

    fr = []
    p = Panel(T, ["One CTA per SM, 6 warps = 32 × 6 = 192 threads: warp 5 loads (TMA), warp 4 issues", "the MMA, warps 0–3 run the epilogue. 7 SMEM stages of 32,768 B, 2 TMEM accumulator stages."])
    for name, w, y, col in rows:
        p.rect(14, y - 4, 186, 56, fill=tint(col, 0.15), outline=col, width=1.3)
        p.text(24, y + 8, name, 14, bold=True)
        p.text(24, y + 28, w, 13, fill=MUTED)
    p.box(236, 70, 170, 44, "SMEM ring · 7 stages", fill=WHITE, outline=BLUE, size=13)
    p.box(236, 202, 170, 44, "TMEM · 2 acc stages", fill=WHITE, outline=GREEN, size=13)
    p.box(236, 136, 170, 44, "tcgen05.mma", fill=WHITE, outline=AMBER, size=13)
    p.arrow(120 + 80, 92, 236, 92, BLUE, 1.6)
    p.arrow(321, 114, 321, 136, BLUE, 1.6)
    p.arrow(321, 180, 321, 202, AMBER, 1.6)
    p.arrow(406, 224, 460, 224, GREEN, 1.6)
    p.text(466, 224, "global memory", 14, anchor="lm", fill=GREEN)
    fr.append((p, 2800))
    fr.append((draw(0, ["The TMA warp starts loading the stages of tile i into the SMEM ring.", "Nothing else can start yet: the MMA waits for a full stage."]), 2200))
    fr.append((draw(1, ["TMA loads fill SMEM stages; an mbarrier marks each stage full.", "The MMA warp starts tile i as soon as its stages are full."]), 2400))
    fr.append((draw(2, ["Tile i is done: its accumulator (TMEM stage 0) is full, so the epilogue drains it", "while the MMA warp already accumulates tile i+1 in TMEM stage 1."], True), 3000))
    fr.append((draw(3, ["MMA warp starts tile i+2 in TMEM stage 0, which the epilogue has released;", "the epilogue now drains stage 1."]), 2600))
    fr.append((draw(4, ["With 2 accumulator stages the epilogue writes tile i while the MMA warp", "accumulates tile i+1: the Tensor Cores do not wait for the store."]), 3400))
    return fr


if __name__ == "__main__":
    save_crisp(out_dir_arg(__doc__), "ch13-k4-pipeline", k4(), [0, 3, 5])

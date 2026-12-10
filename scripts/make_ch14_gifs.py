#!/usr/bin/env python3
"""make_ch14_gifs.py -- three ch14 animations (ids ch14-tile-add, ch14-fig03, ch14-load-paths).

  python3 scripts/make_ch14_gifs.py [--out-dir DIR]

  tile-add:   the cuTile quickstart kernel of the "tile model" section: pid = ct.bid(0); ct.load(a, index=(pid,),
              shape=(tile_size,)) starts at element pid * tile_size; add; ct.store(c, index=(pid,), tile=result).
              The elements of the shown tile are computed from that formula (pid = 2 is the example CTA).
  fig03:      K2 Fused Add + RMSNorm on B300 (M = D = 4096 BF16): unfused PyTorch eager (215.077 us) vs single-pass
              fused implementations (Triton 23.749 us = 9.06x, CuTe Python 51.164 us = 4.20x, cuTile 70.603 us = 3.05x).
  load-paths: "Hardware view: load and store of one row": one D = 4096 BF16 row is 8 KiB; Triton lowers directly via
              LDG.E.128 / STG.E.128 (registers only); cuTile stages via UTMALDG.2D -> SMEM -> LDS.128 -> STS.128 -> UTMASTG.2D.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gifkit import *

assert 4096 * 2 == 8 * 1024 and 16 // 2 == 8          # 8 KiB row, 8 values per 16 B load
assert round(215.077 / 23.749, 2) == 9.06
assert round(215.077 / 51.164, 2) == 4.20
assert round(215.077 / 70.603, 2) == 3.05


def save_crisp(out_dir, name, frames, keys, hold_last=2800, hold=1100):
    """Save web/<name>.gif with 192-color FASTOCTREE palette and figures/<name>.png/.pdf."""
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


def tile_add():
    T = "cuTile: one CTA, one tile of a, b and c"
    PID = 2
    X0, W = 62, 118

    def strip(p, y, name, col, hi=None, filled=(), allhi=False):
        p.text(14, y + 17, name, 15, bold=True, fill=col, anchor="lm")
        for k in range(4):
            on = (hi == k) or allhi
            fl = k in filled
            p.box(X0 + k * (W + 4), y, W, 32, "tile %d" % k, fill=tint(col, 0.28) if (on or fl) else CELL,
                  outline=col if (on or fl) else MUTED, color=TEXT if (on or fl) else MUTED, bold=on)
        p.text(X0 + 4 * (W + 4) + 8, y + 17, "…", 17, fill=MUTED, anchor="lm")

    def cta(p, label, on=True):
        p.box(X0 + PID * (W + 4) - 40, 176, W + 80, 46, label, fill=tint(ROSE, 0.1) if on else WHITE, outline=ROSE, color=TEXT, bold=True)

    def rng(p, y, k, col):
        p.text(X0 + k * (W + 4) + W / 2, y + 36, "elements [%d·tile_size, %d·tile_size)" % (k, k + 1), 13, anchor="mt", fill=col)

    fr = []
    p = Panel(T, ["Arrays a, b and c sit in global memory (HBM). cuTile cuts each one into tiles", "of tile_size elements; an index counts tiles, not elements."])
    strip(p, 70, "a", BLUE); strip(p, 130, "b", AMBER); strip(p, 250, "c", GREEN)
    fr.append((p, 2400))
    p = Panel(T, ["The host launches one CTA per tile. pid = ct.bid(0) is the CTA's index", "along the grid; here the CTA with pid = 2 is shown."])
    strip(p, 70, "a", BLUE); strip(p, 130, "b", AMBER); strip(p, 250, "c", GREEN)
    cta(p, "CTA pid = %d" % PID)
    fr.append((p, 2400))
    gl = X0 + PID * (W + 4) - 2            # the 4 px gap left of tile 2
    gr = X0 + (PID + 1) * (W + 4) - 2      # the 4 px gap right of tile 2
    p = Panel(T, ["a_tile = ct.load(a, index=(pid,), shape=(tile_size,)):", "tile index 2 starts at element pid · tile_size = 2 · tile_size."])
    strip(p, 70, "a", BLUE, hi=PID); strip(p, 130, "b", AMBER); strip(p, 250, "c", GREEN)
    cta(p, "a_tile")
    p.arrow(gl, 102, gl, 175, BLUE, 1.8)
    fr.append((p, 2600))
    p = Panel(T, ["b_tile = ct.load(b, index=(pid,), shape=(tile_size,)): the same index,", "so the same element range of b."])
    strip(p, 70, "a", BLUE, hi=PID); strip(p, 130, "b", AMBER, hi=PID); strip(p, 250, "c", GREEN)
    cta(p, "a_tile, b_tile")
    p.line(gl, 102, gl, 175, BLUE, 1.2)
    p.arrow(gr, 162, gr, 175, AMBER, 1.8)
    fr.append((p, 2600))
    p = Panel(T, ["result = a_tile + b_tile: one statement adds the two whole tiles.", "The code names no thread, no shared buffer, no Tensor Core instruction."])
    strip(p, 70, "a", BLUE, hi=PID); strip(p, 130, "b", AMBER, hi=PID); strip(p, 250, "c", GREEN)
    cta(p, "result = a_tile + b_tile")
    fr.append((p, 2600))
    p = Panel(T, ["ct.store(c, index=(pid,), tile=result): the tile goes back to the same tile index of c."])
    strip(p, 70, "a", BLUE, hi=PID); strip(p, 130, "b", AMBER, hi=PID); strip(p, 250, "c", GREEN, hi=PID)
    cta(p, "result")
    p.arrow(X0 + PID * (W + 4) + W / 2, 222, X0 + PID * (W + 4) + W / 2, 248, GREEN, 1.6)
    rng(p, 250, PID, GREEN)
    fr.append((p, 2600))
    p = Panel(T, ["Every CTA does the same with its own pid, so tile k of c comes from", "tile k of a and tile k of b. The grid covers all tiles."])
    strip(p, 70, "a", BLUE, allhi=True); strip(p, 130, "b", AMBER, allhi=True); strip(p, 250, "c", GREEN, allhi=True)
    for k in range(4):
        p.box(X0 + k * (W + 4), 172, W, 38, "pid = %d" % k, fill=tint(ROSE, 0.1), outline=ROSE, bold=True)
        p.line(X0 + k * (W + 4) + W / 2, 162, X0 + k * (W + 4) + W / 2, 172, MUTED, 1.0)
        p.arrow(X0 + k * (W + 4) + W / 2, 210, X0 + k * (W + 4) + W / 2, 248, MUTED, 1.0)
    fr.append((p, 3200))
    return fr


def k2_fusion():
    T = "K2 Fused Add + RMSNorm on B300 (M = D = 4096, BF16)"
    fr = []

    # Frame 0: Unfused PyTorch eager round-trips
    p = Panel(T, ["Unfused PyTorch eager launches separate ops (x + r, pow(2).mean, rsqrt, h * rstd * w),",
                  "writing and re-reading intermediates across HBM: 215.08 µs median on B300."])
    ops = [("x + r → h", 22), ("h² → mean", 174), ("rsqrt", 326), ("h · rstd · w", 464)]
    p.rect(18, 198, 604, 54, fill=CELL, outline=MUTED, width=1.2)
    p.text(320, 225, "Global Memory (HBM3e) — repeated intermediate round-trips", 14, bold=True, anchor="mm")
    for name, x0 in ops:
        w = 132 if x0 < 450 else 154
        p.box(x0, 82, w, 46, name, fill=tint(ROSE, 0.16), outline=ROSE, bold=True)
        cx = x0 + w / 2
        p.arrow(cx - 12, 196, cx - 12, 130, ROSE, 1.5)
        p.arrow(cx + 12, 130, cx + 12, 196, ROSE, 1.5)
    p.text(320, 278, "Unfused PyTorch eager: 215.077 µs", 16, bold=True, fill=ROSE, anchor="mm")
    fr.append((p, 2600))

    # Frame 1: Single-pass HBM fusion (8 B/element)
    p = Panel(T, ["Fused kernel (Triton / CuTe Python / cuTile): read x, r once (4 B/elem), keep intermediates",
                  "on chip (registers / SMEM), write h, y once (4 B/elem) = 8 B/element (128.02 MiB/call)."])
    p.box(16, 86, 132, 48, "HBM read x (2 B)", fill=tint(BLUE, 0.18), outline=BLUE, bold=True)
    p.box(16, 166, 132, 48, "HBM read r (2 B)", fill=tint(BLUE, 0.18), outline=BLUE, bold=True)
    p.rect(186, 80, 268, 140, fill=tint(GREEN, 0.14), outline=GREEN, width=1.6)
    p.text(320, 114, "Single-Pass Fused CTA", 15, bold=True, fill=GREEN, anchor="mm")
    p.text(320, 144, "h = bf16(x + r)", 13, mono=True, anchor="mm")
    p.text(320, 168, "rstd = rsqrt(mean(h²) + eps)", 13, mono=True, anchor="mm")
    p.text(320, 194, "on-chip (registers / SMEM)", 13, fill=MUTED, anchor="mm")
    p.box(492, 86, 132, 48, "HBM write y (2 B)", fill=tint(GREEN, 0.2), outline=GREEN, bold=True)
    p.box(492, 166, 132, 48, "HBM write h (2 B)", fill=tint(GREEN, 0.2), outline=GREEN, bold=True)
    p.arrow(148, 110, 184, 128, BLUE, 1.6)
    p.arrow(148, 190, 184, 172, BLUE, 1.6)
    p.arrow(454, 128, 490, 110, GREEN, 1.6)
    p.arrow(454, 172, 490, 190, GREEN, 1.6)
    p.text(320, 258, "Total HBM traffic: 8 B/element (134,242,304 B = 128.02 MiB per call)", 14, bold=True, anchor="mm")
    fr.append((p, 2800))

    # Frame 2 & 3: Measured B300 K2 latency bars across tools (max 3 accent hues: ROSE, BLUE, GREEN)
    bars = [
        ("PyTorch eager (unfused)", 215.077, "215.08 µs (1.00×)", ROSE),
        ("cuTile (@ct.kernel, TMA)", 70.603, "70.60 µs (3.05×)", BLUE),
        ("CuTe Python (@cute.kernel)", 51.164, "51.16 µs (4.20× · vec 27.44 µs)", BLUE),
        ("Triton (@triton.jit)", 23.749, "23.75 µs (9.06× · 5,652 GB/s)", GREEN),
    ]
    for show_all, cap in (
        (False, ["Flagship pair on B300: fusing Add + RMSNorm cuts latency from 215.08 µs (eager)",
                 "to 23.75 µs in Triton (9.06×) and 70.60 µs in cuTile (3.05×)."]),
        (True, ["Measured B300 medians at M = D = 4096 BF16 (logs: raw/k2_rmsnorm_*.log,",
                "labs/ch14_cute_twins_b300.log). Every fused kernel beats unfused eager by 3×–9×."]),
    ):
        p = Panel(T, cap)
        rows_to_draw = [bars[0], bars[1], bars[3]] if not show_all else bars
        y_step = 62 if not show_all else 52
        y_start = 74 if not show_all else 64
        max_w = 200.0
        for idx, (label, us, tag, col) in enumerate(rows_to_draw):
            y = y_start + idx * y_step
            p.text(14, y + 16, label, 13, bold=True, anchor="lm")
            bw = max(14, int(round(max_w * (us / 215.077))))
            p.rect(238, y + 2, bw, 28, fill=tint(col, 0.26), outline=col, width=1.4)
            p.text(238 + bw + 8, y + 16, tag, 13, bold=True, fill=col, anchor="lm")
        fr.append((p, 2600 if not show_all else 3600))

    return fr


def load_paths():
    T = "One row of x (8 KiB BF16): Triton vs cuTile data path"
    ROWY, TY, CY = 62, 128, 214

    def hbm(p):
        p.rect(14, 110, 96, 140, fill=CELL, outline=MUTED, width=1.2)
        p.text(62, 165, "HBM", 15, bold=True, anchor="mm")
        p.text(62, 195, "row of x", 13, fill=MUTED, anchor="mm")

    def path_t(p, on, done=False):
        col = BLUE if on else GRID
        ink = TEXT if on else MUTED
        p.text(130, TY - 14, "Triton", 14, bold=True, fill=BLUE if on else MUTED, anchor="lb")
        p.arrow(110, TY + 22, 130, TY + 22, col, 1.6)
        p.box(130, TY, 132, 44, "LDG.E.128", fill=tint(BLUE, 0.2) if on else WHITE, outline=col, color=ink, bold=on)
        p.arrow(262, TY + 22, 505, TY + 22, col, 1.6)
        if on:
            p.text(384, TY + 12, "16 B = 8 values", 13, anchor="mb", fill=BLUE)
        p.box(505, TY, 110, 44, "registers", fill=tint(BLUE, 0.2) if (on and done) else WHITE, outline=col, color=ink)

    def path_c(p, on, stage=0):
        col = AMBER if on else GRID
        ink = TEXT if on else MUTED
        p.text(130, CY - 14, "cuTile", 14, bold=True, fill=AMBER if on else MUTED, anchor="lb")
        p.arrow(110, CY + 22, 130, CY + 22, col, 1.6)
        p.box(130, CY, 132, 44, "UTMALDG.2D", fill=tint(AMBER, 0.2) if (on and stage >= 1) else WHITE, outline=col, color=ink, bold=on and stage >= 1)
        p.arrow(262, CY + 22, 282, CY + 22, col, 1.6)
        p.box(282, CY, 90, 44, "SMEM", fill=tint(AMBER, 0.2) if (on and stage >= 1) else WHITE, outline=col, color=ink)
        p.arrow(372, CY + 22, 392, CY + 22, col, 1.6)
        p.box(392, CY, 100, 44, "LDS.128", fill=tint(AMBER, 0.2) if (on and stage >= 2) else WHITE, outline=col, color=ink, bold=on and stage >= 2)
        p.arrow(492, CY + 22, 505, CY + 22, col, 1.6)
        p.box(505, CY, 110, 44, "registers", fill=tint(AMBER, 0.2) if (on and stage >= 2) else WHITE, outline=col, color=ink)

    fr = []
    p = Panel(T, ["One row of x at D = 4096 holds 4096 BF16 values × 2 B = 8 KiB in HBM.", "Triton and cuTile lower the load of that row in different ways."])
    hbm(p)
    p.text(320, 100, "4096 × 2 B = 8 KiB", 17, bold=True, anchor="mm")
    fr.append((p, 2400))
    p = Panel(T, ["Triton: x = tl.load(X + row * D + cols, …) becomes ld.global.v4.b32 in PTX,", "LDG.E.128 in SASS: each thread loads 16 B, which is 8 BF16 values."])
    hbm(p); path_t(p, True); path_c(p, False)
    fr.append((p, 2600))
    p = Panel(T, ["The loaded values go straight into registers. No shared memory is involved."])
    hbm(p); path_t(p, True, True); path_c(p, False)
    fr.append((p, 2400))
    p = Panel(T, ["cuTile: ct.load(X, index=(row, 0), shape=(1, TILE_N)) asks for the row as a tile.", "The SASS has no LDG: UTMALDG.2D, the TMA load, copies the tile to shared memory."])
    hbm(p); path_t(p, False); path_c(p, True, 1)
    fr.append((p, 2800))
    p = Panel(T, ["Then LDS.128 reads the tile from shared memory into registers."])
    hbm(p); path_t(p, False); path_c(p, True, 2)
    fr.append((p, 2400))
    p = Panel(T, ["Store path mirrors load: Triton writes straight from registers (STG.E.128); cuTile writes",
                  "registers → SMEM (STS.128) → HBM (UTMASTG.2D). Both move 8 B/elem across HBM."])
    p.rect(14, 104, 78, 152, fill=CELL, outline=MUTED, width=1.2)
    p.text(53, 166, "HBM", 14, bold=True, anchor="mm")
    p.text(53, 192, "x, r", 13, fill=MUTED, anchor="mm")
    p.rect(548, 104, 78, 152, fill=CELL, outline=MUTED, width=1.2)
    p.text(587, 166, "HBM", 14, bold=True, anchor="mm")
    p.text(587, 192, "h, y", 13, fill=MUTED, anchor="mm")
    # Triton full row
    p.text(108, TY - 14, "Triton: direct register path (no tile SMEM)", 13, bold=True, fill=BLUE, anchor="lb")
    p.arrow(92, TY + 22, 112, TY + 22, BLUE, 1.5)
    p.box(112, TY, 112, 44, "LDG.E.128", fill=tint(BLUE, 0.2), outline=BLUE, bold=True)
    p.arrow(224, TY + 22, 260, TY + 22, BLUE, 1.5)
    p.box(260, TY, 118, 44, "registers", fill=tint(BLUE, 0.2), outline=BLUE, bold=True)
    p.arrow(378, TY + 22, 414, TY + 22, BLUE, 1.5)
    p.box(414, TY, 112, 44, "STG.E.128", fill=tint(BLUE, 0.2), outline=BLUE, bold=True)
    p.arrow(526, TY + 22, 548, TY + 22, BLUE, 1.5)
    # cuTile full row
    p.text(108, CY - 14, "cuTile: TMA shared-memory staging path", 13, bold=True, fill=AMBER, anchor="lb")
    p.arrow(92, CY + 22, 108, CY + 22, AMBER, 1.5)
    p.box(108, CY, 106, 44, "UTMALDG.2D", fill=tint(AMBER, 0.2), outline=AMBER, bold=True)
    p.arrow(214, CY + 22, 228, CY + 22, AMBER, 1.5)
    p.box(228, CY, 68, 44, "SMEM", fill=tint(AMBER, 0.2), outline=AMBER)
    p.arrow(296, CY + 22, 310, CY + 22, AMBER, 1.5)
    p.box(310, CY, 104, 44, "LDS / STS", fill=tint(AMBER, 0.2), outline=AMBER, bold=True)
    p.arrow(414, CY + 22, 428, CY + 22, AMBER, 1.5)
    p.box(428, CY, 102, 44, "UTMASTG.2D", fill=tint(AMBER, 0.2), outline=AMBER, bold=True)
    p.arrow(530, CY + 22, 548, CY + 22, AMBER, 1.5)
    fr.append((p, 3400))
    return fr


if __name__ == "__main__":
    out = out_dir_arg(__doc__)
    f = tile_add();    save_crisp(out, "ch14-tile-add", f, [2, 4, 5])
    f = k2_fusion();   save_crisp(out, "ch14-fig03", f, [0, 1, 3])
    f = load_paths();  save_crisp(out, "ch14-load-paths", f, [1, 3, 5])

GPUFigures.add({
  id: 'c09-tmem-address',
  title: 'Which warp lane receives this TMEM element?',
  printCaption: 'For TMEM row 70 and column 5, the offset is 0x00460005. Warp 2 receives the value in lane 6, slot 5 of its first eight-column load.',
  controls: [
    {label: 'TMEM row', min: 0, max: 127, initial: 70},
    {label: 'Column', min: 0, max: 255, initial: 5}
  ],
  height: 303,
  render([row, col], {rect, text, line, dot, C}) {
    const warp = Math.floor(row / 32), lane = row % 32;
    const load = Math.floor(col / 8), slot = col % 8;
    const hex = n => n.toString(16).toUpperCase().padStart(4, '0');
    let svg = text(232, 35, 'Address = base + 0x', 19, C.ink, 'end', 600);
    for (const [x, n, label, color, fill] of [
      [240, row, 'Row · bits 31–16', C.blue, C.sky],
      [427, col, 'Column · bits 15–0', C.purple, C.lilac]
    ]) {
      svg += rect(x, 8, 184, 54, fill);
      svg += text(x + 92, 24, label, 15, color, 'middle', 600);
      svg += text(x + 92, 46, hex(n), 21, color, 'middle', 700, true);
    }
    // Map the 128 × 256 tile to four 32-row quadrants.
    const x0 = 77, y0 = 103;
    svg += text(x0, 84, '0', 15, C.muted, 'start');
    svg += text(x0 + 128, 84, 'Column', 16, C.purple, 'middle', 600);
    svg += text(x0 + 256, 84, '255', 15, C.muted, 'end');
    for (let q = 0; q < 4; q++) {
      const y = y0 + 44 * q;
      svg += rect(x0, y, 256, 43, q === warp ? C.sky : C.faint, 'none', 2);
      svg += text(68, y + 22, (q * 32) + '–' + (q * 32 + 31), 15, q === warp ? C.blue : C.muted, 'end', q === warp ? 700 : 500);
    }
    const x = x0 + col + 0.5, y = y0 + (row + 0.5) * 44 / 32;
    svg += line(x0, y, x0 + 256, y, C.blue, 2);
    svg += line(x, y0, x, y0 + 176, C.purple, 2);
    svg += dot(x, y, 5, C.ink, C.paper, 1.5);
    svg += text(491, 106, row + ' = 32 × ' + warp + ' + ' + lane, 19, C.muted);
    svg += text(491, 137, 'Warp ' + warp + '  ·  lane ' + lane, 23, C.blue, 'middle', 700);
    svg += line(363, 167, 618, 167, C.rule);
    svg += text(491, 193, col + ' = 8 × ' + load + ' + ' + slot, 19, C.muted);
    svg += text(491, 222, 'Load ' + load + '  ·  slot ' + slot, 23, C.purple, 'middle', 700);
    for (let i = 0; i < 8; i++) {
      const left = 364 + 32 * i;
      svg += rect(left, 244, 29, 34, i === slot ? C.purple : C.lilac);
      svg += text(left + 14.5, 261, i, 17, i === slot ? C.paper : C.purple, 'middle', 600);
    }
    const note = 'Warps 0–3 sweep columns in order. Load ' + load + ' (zero-based) reads columns ' +
      (8 * load) + '–' + (8 * load + 7) + ' with .32x32b.x8. The address offset is 0x' + hex(row) + hex(col) + '.';
    return {svg, note};
  }
});

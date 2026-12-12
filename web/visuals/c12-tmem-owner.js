GPUFigures.add({
  id: 'c12-tmem-owner',
  title: 'Which thread owns this cell in a K2a slice?',
  printCaption: 'Warp 3, lane 5 owns row 101 of a 128 by 32 slice. Its fourth value sits at column 3, giving column-major offset 101 + 128 x 3 = 485.',
  controls: [
    {label: 'TMEM row', min: 0, max: 127, initial: 101},
    {label: 'Column in slice', min: 0, max: 31, initial: 3}
  ],
  height: 300,
  render([row, col], {rect, line, text, dot, C}) {
    const warp = Math.floor(row / 32);
    const lane = row % 32;
    const offset = row + 128 * col;
    const x = 82 + col * 7 + 3.5;
    const y = 46 + row * 1.75 + 0.875;
    let svg = text(194, 19, '32 columns', 17, C.muted);
    for (let w = 0; w < 4; w++) {
      const top = 46 + w * 56;
      const active = w === warp;
      svg += text(71, top + 28, 'Warp ' + w, 17, active ? C.blue : C.muted, 'end', active ? 700 : 500);
      svg += rect(82, top, 224, 56, active ? C.sky : C.faint, C.rule, 0);
    }
    for (let i = 1; i < 32; i++) {
      svg += line(82 + i * 7, 46, 82 + i * 7, 270, C.rule);
    }
    svg += line(x, 46, x, 270, C.orange, 2);
    svg += line(82, y, 306, y, C.blue, 3);
    svg += dot(x, y, 6, C.orange, C.paper, 2);
    svg += text(194, 286, '128 rows', 17, C.muted);

    svg += text(347, 26, 'Thread ' + row, 22, C.blue, 'start', 700);
    svg += text(347, 57, 'Warp ' + warp + '   ×   32   +   lane ' + lane, 18, C.ink, 'start');
    svg += text(347, 95, 'Value index ' + col, 18, C.orange, 'start', 700);
    // Magnify four adjacent values in the same thread.
    const first = Math.min(28, Math.max(0, col - 1));
    for (let i = 0; i < 4; i++) {
      const v = first + i;
      const left = 347 + i * 70;
      const active = v === col;
      svg += text(left + 32, 126, 'v' + v, 16, active ? C.orange : C.muted);
      svg += rect(left, 142, 64, 39, active ? C.orange : C.faint, active ? C.orange : C.rule);
      svg += text(left + 32, 162, row + 128 * v, 18, active ? C.paper : C.ink, 'middle', 600);
    }
    svg += line(347, 201, 620, 201, C.rule);
    svg += text(347, 227, 'Slice offset in elements', 17, C.muted, 'start');
    svg += text(347, 259, row + ' + 128 × ' + col + ' = ' + offset, 21, C.ink, 'start', 700);
    return {svg, note: 'Each thread holds one row. Moving right adds 128 to the column-major offset. Crossing a 32-row boundary changes the warp.'};
  }
});

GPUFigures.add({
  id: 'c07-vector-alignment',
  title: 'Which rows can start a 128-bit FP32 load?',
  printCaption: 'A row stride of 1001 FP32 elements shifts each row start by 4 bytes modulo 16. Only rows 0 and 4 in this view support an aligned first vector.',
  controls: [
    {label: 'Row stride K', min: 1000, max: 1004, initial: 1001},
    {label: 'Slice starts at column', min: 0, max: 3, initial: 0}
  ],
  height: 292,
  render([stride, column], {rect, text, line, C}) {
    const offset = r => 4 * (r * stride + column);
    let svg = text(320, 18, 'Byte offset from aligned base = 4 × (row × ' + stride + ' + ' + column + ')', 19, C.ink, 'middle', 600);
    svg += text(30, 59, 'Row', 16, C.muted) + text(103, 59, 'Start (B)', 16, C.muted);
    svg += text(570, 59, 'Start mod 16', 16, C.muted);
    // The left edge is the 16-byte boundary at or below this row's start.
    for (let half = 0; half < 2; half++) {
      const x = 167 + 168 * half;
      svg += text(x + 84, 47, '16 B', 16, C.ink, 'middle', 600);
      for (let i = 0; i < 4; i++) svg += text(x + 21 + 42 * i, 67, '+' + (4 * i), 14, C.muted);
    }
    let aligned = 0;
    for (let r = 0; r < 5; r++) {
      const start = offset(r), residue = start % 16;
      const color = residue ? C.red : C.teal;
      if (!residue && r < 4) aligned++;
      const y = 97 + 35 * r;
      svg += text(30, y, r, 18) + text(103, y, start, 18, C.ink, 'middle', 500, true);
      for (let i = 0; i < 8; i++) {
        const j = i - residue / 4;
        const active = j >= 0 && j < 4;
        const x = 167 + 42 * i;
        svg += rect(x + 2, y - 14, 38, 28, active ? color : C.faint, 'none', 3);
        if (active) svg += text(x + 21, y, 'v' + j, 16, C.paper, 'middle', 600);
      }
      svg += text(570, y, residue + ' B', 18, color, 'middle', 700);
    }
    svg += line(335, 38, 335, 254, C.ink, 1.5);
    svg += text(320, 274, 'Rows aligned to 16 B  ·  ' + aligned + ' out of every 4', 18, aligned === 4 ? C.teal : C.red, 'middle', 600);
    const fix = column ? 'Check both the slice offset and the row stride in floats.' : 'Pad the physical stride to a multiple of four floats.';
    const note = aligned === 4
      ? 'Each four-float vector fits one aligned 16 B region. Moving the view by just one column changes the alignment of every row.'
      : 'Red vectors straddle two aligned regions. ' + fix + ' The alignment pattern repeats by row 4.';
    return {svg, note};
  }
});

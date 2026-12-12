GPUFigures.add({
  id: 'c12-k7-address',
  title: 'Which part of the K7 address is known at compile time?',
  printCaption: 'For row 2 and lane 13, the unrolled row contributes a constant 256 bytes. The lane adds 52 bytes at runtime, giving a 308-byte offset into the input.',
  controls: [
    {label: 'Unrolled row', min: 0, max: 31, initial: 2},
    {label: 'Lane', min: 0, max: 31, initial: 13}
  ],
  height: 300,
  render([row, lane], {rect, arrow, line, text, C}) {
    const base = 128 * row;
    const variable = 4 * lane;
    const sector = Math.floor(lane / 8);
    let svg = '';
    for (const [x, color, fill, title, expr] of [
      [18, C.blue, C.sky, 'PTX displacement', row + ' × 128 B = ' + base + ' B'],
      [334, C.teal, C.mint, 'Lane at runtime', lane + ' × 4 B = ' + variable + ' B']
    ]) {
      svg += rect(x, 8, 288, 78, fill);
      svg += text(x + 144, 29, title, 17, color, 'middle', 600);
      svg += text(x + 144, 60, expr, 21, color, 'middle', 700);
    }
    svg += arrow(161, 92, 224, 122, C.blue);
    svg += arrow(478, 92, 416, 122, C.teal);
    svg += text(320, 140, 'Input base + ' + (base + variable) + ' B', 21, C.ink, 'middle', 700);
    svg += line(18, 168, 622, 168, C.rule);
    svg += text(18, 191, 'Row ' + row + '   ·   32 FP32 words', 17, C.ink, 'start', 600);
    svg += text(622, 191, '32 B per sector', 17, C.muted, 'end');
    for (let s = 0; s < 4; s++) {
      const x = 18 + s * 153;
      const active = s === sector;
      for (let i = 0; i < 8; i++) {
        const selected = 8 * s + i === lane;
        svg += rect(x + i * 18, 215, 16, 35, selected ? C.teal : active ? C.mint : C.faint, active ? C.teal : C.rule, 1);
      }
      const first = base + 32 * s;
      svg += text(x + 71, 274, first + '–' + (first + 31) + ' B', 17, active ? C.teal : C.muted, 'middle', active ? 700 : 500);
    }
    return {svg, note: 'Each loop iteration has its own row displacement. The 32 lanes add consecutive word offsets and fill four sectors on an aligned row.'};
  }
});

GPUFigures.add({
  id: 'c10-triton-mask',
  title: 'Can one Triton program write into the next row?',
  printCaption: 'With D = 5, program 1 owns H offsets 5 through 9. Without a store mask its three padded zeros also target offsets 10 through 12 in row 2.',
  controls: [
    {label: 'Row width D', min: 3, max: 8, initial: 5},
    {label: 'Store mask', options: ['cols < D', 'Missing'], initial: 1}
  ],
  height: 331,
  render([d, missing], {rect, text, line, arrow, C}) {
    const block = 2 ** Math.ceil(Math.log2(d));
    const risk = missing ? block - d : 0;
    const left = 82, width = 540 / (2 * d);
    let svg = text(320, 19, 'Program 1  ·  BLOCK = ' + block + '  ·  H + ' + d + ' + cols', 19, C.ink, 'middle', 650);
    svg += text(68, 60, 'cols', 17, C.muted, 'end', 600);
    svg += text(68, 101, 'h', 17, C.muted, 'end', 600);
    svg += text(68, 224, 'Offset', 16, C.muted, 'end', 600);
    svg += line(352, 44, 352, 249, C.ink, 1.5, '4 3');
    for (let j = 0; j < 2 * d; j++) {
      const x = left + width * j, mid = x + width / 2;
      const valid = j < d, inBlock = j < block;
      const writes = inBlock && (valid || missing);
      const color = valid ? C.blue : writes ? C.red : C.muted;
      if (inBlock) {
        svg += text(mid, 60, j, 17, color, 'middle', 600);
        svg += rect(x + 2, 82, width - 4, 38, valid ? C.sky : C.faint);
        svg += text(mid, 101, valid ? j + 1 : 0, 19, color, 'middle', 650);
        if (writes) {
          svg += arrow(mid, 129, mid, 196, color, 2.5);
        } else {
          svg += line(mid, 129, mid, 160, C.muted, 1.5, '4 3');
          svg += line(mid - 7, 161, mid + 7, 161, C.muted, 2.5);
        }
      }
      svg += rect(x + 2, 202, width - 4, 44, writes ? color : C.faint, 'none', 3);
      svg += text(mid, 224, d + j, 17, writes ? C.paper : C.muted, 'middle', 600);
    }
    svg += text(217, 268, 'H row 1  ·  owned', 18, C.blue, 'middle', 650);
    svg += text(487, 268, 'H row 2  ·  neighbor', 18, risk ? C.red : C.muted, 'middle', 650);
    svg += text(320, 309, risk ? risk + (risk === 1 ? ' store crosses' : ' stores cross') + ' the row boundary' : 'All stores stay inside row 1', 20, risk ? C.red : C.teal, 'middle', 650);
    const note = risk
      ? 'Masked loads supply zeros for the tail. Without a store mask, writing those zeros can race program 2 at H offset ' + (2 * d) + '.'
      : d === block ? 'The block exactly fits the row. A non-power-of-two width introduces padded positions.'
        : 'The same predicate protects both sides. Tail positions get zero on load and issue no store, leaving row 2 to program 2.';
    return {svg, note};
  }
});

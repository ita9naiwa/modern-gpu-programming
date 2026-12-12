GPUFigures.add({
  id: 'c02-coalesce',
  title: 'Can two modes merge even when the layout has holes?',
  printCaption: 'Layout (4,2):(2,8) visits the even offsets from 0 to 14. The step stays at two across the mode boundary, so coalesce returns 8:2.',
  controls: [
    {label: 'First stride', options: ['1', '2'], initial: 1},
    {label: 'Second stride', min: 0, max: 12, initial: 8}
  ],
  height: 308,
  render([first, d1], {rect, line, text, dot, C}) {
    const d0 = first + 1;
    const merge = 4 * d0 === d1;
    const layout = '(4,2):(' + d0 + ',' + d1 + ')';
    const x = i => 75 + i * 75;
    const y = off => 221 - 9 * off;
    const offset = i => (i % 4) * d0 + Math.floor(i / 4) * d1;
    let svg = text(16, 18, 'Offset', 16, C.muted, 'start', 600);
    svg += dot(113, 18, 6, C.blue);
    svg += text(129, 18, 'Layout ' + layout, 18, C.blue, 'start', 600);
    svg += dot(443, 18, 8, C.paper, C.purple, 2);
    svg += text(461, 18, 'Candidate 8:' + d0, 18, C.purple, 'start', 600);

    svg += rect(x(3) + 37.5, 42, 272.5, 179, C.faint, 'none', 0);
    for (let off = 0; off <= 18; off += 3) {
      svg += line(65, y(off), 610, y(off));
      svg += text(47, y(off), off, 15, C.muted, 'end');
    }
    svg += line(x(3) + 37.5, 42, x(3) + 37.5, 221, C.muted, 1, '4 4');
    svg += line(x(0), y(0), x(7), y(7 * d0), C.purple, 2, '5 4');
    for (let i = 0; i < 8; i++) {
      svg += text(x(i), 242, i, 16, C.muted);
      if (i) {
        const boundary = i === 4 && !merge;
        svg += line(x(i - 1), y(offset(i - 1)), x(i), y(offset(i)), boundary ? C.orange : C.blue, 3);
      }
    }
    for (let i = 0; i < 8; i++) {
      svg += dot(x(i), y(i * d0), 9, 'none', C.purple, 2);
      svg += dot(x(i), y(offset(i)), 5.5, C.blue, C.paper);
    }
    svg += text(46, 242, 'i', 17, C.muted, 'end', 600, true);
    svg += line(16, 262, 624, 262);
    svg += text(16, 286, 'Offset at i = 4  ·  ' + d1 + (merge ? ' = ' : ' ≠ ') + '4 × ' + d0,
      18, merge ? C.teal : C.orange, 'start', 600);
    svg += text(624, 286, merge ? 'Merge into 8:' + d0 : 'Keep ' + layout, 19, merge ? C.teal : C.orange, 'end', 600);
    const note = merge ? 'Every offset matches the candidate. The step stays at ' + d0 +
      (d0 === 2 ? ', so even a layout that skips every odd offset can merge.' : ' throughout the eight consecutive elements.')
      : 'From i = 3 to i = 4 the offset changes by ' + (d1 - 3 * d0) + '. A single stride of ' + d0 +
        ' would place i = 4 at offset ' + (4 * d0) + '.';
    return {svg, note};
  }
});

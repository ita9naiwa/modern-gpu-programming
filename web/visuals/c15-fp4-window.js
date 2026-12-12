GPUFigures.add({
  id: 'c15-fp4-window',
  title: 'Which FP4 MMA steps cross a buffer boundary?',
  printCaption: 'MMA2 reads 96 FP4 values from bytes 96 through 143. The first 32 bytes lie in buffer 0 and the remaining 16 bytes lie in buffer 1.',
  controls: [
    {label: 'MMA index', min: 0, max: 7, initial: 2}
  ],
  height: 290,
  render([step], {rect, line, text, C}) {
    // The same 384 bytes viewed as 8 instructions and as 3 buffers.
    const start = 48 * step;
    const buf = Math.floor(start / 128);
    const offset = start % 128;
    const first = Math.min(48, 128 - offset);
    const rest = 48 - first;
    const x = byte => 32 + 1.5 * byte;
    let svg = text(32, 18, '8 × 48 B', 18, C.ink, 'start', 700);
    svg += text(608, 18, 'MMA' + step + '    K [' + 2 * start + ', ' + (2 * start + 96) + ')', 18, C.blue, 'end', 700);
    for (let i = 0; i < 8; i++) {
      const on = i === step;
      svg += rect(x(48 * i) + 1, 41, 70, 38, on ? C.blue : C.faint, on ? C.blue : C.rule, 2);
      svg += text(x(48 * i + 24), 60, i, 18, on ? C.paper : C.muted, 'middle', 600);
    }
    svg += rect(x(start), 80, 72, 43, C.sky, 'none', 0);
    for (let b = 0; b <= 3; b++) {
      const left = x(b * 128);
      svg += line(left, 85, left, 162, C.muted, 1.5, '4 3');
      svg += text(left + (b === 3 ? -5 : 5), 101, 128 * b, 16, C.ink, b === 3 ? 'end' : 'start', 600);
      if (b < 3) svg += text(left + 96, 181, 'Buffer ' + b, 17, C.ink, 'middle', 600);
    }
    for (let i = 0; i < 24; i++) {
      const byte = 16 * i;
      const on = byte >= start && byte < start + 48;
      const ink = byte < start + first ? C.blue : C.orange;
      svg += rect(x(byte) + 1, 123, 22, 35, on ? ink : C.faint, on ? ink : C.rule, 1);
    }
    svg += text(32, 217, '3 × 128 B', 18, C.ink, 'start', 700);
    svg += text(608, 217, 'Each block holds 16 B', 17, C.muted, 'end');
    svg += line(32, 239, 608, 239, C.rule);
    svg += text(32, 263, 'Buffer ' + buf + ' [' + offset + ', ' + (offset + first) + ')   ' + first + ' B', 18, C.blue, 'start', 700);
    svg += text(608, 263, rest ? '+   Buffer ' + (buf + 1) + ' [0, ' + rest + ')   ' + rest + ' B' : 'No wrap', 18, rest ? C.orange : C.teal, 'end', 700);
    const note = rest
      ? 'The last ' + rest + ' bytes come from the next buffer. The descriptor enables wrapping so one MMA can read both slices.'
      : 'All 96 FP4 elements fit in buffer ' + buf + '. Compare MMA2 and MMA5 to see the two ways a 48-byte read can cross a 128-byte boundary.';
    return {svg, note};
  }
});

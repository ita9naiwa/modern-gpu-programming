GPUFigures.add({
  id: 'c08-tma-tail',
  title: 'What reaches shared memory at the edge of a TMA box?',
  printCaption: 'At K = 4100 the padded BF16 pitch is 8208 bytes. Each row of the last TMA box holds four data values and 60 zeros, including the padding positions.',
  controls: [
    {label: 'Logical width K', min: 4097, max: 4160, initial: 4100},
    {label: 'BF16 row pitch', options: ['Tight', 'Pad to 8'], initial: 1}
  ],
  height: 322,
  render([k, pad], {rect, text, arrow, line, C}) {
    const pitch = pad ? Math.ceil(k / 8) * 8 : k;
    const bytes = 2 * pitch, valid = bytes % 16 === 0;
    const tail = k - 4096, zeros = 64 - tail;
    let svg = text(320, 18, 'Row pitch = ' + pitch + ' × 2 B = ' + bytes + ' B', 21, C.ink, 'middle', 650);
    svg += text(320, 45, valid ? 'Multiple of 16 B' : 'Remainder ' + bytes % 16 + ' B after division by 16', 17, valid ? C.teal : C.red, 'middle', 600);
    svg += text(147, 80, 'Columns 4096–4159', 19, C.ink, 'middle', 600);
    svg += text(493, 80, 'One row of a 128 × 64 box', 19, C.ink, 'middle', 600);
    // Two views of a single row, wrapped every eight BF16 values.
    for (let i = 0; i < 64; i++) {
      const x = 20 + (i % 8) * 32, y = 99 + Math.floor(i / 8) * 20;
      const real = i < tail, padding = !real && 4096 + i < pitch;
      svg += rect(x, y, 29, 17, real ? C.teal : padding ? C.sand : C.faint, padding ? C.orange : 'none', 2);
      if (padding) svg += line(x + 6, y + 14, x + 23, y + 3, C.orange, 1.5);
      if (valid) {
        svg += rect(x + 346, y, 29, 17, real ? C.teal : C.sky, 'none', 2);
        if (!real) svg += text(x + 360.5, y + 8.5, '0', 14, C.blue);
      }
    }
    svg += text(147, 276, 'In bounds ' + tail + '  ·  Pad ' + (pitch - k), 18, C.teal, 'middle', 600);
    if (valid) {
      svg += arrow(288, 177, 352, 177, C.blue, 3);
      svg += text(320, 153, 'TMA', 16, C.blue, 'middle', 650);
      svg += text(493, 276, 'Copied ' + tail + '  ·  Zeroed ' + zeros, 18, C.blue, 'middle', 600);
      svg += text(320, 306, 'Completion count = 128 × 64 × 2 = 16,384 B', 18, C.ink, 'middle', 600);
    } else {
      svg += rect(366, 99, 253, 157, C.rose, C.red);
      svg += text(493, 157, 'Invalid row pitch', 21, C.red, 'middle', 650);
      svg += text(493, 191, 'No TMA transfer', 17, C.red);
      svg += text(320, 306, 'Next aligned pitch = ' + (Math.ceil(k / 8) * 8) + ' elements', 18, C.ink, 'middle', 600);
    }
    const note = !valid
      ? 'The tensor map fails the stride check. Pad by ' + (8 - (k % 8)) + ' BF16 ' + (k % 8 === 7 ? 'element' : 'elements') + ' per row, keeping the logical width at ' + k + '.'
      : 'Read each row left to right, eight values per line. ' + (zeros
        ? 'TMA zero-fills past logical K, including any striped padding. The full box counts toward completion.'
        : 'All 64 values come from memory. Decrease K to see zero-fill at the right edge.');
    return {svg, note};
  }
});

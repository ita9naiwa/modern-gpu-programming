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
    let svg = text(320, 18, 'Logical K = ' + k + '   ·   Pitch = ' + pitch + ' × 2 B = ' + bytes + ' B', 20, C.ink, 'middle', 600);
    svg += text(320, 46, valid ? 'One row of the last box: columns 4096–4159' : 'The pitch leaves a remainder of ' + bytes % 16 + ' B modulo 16', 17, valid ? C.muted : C.red);
    // Each cell is one column of the same row. Gaps mark groups of eight.
    const x = i => 20 + 9 * i + 3 * Math.floor(i / 8);
    svg += text(20, 83, 'Source row', 18, C.ink, 'start', 600);
    svg += text(620, 83, tail + ' data   ·   ' + (pitch - k) + ' pad   ·   ' + (4160 - pitch) + ' past the pitch', 17, C.ink, 'end');
    for (let i = 0; i < 64; i++) {
      const real = i < tail, padding = !real && 4096 + i < pitch;
      svg += rect(x(i), 101, 8, 30, real ? C.teal : padding ? C.sand : C.faint, padding ? C.orange : 'none', 1);
      if (padding) svg += line(x(i) + 1, 128, x(i) + 7, 104, C.orange, 1.3);
      if (valid) svg += rect(x(i), 207, 8, 30, real ? C.teal : C.sky, 'none', 1);
    }
    if (valid) {
      svg += arrow(31, 144, 31, 192, C.blue, 3);
      svg += text(51, 166, 'TMA', 17, C.blue, 'start', 600);
      svg += text(620, 166, zeros ? 'Only columns below K are read' : 'All 64 columns are in bounds', 17, C.muted, 'end');
      svg += text(20, 260, 'Shared memory', 18, C.ink, 'start', 600);
      svg += text(620, 260, tail + ' copied   ·   ' + zeros + ' zero-filled', 18, C.blue, 'end', 600);
      svg += text(320, 302, 'Full box: 128 rows × 64 columns × 2 B = 16,384 B', 18, C.ink, 'middle', 600);
    } else {
      svg += rect(20, 166, 600, 89, C.rose, C.red);
      svg += text(320, 192, 'Invalid row pitch', 21, C.red, 'middle', 600);
      svg += text(320, 229, 'No TMA transfer', 17, C.red);
      svg += text(320, 302, 'Next aligned pitch = ' + (Math.ceil(k / 8) * 8) + ' elements', 18, C.ink, 'middle', 600);
    }
    const note = !valid
      ? 'The tensor map fails the stride check. Pad by ' + (8 - (k % 8)) + ' BF16 ' + (k % 8 === 7 ? 'element' : 'elements') + ' per row, keeping the logical width at ' + k + '.'
      : 'Each group shows eight columns of one row. ' + (zeros
        ? 'TMA copies the green values and fills the blue cells with zeros. It skips both striped padding and columns past the pitch.'
        : 'All 64 values come from memory. Decrease K to see zero-fill at the right edge.');
    return {svg, note};
  }
});

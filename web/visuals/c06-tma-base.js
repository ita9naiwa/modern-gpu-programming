GPUFigures.add({
  id: 'c06-tma-base',
  title: 'Where does TMA put chunk 0 when the buffer moves?',
  printCaption: 'With a buffer at byte 128, TMA writes chunk 0 of row 9 at byte 1,312. A reader applying the swizzle to the relative offset reads chunk 3 at byte 1,296.',
  controls: [
    {label: 'SMEM base', options: ['0 B', '128 B', '256 B', '512 B', '1024 B', '2048 B'], initial: 1},
    {label: 'Row', min: 0, max: 15, initial: 9}
  ],
  height: 300,
  render([baseIndex, row], {rect, text, arrow, line, C}) {
    const base = [0, 128, 256, 512, 1024, 2048][baseIndex];
    const start = base + 128 * row;
    const absoluteKey = (start / 128) % 8;
    const relativeKey = row % 8;
    const match = absoluteKey === relativeKey;
    const actualRead = relativeKey ^ absoluteKey;
    const x = p => 187 + p * 58;
    let svg = text(16, 18, 'SWIZZLE_128B  ·  row starts at ' + start + ' B', 18, C.ink, 'start', 600);
    svg += text(16, 58, 'Physical slot', 16, C.muted, 'start');
    svg += text(16, 102, 'TMA writes', 17, C.blue, 'start', 600);
    svg += text(16, 186, 'Reader expects', 17, C.purple, 'start', 600);
    for (let p = 0; p < 8; p++) {
      svg += text(x(p), 58, p, 17, C.muted);
      const selected = p === relativeKey;
      const target = p === absoluteKey;
      // XOR is its own inverse. Label a physical slot with its logical chunk.
      svg += rect(x(p) - 27, 82, 54, 40, target ? C.blue : selected ? C.rose : C.faint, selected && !match ? C.red : 'none');
      svg += text(x(p), 102, 'k' + (p ^ absoluteKey), 18, target ? C.paper : selected ? C.red : C.ink, 'middle', 600);
      svg += rect(x(p) - 27, 166, 54, 40, selected ? C.purple : C.faint);
      svg += text(x(p), 186, 'k' + (p ^ relativeKey), 18, selected ? C.paper : C.ink, 'middle', 600);
    }
    svg += arrow(x(relativeKey), 162, x(relativeKey), 126, match ? C.teal : C.red, 3);
    svg += line(16, 227, 624, 227);
    svg += text(16, 252, 'Absolute key ' + absoluteKey + '  ·  k0 at ' + (start + absoluteKey * 16) + ' B', 17, C.blue, 'start', 600);
    svg += text(624, 252, 'Relative key ' + relativeKey + '  ·  read ' + (start + relativeKey * 16) + ' B', 17, C.purple, 'end', 600);
    svg += text(320, 282, match ? 'Both keys select the same slot' : 'The reader gets k' + actualRead + ' instead of k0',
      18, match ? C.teal : C.red, 'middle', 600);
    const note = 'TMA takes the row key from the absolute byte address. ' + (match
      ? 'A multiple of 1,024 B preserves the key for all eight slots.'
      : 'Try base 1,024 B to make the offset-only reader agree with TMA.');
    return {svg, note};
  }
});

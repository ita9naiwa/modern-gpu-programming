GPUFigures.add({
  id: 'c04-row-pitch',
  title: 'Which rows can start a 16 B copy?',
  printCaption: 'With 1,004 BF16 values per row, each new row advances by 2,008 bytes. The first 16 B copy of each odd row straddles a 16 B boundary.',
  controls: [{label: 'BF16 values per row', options: ['1000','1001','1002','1004','1008'], initial: 3}],
  height: 340,
  render([index], {rect, line, text, C}) {
    const k = [1000, 1001, 1002, 1004, 1008][index], pitch = k * 2;
    const left = 148, byte = 11;
    let svg = text(16, 20, 'Row start', 19, C.ink, 'start', 650)
      + text(324, 20, 'First 16 B of each row', 19, C.ink, 'middle', 650)
      + text(624, 20, 'Mod 16', 19, C.ink, 'end', 650);
    for (let r = 0; r < 4; ++r) {
      const start = r * pitch, offset = start % 16;
      const top = 54 + r*53, color = offset ? C.orange : C.teal;
      svg += text(16, top+15, start + ' B', 20, C.ink, 'start', 550)
        + rect(left, top, byte*32, 30, C.faint, 'none', 0)
        + text(624, top+15, offset + ' B', 20, color, 'end', 650);
      for (let j = 0; j < 8; ++j) {
        const x = left + byte * (offset + 2*j);
        svg += rect(x+1, top, byte*2-2, 30, color, 'none', 2);
      }
    }
    for (let i = 0; i <= 2; ++i) {
      const x = left + byte*16*i;
      svg += line(x, 42, x, 256, C.ink, 2, '4 3')
        + text(x, 273, i*16+' B', 17, C.muted);
    }
    svg += text(320, 313, 'Pitch = ' + pitch + ' B = ' + Math.floor(pitch/16) + ' × 16 B + ' + pitch%16 + ' B',
      20, C.ink, 'middle', 650);
    return {svg, note: 'Each row starts in the 16 B interval that contains its first byte. Each colored cell is one BF16 value. ' +
      (pitch%16 ? 'The orange copies start off the boundary. Moving by 16 B preserves the misalignment.'
        : 'The pitch is a multiple of 16 B, so every row starts on a boundary.')};
  }
});

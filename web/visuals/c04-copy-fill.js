GPUFigures.add({
  id: 'c04-copy-fill',
  title: 'How does src_size change a 16 B copy?',
  printCaption: 'Each row occupies 16 B in shared memory. With three BF16 values left, the copy reads six bytes and fills the last ten with zeros.',
  controls: [{label: 'BF16 values left in the second row', min: 0, max: 8, initial: 3}],
  height: 300,
  render([n], {text, rect, line, C}) {
    let svg = text(16, 20, 'Valid input', 19, C.muted, 'start', 600)
      + text(304, 20, 'Shared memory', 19, C.ink, 'middle', 650)
      + text(494, 20, 'Copied', 18, C.blue, 'middle', 650)
      + text(586, 20, 'Zero fill', 18, C.teal, 'middle', 650);
    const rows = [['8 BF16', 16], [n + ' BF16', 2*n], ['1 FP32', 4], ['None', 0]];
    rows.forEach(([label, bytes], i) => {
      const y = 60 + 47*i;
      if (i === 1) svg += rect(8, y-22, 624, 44, C.faint, C.rule);
      svg += text(16, y, label, 20, C.ink, 'start', i === 1 ? 700 : 500);
      for (let j = 0; j < 16; ++j) {
        const x = 144 + 20*j;
        svg += rect(x, y-15, 18, 30, j < bytes ? C.blue : C.mint, 'none', 2);
        if (j >= bytes) svg += text(x+9, y, 0, 17, C.teal);
      }
      svg += text(494, y, bytes + ' B', 19, C.blue, 'middle', 650)
        + text(586, y, 16-bytes + ' B', 19, C.teal, 'middle', 650);
    });
    svg += line(16, 234, 624, 234)
      + text(320, 266, 'src_size = ' + n + ' × 2 = ' + 2*n + ' bytes', 22, C.blue, 'middle', 650, true);
    return {svg, note: 'Each box is one byte. The second copy reads ' + 2*n +
      ' B from the source. Its destination still spans 16 B, and both addresses must remain 16 B-aligned.'};
  }
});

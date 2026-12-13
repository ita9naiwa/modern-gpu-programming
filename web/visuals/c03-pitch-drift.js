GPUFigures.add({
  id: 'c03-pitch-drift',
  title: 'Why can the second row cost an extra sector?',
  printCaption: 'For 1,001 tightly packed FP32 pixels per row, follow the orange strips from row 1 to row 7. The first warp uses one more word of the fifth sector at each step. The nine-pixel tail still touches two sectors in every row.',
  controls: [
    {label: 'Row width', min: 992, max: 1024, initial: 1001, suffix: ' pixels'},
    {label: 'Row pitch', options: ['Packed', 'Round to 32 B', 'Round to 128 B'], initial: 0}
  ],
  height: 332,
  render([width, policy], {rect, line, text, C}) {
    const alignment = [4, 32, 128][policy];
    const pitch = Math.ceil(4 * width / alignment) * alignment;
    const full = Math.floor(width / 32);
    const tail = width % 32;
    const height = 1001;
    const requests = Math.ceil(width / 32) * height;
    const fmt = n => n.toLocaleString('en-US');
    const x = 110, sectorWidth = 73;

    let svg = text(16, 17, 'FP32  ·  ' + fmt(pitch) + ' B pitch', 18, C.ink, 'start', 600);
    svg += text(624, 17, full + ' full requests + ' + tail + (tail === 1 ? ' tail pixel per row' : ' tail pixels per row'), 17, C.muted, 'end');
    svg += text(20, 52, 'Row', 15, C.muted);
    svg += text(72, 52, 'Shift', 15, C.muted);
    svg += text(293, 52, 'First warp  ·  each box is 32 B', 17, C.ink, 'middle', 600);
    svg += text(520, 52, 'Full', 16, C.muted);
    svg += text(590, 52, 'Tail', 16, C.muted);

    let sectors = 0;
    for (let r = 0; r < height; r++) {
      const shift = (r * pitch) % 32;
      const warpSectors = Math.ceil((shift + 128) / 32);
      const tailSectors = tail ? Math.ceil((shift + tail * 4) / 32) : 0;
      sectors += full * warpSectors + tailSectors;
      if (r >= 8) continue;

      const y = 79 + 26 * r;
      svg += text(20, y, r, 16, C.ink);
      svg += text(72, y, shift + ' B', 16, C.muted);
      for (let s = 0; s < 5; s++) {
        const start = x + sectorWidth * s;
        svg += rect(start, y - 9, sectorWidth - 3, 18, C.faint, C.rule, 2);
        const first = Math.max(0, shift - s * 32);
        const end = Math.min(32, shift + 128 - s * 32);
        if (end > first) {
          const scale = (sectorWidth - 3) / 32;
          svg += rect(start + first * scale, y - 9, (end - first) * scale, 18, s === 4 ? C.orange : C.blue, 'none', 1);
        }
      }
      svg += text(520, y, warpSectors, 17, shift ? C.orange : C.blue, 'middle', 600);
      svg += text(590, y, tail ? tailSectors : '–', 17, C.muted);
    }
    svg += line(16, 282, 624, 282);
    svg += text(16, 307, fmt(sectors) + ' sectors / ' + fmt(requests) + ' requests', 18, C.ink, 'start', 600);
    svg += text(624, 307, (sectors / requests).toFixed(3) + ' sectors/req', 19, C.blue, 'end', 600);

    const useful = width * height * 4;
    const percent = (100 * useful / (32 * sectors)).toFixed(2);
    const note = 'Across 1,001 rows, ' + fmt(useful) + ' of ' + fmt(32 * sectors) + ' requested sector bytes are useful (' +
      percent + '%). Padding adds ' + (pitch - 4 * width) + ' B per row.';
    return {svg, note};
  }
});

GPUFigures.add({
  id: 'c07-cta-reuse',
  title: 'How does CTA order change the input tiles needed?',
  printCaption: 'With nine K tiles, the first nine CTAs touch 90 distinct input tiles in row-major order. Grouping three output rows reduces that count to 54.',
  controls: [
    {label: 'Grouped rows', options: ['1', '2', '3', '4', '8', '9'], initial: 2},
    {label: 'First CTAs', min: 1, max: 18, initial: 9}
  ],
  height: 350,
  render([choice, count], {rect, text, line, C}) {
    const group = [1, 2, 3, 4, 8, 9][choice];
    const side = 9, kTiles = 9, pitch = 24;
    let svg = line(320, 10, 320, 308, C.rule);
    function drawOrder(cx, rows, label) {
      const origin = cx - 94;
      const order = new Map(), a = new Set(), b = new Set();
      for (let bid = 0; bid < count; bid++) {
        const firstRow = Math.floor(bid / (side * rows)) * rows;
        const h = Math.min(side - firstRow, rows);
        const local = bid % (side * rows);
        const m = firstRow + local % h, n = Math.floor(local / h);
        order.set(m * side + n, bid + 1);
        a.add(m);
        b.add(n);
      }
      svg += text(cx, 17, label, 20, C.ink, 'middle', 650);
      svg += text(origin - 18, 48, 'B', 17, C.purple, 'middle', 700);
      svg += text(origin - 43, 80, 'A', 17, C.teal, 'middle', 700);
      for (let i = 0; i < side; i++) {
        svg += rect(origin + i * pitch, 40, 22, 16, b.has(i) ? C.purple : C.faint, 'none', 2);
        svg += rect(origin - 26, 68 + i * pitch, 16, 22, a.has(i) ? C.teal : C.faint, 'none', 2);
        for (let j = 0; j < side; j++) {
          const x = origin + j * pitch, y = 68 + i * pitch;
          const rank = order.get(i * side + j);
          const last = rank === count;
          svg += rect(x, y, 22, 22, last ? C.blue : rank ? C.sky : C.faint, 'none', 2);
          if (rank) svg += text(x + 11, y + 11, rank, 15, last ? C.paper : C.blue, 'middle', 650);
        }
      }
      const unique = (a.size + b.size) * kTiles;
      svg += text(cx, 304, '(' + a.size + ' A + ' + b.size + ' B) × 9 = ' + unique, 19, C.ink, 'middle', 600);
      return unique;
    }
    const base = drawOrder(160, 1, 'Row-major');
    const grouped = drawOrder(480, group, 'Groups of ' + group + (group === 1 ? ' row' : ' rows'));
    svg += text(320, 335, 'Distinct input tiles for the first ' + count + (count === 1 ? ' output tile' : ' output tiles'), 18, C.blue, 'middle', 600);
    const note = 'Each touched row needs 9 A tiles and each column needs 9 B tiles. ' +
      base + ' → ' + grouped + ' counts unique inputs, assuming perfect reuse within this batch.';
    return {svg, note};
  }
});

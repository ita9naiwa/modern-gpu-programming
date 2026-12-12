GPUFigures.add({
  id: 'c07-cta-broadcast',
  title: 'How many outputs reuse one staged GEMM input?',
  printCaption: 'In a 32 by 32 output tile, one A value feeds an entire row and one B value feeds an entire column. At K = 4096 this averages 256 input loads per output.',
  controls: [
    {label: 'CTA rows', options: ['4', '8', '16', '32'], initial: 3},
    {label: 'CTA columns', options: ['4', '8', '16', '32'], initial: 3}
  ],
  height: 327,
  render([r, c], {rect, line, arrow, text, C}) {
    const m = 4 * 2 ** r, n = 4 * 2 ** c;
    const k = 4096, readsA = k / n, readsB = k / m;
    const size = 224, x = 68, y = 75, w = size / n, h = size / m;
    const row = m / 2 - 1, col = n / 2;
    const sx = x + (col + 0.5) * w, sy = y + (row + 0.5) * h;
    let svg = text(180, 18, 'One step along K', 19, C.ink, 'middle', 600);
    svg += text(sx, 43, 'B[k, n]', 17, C.purple, 'middle', 650);
    svg += arrow(sx, 56, sx, y - 2, C.purple, 2);
    svg += text(34, sy - 21, 'A[m, k]', 16, C.blue, 'middle', 650);
    svg += arrow(15, sy, x - 2, sy, C.blue, 2);
    svg += rect(x, y, size, size, C.faint, 'none', 0);
    svg += rect(x, y + row * h, size, h, C.blue, 'none', 0);
    svg += rect(x + col * w, y, w, size, C.purple, 'none', 0);
    svg += rect(x + col * w, y + row * h, w, h, C.ink, 'none', 0);
    for (let i = 1; i < m; i++) svg += line(x, y + i * h, x + size, y + i * h, C.paper);
    for (let j = 1; j < n; j++) svg += line(x + j * w, y, x + j * w, y + size, C.paper);
    svg += text(180, 315, m + ' × ' + n + ' outputs', 16, C.muted);
    svg += line(313, 9, 313, 313, C.rule);
    svg += text(474, 19, 'GMEM loads per output', 20, C.ink, 'middle', 650);
    svg += text(474, 46, 'Across K = 4096', 17, C.muted);
    for (const [top, name, uses, reads, color, fill] of [
      [72, 'A', n, readsA, C.blue, C.sky], [161, 'B', m, readsB, C.purple, C.lilac]
    ]) {
      svg += rect(332, top, 285, 75, fill);
      svg += text(474, top + 22, 'One ' + name + ' feeds ' + uses + ' outputs', 18, color, 'middle', 600);
      svg += text(474, top + 51, '4096 / ' + uses + ' = ' + reads, 20, color, 'middle', 650);
    }
    svg += text(474, 264, 'With shared memory', 17, C.muted);
    svg += text(474, 295, '8192 → ' + (readsA + readsB) + ' loads', 23, C.teal, 'middle', 700);
    const note = 'Each output uses one input from each axis at this K position. Wider tiles share A more often. Taller tiles share B more often.';
    return {svg, note};
  }
});

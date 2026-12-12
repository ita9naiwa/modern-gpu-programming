GPUFigures.add({
  id: 'c10-residual-gradient',
  title: 'What if backward drops the residual gradient?',
  printCaption: 'The normalization path contributes [1, -1] and the residual path contributes [-1, 0]. Both x and r receive the combined gradient [0, -1].',
  controls: [
    {label: 'Upstream gy[0]', options: ['−2', '−1', '0', '1', '2'], initial: 4},
    {label: 'Upstream gh[0]', options: ['−2', '−1', '0', '1', '2'], initial: 1}
  ],
  height: 326,
  render([i, j], {rect, line, arrow, dot, text, C}) {
    const gy = i - 2, gh = j - 2;
    // At h = w = [1,1] and epsilon = 0, the RMSNorm Jacobian subtracts the row mean.
    const viaY = gy / 2, combined = viaY + gh;
    const fmt = n => String(n).replace('-', '−');
    const vec = (x, y) => '[' + fmt(x) + ', ' + fmt(y) + ']';
    let svg = text(320, 19, 'One row  ·  h = x + r = [1, 1]  ·  w = [1, 1]  ·  ε = 0', 19, C.ink, 'middle', 600);
    for (const [x, label, value, op, result, color, fill] of [
      [146, 'gy', gy, 'RMSNorm backward', vec(viaY, -viaY), C.blue, C.sky],
      [494, 'gh', gh, 'Residual path', vec(gh, 0), C.teal, C.mint]
    ]) {
      svg += rect(x - 113, 48, 226, 42, fill);
      svg += text(x, 69, label + ' = ' + vec(value, 0), 20, color, 'middle', 650, true);
      svg += line(x, 90, x, 104, color, 2);
      svg += text(x, 119, op, 18, color, 'middle', 600);
      svg += arrow(x, 134, x, 154, color, 2);
      svg += rect(x - 113, 157, 226, 42, fill, color, 6);
      svg += text(x, 178, result, 22, color, 'middle', 650, true);
    }
    svg += arrow(260, 178, 296, 178, C.blue, 2.5) + arrow(380, 178, 344, 178, C.teal, 2.5);
    svg += dot(320, 178, 21, C.ink) + text(320, 178, '+', 26, C.paper, 'middle', 650);
    svg += arrow(320, 199, 320, 231, C.ink, 2.5);
    svg += text(320, 253, 'dx = dr = ' + vec(combined, -viaY), 23, C.ink, 'middle', 700, true);
    svg += text(320, 300, 'Without gh, both would be ' + vec(viaY, -viaY), 19, gh ? C.red : C.muted, 'middle', 600);
    const note = gh === 0
      ? 'The residual branch contributes zero. Watch how changing gy[0] affects both coordinates through the normalization factor.'
      : (combined === 0 ? 'The two paths cancel in coordinate 0. ' : '') + 'Dropping gh changes dx[0] and dr[0] by ' + fmt(-gh) + '. Both inputs receive the sum because h = x + r.';
    return {svg, note};
  }
});

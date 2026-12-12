GPUFigures.add({
  id: 'c10-rope-pairs',
  title: 'Which coordinates rotate together in half-split RoPE?',
  printCaption: 'Half-split RoPE pairs coordinates 0 and 2 of [3, -4, 4, 3]. A 90-degree rotation maps (3, 4) to (-4, 3) and preserves the length of 5.',
  controls: [
    {label: 'Coordinate pair', options: ['0 and 2', '1 and 3'], initial: 0},
    {label: 'Pair angle', min: 0, max: 360, step: 15, initial: 90, suffix: '°'}
  ],
  height: 302,
  render([pair, degrees], {rect, line, arrow, text, dot, path, C}) {
    const v = [3, -4, 4, 3], half = [-v[2], -v[3], v[0], v[1]];
    const a = v[pair], b = v[pair + 2], theta = degrees * Math.PI / 180;
    const u = a * Math.cos(theta) - b * Math.sin(theta);
    const w = b * Math.cos(theta) + a * Math.sin(theta);
    const fmt = n => String(Math.round(100 * n) / 100).replace('-', '−');
    const cx = 145, cy = 152, scale = 21;
    let svg = dot(cx, cy, 5 * scale, C.faint, C.rule, 1.5);
    svg += line(17, cy, 273, cy, C.rule, 1.5) + line(cx, 24, cx, 280, C.rule, 1.5);
    svg += text(cx, 13, 'x[' + (pair + 2) + ']', 16, C.muted, 'middle', 600);
    svg += text(272, cy + 15, 'x[' + pair + ']', 16, C.muted, 'middle', 600);
    // Positive angles run counterclockwise in the mathematical coordinate frame.
    const arc = 45;
    if (degrees === 360) svg += dot(cx, cy, arc, 'none', C.orange, 2);
    else if (degrees > 0) {
      const start = [cx + a * arc / 5, cy - b * arc / 5];
      const end = [cx + u * arc / 5, cy - w * arc / 5];
      svg += path('M' + start.join(' ') + ' A45 45 0 ' + (degrees > 180 ? 1 : 0) + ' 0 ' + end.join(' '), C.orange, 2.5);
    }
    svg += arrow(cx, cy, cx + scale * a, cy - scale * b, C.blue, 5);
    svg += arrow(cx, cy, cx + scale * u, cy - scale * w, C.teal, 3);
    svg += dot(cx, cy, 4, C.ink);
    svg += text(145, 286, 'θ = ' + degrees + '°', 20, C.orange, 'middle', 650);
    svg += line(297, 15, 297, 287, C.rule);
    svg += text(470, 24, 'x', 19, C.blue, 'middle', 700, true);
    svg += text(470, 110, 'rotate_half(x)', 18, C.purple, 'middle', 650, true);
    for (let i = 0; i < 4; i++) {
      const left = 323 + 75 * i, active = i % 2 === pair;
      for (const [y, value, color] of [[44, v[i], C.blue], [130, half[i], C.purple]]) {
        svg += rect(left, y, 68, 40, active ? color : C.faint);
        svg += text(left + 34, y + 20, fmt(value), 21, active ? C.paper : C.muted, 'middle', 650);
      }
    }
    svg += text(470, 203, 'x cos θ + rotate_half(x) sin θ', 18, C.ink, 'middle', 600);
    svg += rect(323, 225, 293, 55, C.mint);
    svg += text(470, 252, 'Pair → (' + fmt(u) + ', ' + fmt(w) + ')', 22, C.teal, 'middle', 700);
    const note = 'Blue is the input pair (' + fmt(a) + ', ' + fmt(b) + '). Green is its rotation. Both have length 5. At 90°, the output is the highlighted pair in rotate_half(x).';
    return {svg, note};
  }
});

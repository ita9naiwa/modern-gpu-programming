GPUFigures.add({
  id: 'c05-tolerance',
  title: 'When does the same absolute error pass assert_close?',
  printCaption: 'With atol = 0.002 and rtol = 0.02, an absolute error of 0.012 passes at a reference magnitude of 0.5 or higher. At zero only atol contributes.',
  controls: [
    {label: 'atol', options: ['0', '0.002', '0.005', '0.01', '0.012'], initial: 1},
    {label: 'rtol', options: ['0', '0.005', '0.01', '0.02', '0.04'], initial: 3}
  ],
  height: 325,
  render([absolute, relative], {line, path, text, dot, C}) {
    // Thousandths make the equality case exact at each quarter-step.
    const a = [0, 2, 5, 10, 12][absolute];
    const r = [0, 5, 10, 20, 40][relative];
    const error = 12;
    const x = v => 88 + v * 504;
    const y = e => 233 - e * 3.45;
    const limit = v => a + r * v;
    const cross = (cx, cy) => line(cx - 5, cy - 5, cx + 5, cy + 5, C.red, 3) +
      line(cx - 5, cy + 5, cx + 5, cy - 5, C.red, 3);
    let svg = text(16, 18, 'Absolute error  ·  0.012', 18, C.ink, 'start', 600);
    svg += dot(433, 18, 6, C.teal);
    svg += text(446, 18, 'Pass', 17, C.teal, 'start', 600);
    svg += cross(543, 18);
    svg += text(557, 18, 'Fail', 17, C.red, 'start', 600);

    const area = 'M' + x(0) + ' ' + y(0) + 'V' + y(limit(0)) + 'L' + x(1) + ' ' + y(limit(1)) + 'V' + y(0) + 'Z';
    svg += path(area, 'none', 0, C.mint);
    for (let e = 0; e <= 50; e += 10) {
      svg += line(x(0), y(e), x(1), y(e));
      svg += text(65, y(e), (e / 1000).toFixed(2), 15, C.muted, 'end');
    }
    svg += line(x(0), y(limit(0)), x(1), y(limit(1)), C.teal, 3);
    svg += line(x(0), y(error), x(1), y(error), C.ink, 1.5, '4 4');
    let passes = 0;
    for (let j = 0; j <= 4; j++) {
      const v = j / 4;
      const pass = error <= limit(v);
      if (pass) passes++;
      svg += pass ? dot(x(v), y(error), 7, C.teal, C.paper, 2) : cross(x(v), y(error));
      svg += text(x(v), 252, v, 16, C.muted);
    }
    svg += text(340, 275, 'Reference magnitude', 16, C.muted);
    svg += line(16, 289, 624, 289);
    svg += text(16, 307, 'Limit = ' + a / 1000 + ' + ' + r / 1000 + ' × |ref|', 18, C.teal, 'start', 600);
    svg += text(624, 307, 'Passed  ' + passes + ' / 5', 18, C.ink, 'end', 600);
    const note = a >= error ? 'Absolute tolerance alone covers this error, even at zero. Points on the boundary pass.'
      : r === 0 ? 'With zero relative tolerance, every reference has the same limit. This error exceeds it.'
      : 'The error fits the shaded region when |ref| reaches ' + (error - a) / r + '. At zero, the error must fit within atol alone.';
    return {svg, note};
  }
});

GPUFigures.add({
  id: 'c13-jit-crossover',
  title: 'How many K2 calls repay a one-time compile cost?',
  printCaption: 'For K2 at M = D = 4096 on B300, Triton saves 10.328 microseconds per call over Torch add plus RMSNorm. An assumed 500 ms setup cost pays off after 48,413 calls.',
  controls: [
    {label: 'Extra Triton setup', options: ['0 ms', '50 ms', '250 ms', '500 ms', '1 s', '2 s'], initial: 3},
    {label: 'Calls', min: 1, max: 200, initial: 100, suffix: 'k'}
  ],
  height: 304,
  render([setupIndex, calls], {line, rect, text, dot, C}) {
    const setup = [0, 50, 250, 500, 1000, 2000][setupIndex];
    // Chapter medians in µs per call, equal to ms per thousand calls.
    const torch = 34.077;
    const triton = 23.749;
    const crossover = setup / (torch - triton);
    const totalTorch = torch * calls;
    const totalTriton = setup + triton * calls;
    const x = n => 56 + 2.72 * n;
    const y = ms => 223 - 0.024 * ms;
    let svg = text(12, 17, 'Total time', 18, C.ink, 'start', 600);
    svg += dot(229, 17, 6, C.paper, C.ink, 2);
    svg += text(243, 17, 'Break-even', 17, C.ink, 'start');
    svg += text(619, 17, 'At ' + calls + 'k calls', 18, C.ink, 'end', 600);
    for (const s of [0, 2, 4, 6]) {
      svg += text(43, y(s * 1000), s + ' s', 16, C.muted, 'end');
      svg += line(x(0), y(s * 1000), x(200), y(s * 1000), C.rule);
    }
    for (const n of [0, 50, 100, 150, 200]) {
      svg += text(x(n), 243, n ? n + 'k' : '0', 16, C.muted);
    }
    svg += line(x(calls), 49, x(calls), y(0), C.muted, 1.5, '5 4');
    const series = [
      [torch, 0, totalTorch, C.blue, 'Torch add + RMSNorm', 12],
      [triton, setup, totalTriton, C.orange, 'Triton + setup', 358]
    ];
    for (const [slope, start, total, color, label, left] of series) {
      svg += line(x(0), y(start), x(200), y(start + 200 * slope), color, 3);
      svg += dot(x(calls), y(total), 5, color, C.paper, 1.5);
      svg += rect(left, 272, 15, 15, color, 'none', 2);
      svg += text(left + 23, 279, label + '   ' + (total / 1000).toFixed(3) + ' s', 18, color, 'start', 600);
    }
    svg += dot(x(crossover), y(torch * crossover), 6, C.paper, C.ink, 2);
    const saved = Math.abs(totalTorch - totalTriton).toFixed(1);
    const faster = totalTriton < totalTorch ? 'Triton' : 'Torch';
    const crossing = Math.floor(crossover * 1000) + 1;
    return {svg, note: 'Triton pulls ahead at call ' + crossing.toLocaleString('en-US') + '. ' + faster + ' saves ' + saved + ' ms here. The model adds assumed setup time to the B300 medians above.'};
  }
});

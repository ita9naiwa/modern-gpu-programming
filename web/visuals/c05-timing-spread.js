GPUFigures.add({
  id: 'c05-timing-spread',
  title: 'Does the timing change exceed the baseline noise?',
  printCaption: 'Across three sets of 20 timings, B has a 2% lower median than A. The change matches the baseline drift and falls within the 4% timing spread.',
  controls: [
    {label: 'B median change', min: -10, max: 5, initial: -2, suffix: '%'},
    {label: 'A repeat drift', min: -8, max: 8, initial: 2, suffix: '%'}
  ],
  height: 323,
  render([change, drift], {rect, text, dot, line, C}) {
    // A's twenty measurements in hundredths of a millisecond. Shift this
    // distribution uniformly so location and within-run spread stay separate.
    const samples = [100,101,99,102,100,104,100,99,101,100,103,100,101,99,100,105,100,102,100,101];
    samples.sort((a, b) => a - b);
    const median = samples[10], p90 = samples[18];
    const noise = Math.max(Math.abs(drift), p90 - median);
    const threshold = median - noise;
    const improved = change < -noise;
    const x = t => 70 + (t - 86) * 13;
    const ms = t => (t / 100).toFixed(2);

    let svg = text(16, 17, 'Time in ms  ·  20 samples per run', 18, C.ink, 'start', 600);
    svg += text(518, 17, 'Median', 17, C.blue, 'middle', 600);
    svg += text(600, 17, 'p90', 17, C.orange, 'middle', 600);
    for (let t = 88; t <= 112; t += 4) {
      svg += line(x(t), 36, x(t), 254, t === 100 ? C.muted : C.rule, 1, '4 4');
      svg += text(x(t), 267, ms(t), 15, C.muted);
    }
    [0, change, drift].forEach((delta, row) => {
      const bottom = 98 + 75 * row;
      const label = ['A', 'B', 'A′'][row];
      svg += text(29, bottom - 25, label, 21, C.ink, 'middle', 600);
      svg += line(70, bottom, 461, bottom);
      if (row === 1) {
        svg += rect(70, bottom - 65, x(threshold) - 70, 65, C.mint, 'none', 0);
        svg += line(x(threshold), bottom - 65, x(threshold), bottom, C.teal, 2);
      }
      const counts = new Map();
      for (const t of samples) {
        const count = counts.get(t) || 0;
        const ink = t === median ? C.blue : t === p90 ? C.orange : C.muted;
        svg += dot(x(t + delta), bottom - 5 - count * 7.8, 3.5, ink);
        counts.set(t, count + 1);
      }
      svg += text(518, bottom - 25, ms(median + delta), 19, C.blue, 'middle', 600);
      svg += text(600, bottom - 25, ms(p90 + delta), 19, C.orange, 'middle', 600);
    });
    svg += line(16, 284, 624, 284);
    svg += text(16, 305, 'Target B median < ' + ms(threshold) + ' ms', 18, C.teal, 'start', 600);
    const decision = improved ? 'Clears the threshold' : change > noise ? 'Slower by this rule' : 'Within noise';
    svg += text(624, 305, decision, 18, improved ? C.teal : C.orange, 'end', 600);
    const note = 'A’s 4% spread and ' + Math.abs(drift) +
      '% drift set a ' + noise + '% threshold. The shaded band shows B medians that clear this rule.';
    return {svg, note};
  }
});

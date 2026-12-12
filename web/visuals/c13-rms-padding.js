GPUFigures.add({
  id: 'c13-rms-padding',
  title: 'How does padding change an RMSNorm output?',
  printCaption: 'Six valid values have squared sum 91. Dividing by the padded width of eight inflates the first output from 0.2568 to 0.2965 with unit weights and zero epsilon.',
  controls: [
    {label: 'Row length D', min: 1, max: 8, initial: 6},
    {label: 'Eight-slot reduction', options: ['Correct', 'Divide by 8', 'Pad with 10'], initial: 1}
  ],
  height: 266,
  render([d, mode], {rect, line, text, C}) {
    const pad = mode === 2 ? 10 : 0;
    const divisor = mode === 1 ? 8 : d;
    const sum = d * (d + 1) * (2 * d + 1) / 6;
    const total = sum + (8 - d) * pad ** 2;
    const correct = Math.sqrt(d / sum);
    const actual = Math.sqrt(divisor / total);
    const ratio = actual / correct;
    const wrong = mode !== 0 && d < 8;
    const color = wrong ? C.orange : C.teal;
    let svg = text(12, 20, 'Row', 17, C.ink, 'start', 600);
    svg += text(12, 57, 'Squares', 17, C.ink, 'start', 600);
    for (let i = 0; i < 8; i++) {
      const x = 94 + 67 * i;
      const v = i < d ? i + 1 : pad;
      const ink = i < d ? C.blue : pad ? C.orange : C.muted;
      svg += rect(x, 4, 60, 74, i < d ? C.sky : pad ? C.sand : C.faint, C.rule);
      svg += text(x + 30, 20, v, 18, ink);
      svg += line(x + 7, 38, x + 53, 38, C.rule);
      svg += text(x + 30, 57, v * v, 19, ink, 'middle', 700);
    }
    svg += line(94, 88, 94 + 67 * d - 7, 88, C.blue, 3);
    svg += text(94, 106, d + ' valid', 16, C.blue, 'start', 600);
    if (d < 8) {
      svg += line(94 + 67 * d, 88, 623, 88, pad ? C.orange : C.muted, 3);
      svg += text(623, 106, (8 - d) + ' pad', 16, pad ? C.orange : C.muted, 'end', 600);
    }
    svg += text(14, 141, 'Mean square', 18, C.ink, 'start', 600);
    svg += text(620, 141, total + ' ÷ ' + divisor + ' = ' + (total / divisor).toFixed(3), 20, color, 'end', 700);
    // Compare the same element in both rows, taking w = 1 and epsilon = 0.
    const scale = 315 / Math.max(correct, actual);
    for (const [y, label, value, ink] of [[188, 'Reference', correct, C.blue], [233, 'This tile', actual, color]]) {
      svg += text(14, y, label, 18, ink, 'start', 600);
      svg += rect(130, y - 12, scale * value, 24, ink, 'none', 2);
      svg += text(610, y, 'y₀ = ' + value.toFixed(4), 19, ink, 'end', 700);
    }
    const result = !wrong ? 'All outputs match.' : 'Every output is ' + (100 * Math.abs(ratio - 1)).toFixed(1) + '% too ' + (ratio > 1 ? 'large.' : 'small.');
    const why = d === 8 ? 'The full tile hides both bugs.' : mode === 2 ? 'Padding adds ' + (total - sum) + ' to the sum of squares.' : 'Zero padding preserves the sum of squares.';
    return {svg, note: why + ' ' + result + ' This example uses unit weights and ε = 0.'};
  }
});

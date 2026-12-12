GPUFigures.add({
  id: 'c14-draft-prefix',
  title: 'How far does one speculative pass get?',
  printCaption: 'Four draft tokens at 80 percent conditional acceptance yield 3.36 emitted tokens on average. The target supplies one token even if the first proposal fails.',
  controls: [
    {label: 'Draft tokens', min: 1, max: 8, initial: 4},
    {label: 'Acceptance per token', min: 0, max: 100, initial: 80, suffix: '%'}
  ],
  height: 280,
  render([k, percent], {rect, line, text, C}) {
    const alpha = percent / 100;
    const pitch = 594 / (k + 1);
    const width = Math.min(96, pitch - 12);
    let expected = 0;
    let svg = text(23, 19, 'Chance of emitting at least this many tokens', 19, C.ink, 'start', 600);
    for (let j = 0; j <= k; j++) {
      // Emitting token j + 1 only requires accepting the first j proposals.
      const p = alpha ** j;
      expected += p;
      const x = 23 + (j + 0.5) * pitch;
      const color = j === 0 ? C.teal : C.blue;
      const chance = p === 0 ? '0%' : p < 0.01 ? '<1%' : Math.round(p * 100) + '%';
      svg += rect(x - width / 2, 78, width, 106, C.faint, C.rule, 2);
      if (p > 0) svg += rect(x - width / 2, 184 - p * 106, width, p * 106, color, 'none', 1);
      svg += text(x, 58, chance, 18, color, 'middle', 700);
      svg += text(x, 204, j + 1, 18, C.ink, 'middle', 600);
    }
    svg += line(23, 229, 617, 229, C.rule);
    svg += text(23, 253, 'Sum of probabilities', 18, C.muted, 'start', 600);
    svg += text(617, 253, expected.toFixed(2) + (percent ? ' tokens per pass' : ' token per pass'), 21, C.blue, 'end', 700);
    const note = percent === 100
      ? 'Every draft token survives. One extra target token brings the total to ' + (k + 1) + '.'
      : percent === 0
        ? 'The target replaces the first rejected proposal. The rest of the draft is discarded, so the pass emits exactly one token.'
        : 'The target supplies one token on rejection or after all proposals pass. Each extra position requires another accepted draft token.';
    return {svg, note};
  }
});

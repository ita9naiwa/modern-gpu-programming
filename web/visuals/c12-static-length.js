GPUFigures.add({
  id: 'c12-static-length',
  title: 'What if the new tensor has a different length?',
  printCaption: 'An executor compiled for three elements skips the final two entries of a five-element row. A dynamic bound covers all five.',
  controls: [
    {label: 'Length at compile time', min: 1, max: 8, initial: 3},
    {label: 'Length at call time', min: 1, max: 8, initial: 5}
  ],
  height: 252,
  render([compiled, actual], {rect, text, line, C}) {
    const count = Math.max(compiled, actual);
    const colors = [C.ink, C.blue, C.teal];
    const rows = ['Input', 'Static +10', 'Dynamic +10'];
    let svg = '';
    for (let r = 0; r < 3; r++) {
      const y = 31 + 61 * r;
      svg += text(130, y + 22, rows[r], 18, colors[r], 'end', 600);
      for (let i = 0; i < count; i++) {
        const x = 147 + i * 60;
        const valid = i < actual;
        const skipped = r === 1 && i >= compiled;
        const pastEnd = r === 1 && !valid;
        if (!valid && !pastEnd) continue;
        const fill = skipped ? C.sand : pastEnd ? C.rose : [C.faint, C.sky, C.mint][r];
        const ink = skipped ? C.orange : pastEnd ? C.red : colors[r];
        const value = skipped ? '—' : pastEnd ? '!' : i + 1 + (r ? 10 : 0);
        svg += rect(x, y, 54, 43, fill, r === 1 ? ink : C.rule);
        svg += text(x + 27, y + 22, value, 21, ink, 'middle', 700);
        if (!r) svg += text(x + 27, 15, 'i=' + i, 15, C.muted);
      }
    }
    const mismatch = compiled - actual;
    const countLabel = Math.abs(mismatch);
    const status = mismatch < 0 ? countLabel + ' skipped'
      : mismatch > 0 ? countLabel + ' past the end' : 'Both cover the row';
    const ink = mismatch < 0 ? C.orange : mismatch > 0 ? C.red : C.teal;
    svg += line(16, 211, 624, 211, C.rule);
    svg += text(19, 233, 'Static bound    i < ' + compiled, 18, C.blue, 'start', 600);
    svg += text(621, 233, status, 18, ink, 'end', 700);
    const note = mismatch > 0
      ? 'The static loop would index outside the new tensor (!). Reject this call or recompile. The dynamic loop reads the current length.'
      : mismatch < 0
        ? 'The original bound leaves the tail unwritten (—). Recompile for this length or mark the extent dynamic before compiling.'
        : 'The bounds agree. Change the call length to expose the assumption in the compiled loop.';
    return {svg, note};
  }
});

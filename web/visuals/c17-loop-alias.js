GPUFigures.add({
  id: 'c17-loop-alias',
  title: 'When can the compiler move a load outside the loop?',
  printCaption: 'A store back to the shared scale changes every subsequent read. Moving the load outside the loop would incorrectly repeat the first result of 3.',
  controls: [
    {label: 'Store pointer', options: ['Global', 'Generic → global', 'Generic → scale'], initial: 2},
    {label: 'Iterations', min: 1, max: 8, initial: 5}
  ],
  height: 299,
  render([mode, n], {rect, line, text, arrow, C}) {
    const aliases = mode === 2;
    const generic = mode !== 0;
    const x = i => 158 + (i + 0.5) * 460 / n;
    const w = Math.min(70, 460 / n - 8);
    let svg = text(18, 21, 'Shared scale starts at 2', 18, C.ink, 'start', 600);
    svg += text(622, 21, aliases ? 'scale ← scale + 1' : 'out ← scale + 1', 18, aliases ? C.orange : C.teal, 'end', 700, true);
    for (const [y, label] of [[61, 'Iteration'], [96, 'Scale read'], [170, 'Value stored'], [225, 'If hoisted']]) {
      svg += text(15, y, label, 18, C.ink, 'start', 600);
    }
    for (let i = 0; i < n; i++) {
      const mid = x(i);
      const value = aliases ? i + 2 : 2;
      const stale = value !== 2;
      svg += text(mid, 61, i + 1, 16, C.muted);
      svg += rect(mid - w / 2, 79, w, 34, C.sky, C.blue);
      svg += text(mid, 96, value, 18, C.blue, 'middle', 700);
      svg += arrow(mid, 116, mid, 148, C.muted);
      svg += rect(mid - w / 2, 152, w, 36, aliases ? C.sand : C.mint);
      svg += text(mid, 170, value + 1, 19, aliases ? C.orange : C.teal, 'middle', 700);
      if (aliases && i + 1 < n) {
        svg += arrow(mid + 8, 149, x(i + 1) - 8, 116, C.orange, 2);
      }
      svg += rect(mid - w / 2, 208, w, 34, stale ? C.rose : C.faint, stale ? C.red : C.rule);
      svg += text(mid, 225, 3, 18, stale ? C.red : C.muted, 'middle', 700);
    }
    svg += line(16, 258, 623, 258, C.rule);
    svg += text(16, 278, generic ? 'Store may alias shared memory' : 'Address spaces are disjoint', 18, generic ? C.orange : C.teal, 'start', 600);
    const loads = generic ? n : 1;
    svg += text(624, 278, loads + ' shared load' + (loads === 1 ? '' : 's'), 18, C.ink, 'end', 700);
    const note = aliases
      ? n > 1 ? 'The store changes the next scale read. Hoisting would reuse 2 and keep storing 3. The first incorrect store occurs on iteration 2.'
              : 'A single iteration hides the dependency. Add another iteration to see the store feed back into the next load.'
      : generic ? 'This run writes global memory. The compiler still has to allow for the generic pointer selecting the shared scale on another run.'
                : 'A global store cannot overwrite the shared scale. One load before the loop supplies every iteration in this example.';
    return {svg, note};
  }
});

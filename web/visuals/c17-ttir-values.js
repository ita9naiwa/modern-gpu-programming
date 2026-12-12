GPUFigures.add({
  id: 'c17-ttir-values',
  title: 'How do SSA values carry a four-element tile through TTIR?',
  printCaption: 'The load produces the four values 1, 2, 3 and 4. Multiplication creates a new value with doubled elements. Addition then yields 3, 5, 7 and 9.',
  controls: [
    {label: 'Follow the result of', options: ['Range', 'Pointers', 'Load', 'Multiply', 'Add'], initial: 3},
    {label: 'First input value', min: 0, max: 9, initial: 1}
  ],
  height: 332,
  render([step, first], {rect, line, text, arrow, C}) {
    // Compact TTIR notation: the pointer and arithmetic constants are splats.
    const rows = [
      ['%i', 'tt.make_range', i => i],
      ['%p', 'tt.addptr %base, %i', i => 'A+' + i],
      ['%x', 'tt.load %p', i => first + i],
      ['%a', 'arith.mulf %x, %two', i => 2 * (first + i)],
      ['%y', 'arith.addf %a, %one', i => 2 * (first + i) + 1]
    ];
    let svg = text(14, 19, 'TTIR operations, types omitted', 17, C.muted, 'start', 600);
    svg += text(488, 19, 'Four logical elements', 17, C.muted, 'middle', 600);
    rows.forEach(([name, op, value], r) => {
      const y = 58 + 53 * r;
      const active = r === step;
      const consumer = r === step + 1;
      const ink = active ? C.blue : consumer ? C.teal : C.ink;
      const fill = active ? C.sky : consumer ? C.mint : C.faint;
      svg += text(15, y, name + ' = ' + op, 17, ink, 'start', active || consumer ? 700 : 500, true);
      for (let i = 0; i < 4; i++) {
        const x = 351 + 69 * i;
        svg += rect(x, y - 17, 63, 34, fill, active ? C.blue : 'none');
        svg += text(x + 31.5, y, value(i), 18, ink, 'middle', 600, true);
        if (active && r < 4) svg += arrow(x + 31.5, y + 18, x + 31.5, y + 34, C.teal);
      }
    });
    svg += line(15, 296, 624, 296, C.rule);
    const flow = step < 4 ? rows[step][0] + ' feeds ' + rows[step + 1][0] : '%y holds the result';
    svg += text(15, 313, flow, 18, C.blue, 'start', 700);
    svg += text(624, 313, 'y = 2x + 1', 18, C.ink, 'end', 700);
    const note = [
      'The range supplies four element offsets. No lane or warp assignment is required at this stage.',
      'The same input pointer is paired with four offsets. A+1 denotes the next element in A. The load consumes the pointer tile.',
      'The load creates a new four-element value. Multiplication reads it and a tile filled with twos.',
      'The multiply defines %a without changing %x. The add uses %a and a tile filled with ones to produce %y.',
      'Each name is defined once. The original input values remain visible in %x even after the final add.'
    ][step];
    return {svg, note};
  }
});

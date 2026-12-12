GPUFigures.add({
  id: 'c17-bit-ownership',
  title: 'Which layout swaps move data across warps?',
  printCaption: 'Swapping the low register and lane bits moves element 1 from register 1 in lane 0 to register 0 in lane 1. The warp stays the same.',
  controls: [
    {label: 'Bit swap', options: ['None', 'r₀ ↔ r₁', 'r₀ ↔ l₀', 'l₀ ↔ w₀'], initial: 2},
    {label: 'Element in the 8 × 8 tile', min: 0, max: 63, initial: 1}
  ],
  height: 312,
  render([tier, element], {rect, arrow, line, text, C}) {
    const [a, b] = [[0, 0], [0, 1], [0, 3], [3, 5]][tier];
    const dest = i => i === a ? b : i === b ? a : i;
    const bit = i => (element >>> i) & 1;
    const x = i => 184 + 79 * i;
    const names = ['r₀', 'r₁', 'r₂', 'l₀', 'l₁', 'w₀'];
    const method = ['Identity', 'Register rename', 'Lane shuffle', 'Shared memory exchange'][tier];
    let svg = '';
    for (const [label, row, src] of [['Source', 60, true], ['Destination', 194, false]]) {
      const value = i => bit(src ? i : dest(i));
      const reg = value(0) + 2 * value(1) + 4 * value(2);
      const lane = value(3) + 2 * value(4);
      svg += text(12, row - 13, label, 18, C.ink, 'start', 700);
      svg += text(12, row + 14, 'R' + reg + '  L' + lane + '  W' + value(5), 17, C.muted, 'start', 600, true);
      for (let i = 0; i < 6; i++) {
        const source = src ? i : dest(i);
        const color = dest(source) === source ? C.muted : source === a ? C.blue : C.orange;
        svg += text(x(i), row + (src ? -41 : 41), names[i], 18, color, 'middle', 600);
        svg += rect(x(i) - 27, row - 21, 54, 42, color === C.muted ? C.faint : color, 'none', 3);
        svg += text(x(i), row, value(i), 21, color === C.muted ? C.ink : C.paper, 'middle', 700);
      }
    }
    // Draw the unmoved wires first and give the crossed wires a white underlay.
    for (const changed of [false, true]) {
      for (let i = 0; i < 6; i++) {
        if ((i !== dest(i)) !== changed) continue;
        if (changed) svg += line(x(i), 84, x(dest(i)), 170, C.paper, 8);
        svg += arrow(x(i), 84, x(dest(i)), 170, changed ? i === a ? C.blue : C.orange : C.rule, changed ? 3 : 2);
      }
    }
    svg += line(13, 260, 625, 260, C.rule);
    svg += text(14, 285, 'Tier ' + tier + '   ·   ' + method, 18, C.ink, 'start', 700);
    svg += text(624, 285, (tier ? 32 : 0) + ' of 64 slots change', 17, C.muted, 'end', 600);
    const note = !tier
      ? 'All six bits stay in place. The three register bits, two lane bits and one warp bit select the same slot.'
      : bit(a) === bit(b)
        ? 'The swapped bits match for this element, so it stays in place. The tier reflects the whole tile. Half the elements change slots.'
        : 'The two colored wires trade places. Read R, L and W as register, lane and warp. The low bit of each field appears first.';
    return {svg, note};
  }
});

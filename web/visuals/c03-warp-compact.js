GPUFigures.add({
  id: 'c03-warp-compact',
  title: 'How does one atomic reserve space for a whole warp?',
  printCaption: 'Lanes 1, 4, 5 and 9 pass the test. One atomic by lane 1 reserves slots 100 through 103, which the four lanes fill in rank order.',
  controls: [
    {label: 'Passing lanes', options: ['1, 4, 5, 9', '2–5', '0, 7, 15, 31', '31', 'None', 'Every fourth'], initial: 0},
    {label: 'Counter before', min: 0, max: 200, initial: 100}
  ],
  height: 284,
  render([preset, base], {rect, line, text, arrow, C}) {
    const lanes = [[1, 4, 5, 9], [2, 3, 4, 5], [0, 7, 15, 31], [31], [], [0, 4, 8, 12, 16, 20, 24, 28]][preset];
    // Addition keeps the mask unsigned even when bit 31 is set.
    const mask = lanes.reduce((sum, l) => sum + 2 ** l, 0);
    const n = lanes.length;
    const x = l => 25.5 + 19 * l;
    const dst = rank => 320 + (rank - (n - 1) / 2) * Math.min(116, 608 / Math.max(1, n));
    let svg = text(16, 18, 'Ballot  ·  0x' + mask.toString(16).padStart(8, '0'), 18, C.ink, 'start', 600, true);
    svg += text(624, 18, 'popc = ' + n, 18, C.ink, 'end', 600, true);
    for (let l = 0; l < 32; l++) {
      const pass = lanes.includes(l);
      const color = l === lanes[0] ? C.purple : C.blue;
      if (l % 4 === 0 || l === 31) svg += text(x(l), 52, l, 15, C.muted);
      svg += rect(x(l) - 8.5, 68, 17, 26, pass ? color : C.faint, pass ? color : C.rule, 2);
      svg += text(x(l), 81, pass ? 1 : 0, 15, pass ? C.paper : C.muted);
    }
    lanes.forEach((l, rank) => {
      const center = dst(rank);
      const color = rank === 0 ? C.purple : C.blue;
      svg += arrow(x(l), 98, center, 161, color, 2.3);
      svg += rect(center - 35, 166, 70, 34, color);
      svg += text(center, 183, 'L' + l, 17, C.paper, 'middle', 600);
      svg += text(center, 217, '[' + (base + rank) + ']', 17, C.ink, 'middle', 600, true);
    });
    if (!n) svg += text(320, 160, 'Empty mask  ·  skip the atomic', 21, C.muted);
    svg += line(16, 238, 624, 238);
    svg += text(16, 262, n ? 'Leader  ·  lane ' + lanes[0] : 'No leader', 18, C.purple, 'start', 600);
    svg += text(624, 262, 'Counter  ' + base + ' → ' + (base + n), 19, C.ink, 'end', 600);
    const rank = Math.min(n - 1, 2);
    const note = n ? 'Lane ' + lanes[rank] + ' has ' + rank + ' passing lanes below it. It writes output[' + (base + rank) +
      '] at base + rank. Other warps may reserve in any order.' : 'All lanes fail the test. No output slots are reserved, so the counter stays at ' + base + '.';
    return {svg, note};
  }
});

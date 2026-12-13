GPUFigures.add({
  id: 'c02-layout-collisions',
  title: 'Can size equal cosize even when two cells collide?',
  printCaption: 'Follow the arrows in pairs. Changing the row adds zero, so both rows of column 0 land at offset 0 and both rows of column 1 land at offset 3. The empty slots at 1 and 2 explain how four coordinates can occupy only two places in a span of four.',
  controls: [
    {label: 'Row stride', min: 0, max: 3, initial: 0},
    {label: 'Column stride', min: 0, max: 3, initial: 3}
  ],
  height: 264,
  render([dm, dn], {rect, line, text, arrow, C}) {
    const offsets = [0, dm, dn, dm + dn];
    const cosize = 1 + dm + dn;
    const hits = Array(cosize).fill(0);
    for (const k of offsets) hits[k]++;
    const unique = hits.filter(n => n > 0).length;
    const pitch = Math.min(145, 616 / cosize);
    const slotX = k => 320 + (k - (cosize - 1) / 2) * pitch;
    let svg = text(16, 18, 'Shape (2, 2)  ·  size = 4', 18, C.ink, 'start', 600);
    svg += text(624, 18, 'offset = ' + dm + ' × m + ' + dn + ' × n', 18, C.blue, 'end', 600);

    const taken = Array(cosize).fill(0);
    offsets.forEach((k, i) => {
      const x = 89 + i * 154;
      const coord = '(' + (i % 2) + ', ' + Math.floor(i / 2) + ')';
      const color = hits[k] > 1 ? C.orange : C.teal;
      svg += rect(x - 61, 45, 122, 36, C.sky, C.blue);
      svg += text(x, 63, coord, 18, C.blue, 'middle', 600, true);
      // Separate incoming arrowheads so aliases remain visible at stride zero.
      const spread = (taken[k]++ - (hits[k] - 1) / 2) * 22;
      svg += arrow(x, 84, slotX(k) + spread, 154, color, 2.5);
    });
    hits.forEach((count, k) => {
      const x = slotX(k);
      const color = count === 0 ? C.muted : count === 1 ? C.teal : C.orange;
      const fill = count === 0 ? C.faint : count === 1 ? C.mint : C.sand;
      svg += rect(x - pitch / 2 + 4, 158, pitch - 8, 35, fill, count ? color : C.rule);
      svg += text(x, 175, k, 19, color, 'middle', 600);
      svg += text(x, 209, count ? count + (count === 1 ? ' hit' : ' hits') : 'hole', 16, color);
    });
    svg += line(16, 228, 624, 228);
    const compact = unique === 4 && cosize === 4;
    svg += text(16, 247, 'cosize = ' + cosize, 18, C.ink, 'start', 600);
    svg += text(624, 247, compact ? 'Compact' : unique + ' distinct offset' + (unique === 1 ? '' : 's') + ' for 4 cells',
      18, compact ? C.teal : C.orange, 'end', 600);
    const note = compact ? 'Every offset from 0 to 3 is used once. Swap the strides to change the storage order while keeping the layout compact.'
      : 'The last offset is ' + (cosize - 1) + ', so cosize is ' + cosize + '. ' +
        (unique < 4 ? 'Multiple coordinates reach the same offset. Try strides (1, 2).' : 'All cells are distinct, but unused offsets leave holes.');
    return {svg, note};
  }
});

GPUFigures.add({
  id: 'c04-tma-fill',
  title: 'How many bytes reach the barrier on an edge tile?',
  printCaption: 'At M = 1000, TMA zero-fills 24 rows in the last A box. Counting only valid data underestimates the 32,768 B delivered to the barrier by 3,072 B.',
  controls: [
    {label: 'Matrix rows M', min: 897, max: 1024, initial: 1000},
    {label: 'Count for expect_tx', options: ['Valid data only', 'Full boxes'], initial: 0}
  ],
  height: 304,
  render([m, full], {rect, line, text, C}) {
    const rows = m - 7 * 128;
    const box = 128 * 64 * 2;
    const valid = rows * 64 * 2;
    const fill = box - valid;
    const expected = full ? box * 2 : valid + box;
    const deficit = 2 * box - expected;
    const bytes = n => n.toLocaleString('en-US') + ' B';
    let svg = text(16, 18, 'A  ·  last 128 × 64 BF16 box', 18, C.ink, 'start', 600);
    svg += text(355, 18, 'B  ·  full 128 × 64 BF16 box', 18, C.ink, 'start', 600);

    // Each two-pixel column represents one 128-byte row of the box.
    svg += rect(16, 49, 256, 56, C.sand, C.orange, 0);
    svg += rect(16, 49, 2 * rows, 56, C.blue, C.blue, 0);
    svg += rect(355, 49, 256, 56, C.blue, C.blue, 0);
    svg += text(313, 77, '+', 28, C.muted);
    svg += text(16, 128, rows + (rows === 1 ? ' data row' : ' data rows'), 17, C.blue, 'start', 600);
    svg += text(272, 128, (128 - rows) + (rows === 127 ? ' zero row' : ' zero rows'), 17, C.orange, 'end', 600);
    svg += text(483, 128, '128 data rows', 17, C.blue, 'middle', 600);

    svg += line(16, 155, 624, 155);
    const span = 314;
    const bar = (y, label, count, ink) => {
      svg += text(16, y, label, 17, C.ink, 'start', 600);
      svg += rect(151, y - 12, span, 24, deficit ? C.rose : C.faint, 'none', 2);
      svg += rect(151, y - 12, span * count / (2 * box), 24, ink, 'none', 2);
      svg += text(624, y, bytes(count), 19, ink, 'end', 600, true);
    };
    bar(186, 'Registered', expected, deficit ? C.red : C.teal);
    bar(226, 'Delivered', 2 * box, C.teal);
    svg += text(320, 278, deficit ? 'Short by ' + bytes(deficit) + '  ·  invalid byte count'
      : 'Counts match  ·  ' + bytes(fill) + ' of zero fill included', 19, deficit ? C.red : C.teal, 'middle', 600);
    const note = 'TMA writes ' + bytes(valid) + ' of A data plus ' + bytes(fill) + ' of zeros. ' +
      (deficit ? 'The phase may fail to complete. Register both full boxes.' : 'A and B each contribute 16,384 B to the barrier.');
    return {svg, note};
  }
});

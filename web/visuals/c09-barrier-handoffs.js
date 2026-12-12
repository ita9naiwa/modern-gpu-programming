GPUFigures.add({
  id: 'c09-barrier-handoffs',
  title: 'Which barrier lets a buffer change hands?',
  printCaption: 'Each of four K tiles needs one mma2tma release before its input stage can be reused. The TMEM accumulator remains live across all four tiles.',
  controls: [
    {label: 'Signal', options: ['tma2mma', 'mma2tma', 'mma2ld', 'ld2mma'], initial: 1},
    {label: 'K tiles per output', min: 1, max: 6, initial: 4}
  ],
  height: 301,
  render([signal, count], {rect, line, arrow, text, C}) {
    const names = ['tma2mma', 'mma2tma', 'mma2ld', 'ld2mma'];
    const smem = signal < 2;
    const color = smem ? C.blue : C.teal;
    const fill = smem ? C.sky : C.mint;
    const boxes = [[16, 'TMA'], [265, 'MMA'], [514, 'Epilogue']];
    let svg = '';
    boxes.forEach(([x, label], i) => {
      const involved = smem ? i < 2 : i > 0;
      svg += rect(x, 34, 110, 81, involved ? fill : C.faint, involved ? color : C.rule, 8, 1.5);
      svg += text(x + 55, 74, label, 20, involved ? color : C.muted, 'middle', 650);
    });
    for (let i = 0; i < 4; i++) {
      const from = i < 2 ? 130 : 379, to = from + 131;
      const forward = i % 2 === 0, y = forward ? 48 : 101;
      const stroke = i === signal ? color : C.muted;
      if (i === signal) svg += rect(from + 4, forward ? 6 : 111, 123, 31, fill);
      svg += arrow(forward ? from : to, y, forward ? to : from, y, stroke, i === signal ? 4 : 1.5);
      svg += text(from + 65, forward ? 22 : 127, names[i], 17, stroke, 'middle', i === signal ? 700 : 500, true);
    }
    svg += line(18, 153, 622, 153, C.rule);
    const states = ['A/B ready', 'A/B reusable', 'Output ready', 'TMEM reusable'];
    svg += text(18, 179, states[signal], 20, color, 'start', 700);
    svg += text(621, 179, smem ? 'Once per K tile' : 'Once per output tile', 18, color, 'end', 600);
    const left = 131, width = 490;
    svg += text(16, 219, 'SMEM', 17, smem ? color : C.muted, 'start', 650);
    svg += text(16, 268, 'TMEM', 17, smem ? C.muted : color, 'start', 650);
    for (let i = 0; i < count; i++) {
      const w = width / count;
      svg += rect(left + i * w, 199, w - 4, 40, smem ? fill : C.faint, smem ? color : C.rule, 5);
      svg += text(left + (i + 0.5) * w - 2, 219, 'K' + i, 18, smem ? color : C.muted, 'middle', 600);
    }
    svg += rect(left, 248, width - 4, 40, smem ? C.faint : fill, smem ? C.rule : color, 5);
    svg += text(left + width / 2 - 2, 268, 'One accumulator across ' + count + (count === 1 ? ' K tile' : ' K tiles'), 18, smem ? C.muted : color, 'middle', 600);
    const note = [
      'The MMA issuer waits for all expected TMA bytes in this stage. A and B together complete one full phase per K tile.',
      'After the MMA finishes using the inputs, its commit releases that SMEM stage. The output still has a separate completion signal.',
      'After the final K tile, a commit signals the epilogue that the accumulated result can be read from TMEM.',
      'In this example all 128 epilogue threads signal after reading TMEM. One completed phase lets the next output reuse the accumulator.'
    ][signal];
    return {svg, note};
  }
});

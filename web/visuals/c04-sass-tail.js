GPUFigures.add({
  id: 'c04-sass-tail',
  title: 'Which lanes reach the load after @P0 EXIT?',
  printCaption: 'For n = 1000, the last warp in CTA 3 starts at index 992. Lane 7 loads element 999 at byte offset 3996 while lanes 8 through 31 exit.',
  steps: ['Index', 'Predicate', 'Exit', 'Load'],
  printStep: 3,
  controls: [
    {label: 'Length n', min: 992, max: 1024, initial: 1000},
    {label: 'Lane', min: 0, max: 31, initial: 7}
  ],
  height: 322,
  render([n, lane], {rect, text, line, arrow, C}, step = 0) {
    // Follow the vec_add.cu companion listing for CTA 3, warp 7.
    const tid = 224 + lane;
    const index = 3 * 256 + tid;
    const exit = index >= n;
    const count = n - 992;
    const x = l => 25.5 + l * 19;
    let svg = text(16, 17, 'CTA 3  ·  warp 7  ·  i = 992 + lane', 18, C.ink, 'start', 600);
    svg += text(624, 17, 'Load ' + count + '  ·  Exit ' + (32 - count), 18, C.ink, 'end', 600);
    for (let l = 0; l < 32; l++) {
      const color = l < count ? C.blue : C.orange;
      if (l % 4 === 0 || l === 31) svg += text(x(l), 50, l, 15, C.muted);
      svg += rect(x(l) - 8.5, 66, 17, 22, color, 'none', 2);
    }
    svg += arrow(x(lane), 109, x(lane), 91, C.ink, 2.5);
    const instructions = [
      ['IMAD', 'R9 = 256 × 3 + ' + tid + ' = ' + index],
      ['ISETP.GE.AND', 'P0 = (' + index + ' ≥ ' + n + ') = ' + (exit ? 'true' : 'false')],
      ['@P0 EXIT', exit ? 'Lane ' + lane + ' exits' : 'Lane ' + lane + ' continues'],
      ['IMAD.WIDE', exit ? 'Skipped' : 'R2.64 = base + ' + (4 * index) + ' B'],
      ['LDG.E', exit ? 'Skipped' : 'Read 4 B from A[' + index + ']']
    ];
    instructions.forEach(([op, result], j) => {
      const y = 134 + j * 39;
      const active = Math.min(j, 3) === step;
      const skipped = j >= 3 && exit;
      const ink = skipped ? C.muted : exit && j >= 1 ? C.orange : C.blue;
      if (active) svg += rect(16, y - 18, 608, 36, exit && j >= 1 ? C.sand : C.sky);
      svg += text(30, y, op, 17, ink, 'start', 600, true);
      svg += text(222, y, result, 17, skipped ? C.muted : C.ink, 'start', active ? 600 : 500, true);
    });
    svg += line(203, 116, 203, 308);
    const notes = [
      'Thread ' + tid + ' in CTA 3 gets global index ' + index + '. The final warp of the CTA covers indices 992 through 1023.',
      'The compare sets P0 for indices at least n. The orange lanes have P0 set.',
      exit ? 'Lane ' + lane + ' exits before either address calculation or memory access.' :
        'The predicate is false for lane ' + lane + '. The exit instruction leaves it active.',
      exit ? 'The selected lane performs no load. Only indices below ' + n + ' can reach LDG.E.' :
        'IMAD.WIDE multiplies the index by 4 B per float and adds the 64-bit base. LDG.E then reads one float.'
    ];
    return {svg, note: notes[step]};
  }
});

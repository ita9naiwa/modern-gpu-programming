GPUFigures.add({
  id: 'c08-stage-budget',
  title: 'Can the pipeline hide latency and still fit in SMEM?',
  printCaption: 'Four 48 KiB stages, a 32 KiB epilogue and 64 bytes of barriers leave 3008 bytes free. The timing model needs a fifth stage to hide latency.',
  controls: [
    {label: 'BF16 tile depth', options: ['K = 32', 'K = 64'], initial: 1},
    {label: 'Stages', min: 1, max: 8, initial: 4}
  ],
  height: 343,
  render([depth, stages], {rect, line, dot, text, C}) {
    const bk = depth ? 64 : 32;
    const cap = 227 * 1024, epilogue = 32 * 1024, barriers = 2 * 8;
    const perStage = (128 + 256) * bk * 2;
    const usage = s => epilogue + s * (perStage + barriers);
    const slack = cap - usage(stages);
    const required = Math.ceil((8 + 2) / 2);
    const limit = Math.floor((cap - epilogue) / (perStage + barriers));
    const baseline = 224, py = bytes => baseline - bytes / 1024 * 0.39;
    let svg = text(320, 17, '128 × 256 BF16  ·  ' + (perStage / 1024) + ' KiB per stage  ·  limit ' + limit + ' stages', 19, C.ink, 'middle', 650);
    for (const [x, color, label] of [[76, C.blue, 'Fits, stalls'], [246, C.teal, 'Fits, hides latency'], [482, C.red, 'Over budget']]) {
      svg += dot(x, 47, 6, color) + text(x + 13, 47, label, 16, color, 'start', 600);
    }
    // A bar includes both 8-byte barriers, in addition to the A/B tile payload.
    const x = s => 115 + 65 * (s - 1);
    for (let s = 1; s <= 8; s++) {
      const y = py(usage(s)), center = x(s);
      const color = s > limit ? C.red : s >= required ? C.teal : C.blue;
      const pale = s > limit ? C.rose : s >= required ? C.mint : C.sky;
      svg += rect(center - 22, y, 44, baseline - y, s === stages ? color : pale, color, 2, 1.5);
      if (s === stages) svg += rect(center - 20, 230, 40, 25, color);
      svg += text(center, 242, s, 17, s === stages ? C.paper : C.muted, 'middle', 650);
    }
    svg += line(78, baseline, 612, baseline, C.muted);
    svg += line(78, py(cap), 612, py(cap), C.ink, 1.7, '5 4');
    svg += text(67, py(cap) - 10, '227', 17, C.ink, 'end', 650);
    svg += text(67, py(cap) + 10, 'KiB', 16, C.muted, 'end');
    svg += text(67, 242, 'Stages', 16, C.muted, 'end');
    svg += text(320, 278, (perStage * stages / 1024) + ' KiB tiles + 32 KiB epilogue + ' + (stages * barriers) + ' B barriers', 18, C.ink, 'middle', 600);
    const status = slack < 0 ? ' B over budget' : ' B free';
    svg += text(320, 316, Math.abs(slack) + status + '  ·  timing target ≥ ' + required + ' stages', 20, slack < 0 ? C.red : stages < required ? C.blue : C.teal, 'middle', 650);
    const note = 'Holding load and MMA times at 8 and 2 units gives a target of 5 stages. ' +
      (limit < required ? 'This tile can only fit 4. A smaller K tile frees space.' : 'All 8 depths fit. The model hides latency at depths 5 through 8.');
    return {svg, note};
  }
});

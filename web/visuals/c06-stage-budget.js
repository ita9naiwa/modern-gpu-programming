GPUFigures.add({
  id: 'c06-stage-budget',
  title: 'How many ldmatrix stages fit after padding?',
  printCaption: 'Padding each FP16 row by eight values puts the eight reads in separate bank groups. A 227 KiB budget fits six 36 KiB stages.',
  controls: [
    {label: 'Padding per FP16 row', options: ['0', '1', '2', '8', '16', '24'], initial: 3},
    {label: 'Stages requested', min: 1, max: 8, initial: 7}
  ],
  height: 353,
  render([padding, stages], {rect, text, line, C}) {
    const pad = [0, 1, 2, 8, 16, 24][padding];
    const pitch = 2 * (64 + pad);
    const aligned = pitch % 16 === 0;
    const stageKiB = 2 * 128 * pitch / 1024;
    const limit = 227;
    const maxStages = Math.floor(limit / stageKiB);
    const used = stages * stageKiB;
    const banks = Array(8).fill(0);
    let svg = text(16, 18, 'Pitch ' + pitch + ' B  ·  one 16 B chunk per row', 18, C.ink, 'start', 600);
    svg += text(18, 51, 'Row', 16, C.muted, 'start');
    svg += text(132, 51, 'Byte', 16, C.muted, 'end');
    const cell = 57;
    for (let b = 0; b < 8; b++) {
      svg += text(195 + b * cell, 51, 4 * b + '–' + (4 * b + 3), 15, C.muted);
    }
    for (let r = 0; r < 8; r++) {
      const y = 77 + 21 * r;
      const addr = r * pitch;
      const offset = addr % 16;
      svg += text(34, y, r, 16, C.muted);
      svg += text(132, y, addr, 16, offset ? C.red : C.ink, 'end', 500, true);
      if (offset) {
        svg += rect(168, y - 9, 453, 18, C.rose, 'none', 2);
        svg += text(394, y, offset + ' B past a 16 B boundary', 15, C.red, 'middle', 600);
        continue;
      }
      const group = (addr / 16) % 8;
      banks[group]++;
      for (let b = 0; b < 8; b++) {
        svg += rect(168 + b * cell, y - 9, cell - 3, 18, b === group ? C.blue : C.faint, 'none', 2);
      }
    }
    const degree = Math.max(...banks);
    const state = aligned ? degree + (degree === 1 ? ' wavefront' : ' wavefronts') : 'Invalid alignment';
    svg += text(624, 18, state, 18, !aligned ? C.red : degree === 1 ? C.teal : C.orange, 'end', 600);

    const scale = 608 / Math.max(limit, used);
    svg += line(16, 246, 624, 246);
    svg += text(16, 266, 'Two 128 × 64 tiles  ·  ' + stageKiB + ' KiB per stage', 17, C.ink, 'start', 600);
    svg += text(624, 266, '227 KiB budget', 17, C.muted, 'end');
    svg += rect(16, 287, 608, 24, C.faint, C.rule, 1);
    for (let k = 0; k < stages; k++) {
      const width = stageKiB * scale;
      const color = k < maxStages ? C.teal : C.red;
      svg += rect(16 + k * width, 287, width - 2, 24, color, 'none', 2);
      svg += text(16 + (k + 0.5) * width, 299, k + 1, 16, C.paper, 'middle', 600);
    }
    const boundary = 16 + limit * scale;
    svg += line(boundary, 280, boundary, 317, C.ink, 2);
    svg += text(16, 334, used + ' KiB requested', 17, used > limit ? C.red : C.teal, 'start', 600);
    svg += text(624, 334, 'Space for ' + maxStages + ' stages', 17, C.ink, 'end', 600);
    const note = aligned ? 'Blue cells mark groups of four banks. The busiest group handles ' + degree +
      (degree === 1 ? ' row.' : ' rows.') + ' The budget counts only A and B storage.'
      : 'Row 1 starts at byte ' + pitch + ', which violates 16 B alignment. The memory budget alone cannot make this layout valid.';
    return {svg, note};
  }
});

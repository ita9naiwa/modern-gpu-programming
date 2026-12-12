GPUFigures.add({
  id: 'c13-helion-smem',
  title: 'How many Helion stages fit in shared memory?',
  printCaption: 'For a 256 by 256 BF16 output tile and K chunks of 32, each A and B pair uses 32 KiB. Five stages reserve 160 KiB before barriers and alignment.',
  controls: [
    {label: 'K per stage', options: ['16', '32', '64'], initial: 1},
    {label: 'Buffered stages', min: 1, max: 8, initial: 5}
  ],
  height: 284,
  render([index, stages], {rect, line, text, C}) {
    const k = [16, 32, 64][index];
    const operand = 256 * k * 2 / 1024;
    const stage = 2 * operand;
    const total = stages * stage;
    const cap = 228;
    const spare = cap - total;
    let svg = text(19, 18, 'A   256 × ' + k + '   ·   ' + operand + ' KiB', 18, C.blue, 'start', 700);
    svg += text(621, 18, 'B   ' + k + ' × 256   ·   ' + operand + ' KiB', 18, C.teal, 'end', 700);
    // One pair of operand buffers per stage. Width is proportional to bytes.
    const scale = 600 / Math.max(total, cap);
    const w = stage * scale;
    const limit = 20 + cap * scale;
    svg += rect(20, 78, cap * scale, 85, C.faint, C.rule, 0);
    for (let i = 0; i < stages; i++) {
      const x = 20 + i * w;
      svg += text(x + w / 2, 57, 'S' + i, 17, C.ink, 'middle', 600);
      svg += rect(x + 1, 78, w - 2, 42, C.sky, C.blue, 0);
      svg += rect(x + 1, 122, w - 2, 41, C.mint, C.teal, 0);
      svg += text(x + w / 2, 99, 'A', 17, C.blue, 'middle', 700);
      svg += text(x + w / 2, 142, 'B', 17, C.teal, 'middle', 700);
    }
    const ink = spare < 0 ? C.red : C.ink;
    // The capacity marker sits below the buffers, even when a stage straddles it.
    svg += line(20, 172, limit, 172, C.muted, 2);
    if (spare < 0) svg += line(limit, 172, 620, 172, C.red, 5);
    svg += line(limit, 166, limit, 183, ink, 2);
    svg += text(limit, 198, '228 KiB per SM', 17, ink, 'end', 600);
    svg += line(20, 220, 620, 220, C.rule);
    svg += text(20, 251, stages + ' × ' + stage + ' KiB = ' + total + ' KiB', 20, C.ink, 'start', 700);
    svg += text(620, 251, Math.abs(spare) + ' KiB ' + (spare < 0 ? 'over capacity' : 'left'), 20, spare < 0 ? C.red : C.teal, 'end', 700);
    const maximum = Math.floor(cap / stage);
    return {svg, note: 'At K = ' + k + ', at most ' + maximum + ' stage pairs fit before overhead. The tuned kernel uses five pairs at K = 32. Other settings are estimates.'};
  }
});

GPUFigures.add({
  id: 'c01-rmsnorm-passes',
  title: 'Which RMSNorm memory passes disappear with fusion?',
  printCaption: 'Eager RMSNorm on a 4096 by 8192 BF16 tensor makes four full reads and three full writes. At 8 TB/s those 448 MiB take about 58.7 microseconds.',
  controls: [
    {label: 'Execution', options: ['Eager', 'Two kernels', 'Fused'], initial: 0},
    {label: 'Hidden size', options: ['4096', '8192', '16384'], initial: 1}
  ],
  height: 244,
  render([mode, width], {rect, line, text, arrow, C}) {
    // Each pair records one full read, plus a full write when present.
    const steps = [
      [['Square', 'x', 't'], ['Row scale', 't'], ['Scale x', 'x', 'u'], ['Weight', 'u', 'y']],
      [['Compute row scale', 'x'], ['Scale and weight', 'x', 'y']],
      [['Keep x on chip through reduction and scaling', 'x', 'y']]
    ][mode];
    const cols = [4096, 8192, 16384][width];
    const bytes = 4096 * cols * 2;
    const reads = steps.length;
    const writes = steps.filter(s => s[2]).length;
    const passes = reads + writes;
    const stepWidth = 616 / steps.length;
    let svg = text(16, 19, 'HBM  ·  4096 × ' + cols + ' BF16', 18, C.ink, 'start', 600);
    svg += arrow(409, 9, 409, 29, C.blue, 2.5);
    svg += text(423, 19, 'Read', 17, C.blue, 'start', 600);
    svg += arrow(523, 29, 523, 9, C.teal, 2.5);
    svg += text(537, 19, 'Write', 17, C.teal, 'start', 600);

    steps.forEach(([name, input, output], j) => {
      const center = 12 + (j + 0.5) * stepWidth;
      const spacing = output ? Math.min(stepWidth * 0.235, 110) : 0;
      for (const [tensor, x, write] of [[input, center - spacing, false], [output, center + spacing, true]]) {
        if (!tensor) continue;
        const ink = write ? C.teal : C.blue;
        svg += rect(x - 30, 47, 60, 36, write ? C.mint : C.sky, ink);
        svg += text(x, 65, tensor, 21, ink, 'middle', 600, true);
        svg += arrow(x, write ? 132 : 86, x, write ? 86 : 132, ink, 3);
      }
      svg += rect(16 + j * stepWidth, 137, stepWidth - 8, 45, C.faint, C.rule);
      svg += text(center, 159, name, 18, C.ink, 'middle', 600);
    });

    const mib = bytes / 2 ** 20;
    svg += line(16, 199, 624, 199);
    svg += text(16, 222, passes + ' × ' + mib + ' MiB = ' + passes * mib + ' MiB', 20, C.ink, 'start', 600);
    svg += text(624, 222, (passes * bytes / 8e6).toFixed(1) + ' µs at 8 TB/s', 20, C.blue, 'end', 600);
    const note = reads + ' full read' + (reads > 1 ? 's' : '') + ' and ' + writes + ' full write' + (writes > 1 ? 's' : '') +
      '. This traffic estimate omits row statistics, weights, caching and launch costs.';
    return {svg, note};
  }
});

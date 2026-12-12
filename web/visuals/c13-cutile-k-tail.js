GPUFigures.add({
  id: 'c13-cutile-k-tail',
  title: 'What does cuTile load when K ends inside a tile?',
  printCaption: 'At K = 4000, the last step uses 32 columns of A and 32 rows of B. Zero padding supplies the other 32 positions on each side of the product.',
  controls: [
    {label: 'Reduction length K', min: 3969, max: 4096, initial: 4000},
    {label: 'K step', options: ['Previous', 'Last'], initial: 1}
  ],
  height: 289,
  render([k, last], {rect, line, arrow, text, C}) {
    const steps = Math.ceil(k / 64);
    const step = steps - 2 + last;
    const start = step * 64;
    const valid = Math.min(k - start, 64);
    const zeros = 64 - valid;
    // Scale the 128 x 64, 64 x 256 and 128 x 256 shapes equally.
    const unit = 0.875;
    let svg = text(19, 20, 'K tile ' + (step + 1) + ' of ' + steps + '   (k = ' + step + ')', 19, C.ink, 'start', 700);
    svg += text(620, 20, 'K window [' + start + ', ' + (start + 64) + ')', 18, C.muted, 'end', 600);
    svg += rect(26, 64, 56, 112, C.sand, C.orange, 0);
    svg += rect(26, 64, valid * unit, 112, C.sky, C.blue, 0);
    svg += text(101, 120, '×', 24, C.ink, 'middle', 600);
    svg += rect(122, 92, 224, 56, C.sand, C.orange, 0);
    svg += rect(122, 92, 224, valid * unit, C.sky, C.blue, 0);
    svg += arrow(359, 120, 381, 120, C.ink);
    svg += rect(394, 64, 224, 112, C.mint, C.teal, 0);
    svg += text(506, 119, 'Accumulate', 18, C.teal, 'middle', 700);
    for (const [cx, name, dims] of [[54, 'A', '128 × 64'], [234, 'B', '64 × 256'], [506, 'C', '128 × 256']]) {
      svg += text(cx, 193, name, 19, C.ink, 'middle', 700);
      svg += text(cx, 216, dims, 17, C.muted);
    }
    svg += line(19, 238, 620, 238, C.rule);
    svg += rect(20, 254, 18, 18, C.sky, C.blue, 2);
    svg += text(49, 263, valid + ' valid K positions', 18, C.blue, 'start', 600);
    svg += rect(358, 254, 18, 18, C.sand, C.orange, 2);
    svg += text(387, 263, zeros + ' zero-filled', 18, C.orange, 'start', 600);
    const note = zeros
      ? 'The blue columns of A pair with the blue rows of B. The padded products add zero. The 128 × 256 accumulator keeps its shape.'
      : last ? 'K is divisible by 64. The last pair of tiles is full and all 64 products contribute to each output element.'
             : 'The step before the last uses 64 real K positions. Only the last step can need padding.';
    return {svg, note};
  }
});

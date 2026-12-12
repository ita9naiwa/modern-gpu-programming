GPUFigures.add({
  id: 'c14-kv-heads',
  title: 'How many requests fit when query heads share KV?',
  printCaption: 'With eight KV heads and 8,192 tokens per request, an 80-layer model needs 2.5 GiB per BF16 cache. A 200 GiB budget fits 80 BF16 or 160 FP8 caches.',
  controls: [
    {label: 'KV heads', options: ['1', '4', '8', '16', '32', '64'], initial: 2},
    {label: 'Tokens per request', options: ['2,048', '4,096', '8,192', '16,384', '32,768', '65,536'], initial: 2}
  ],
  height: 294,
  render([index, length], {dot, line, text, C}) {
    const heads = [1, 4, 8, 16, 32, 64][index];
    const tokens = 2048 * 2 ** length;
    const group = 64 / heads;
    const elements = 2 * heads * 128 * 80 * tokens;
    const budget = 200 * 2 ** 30;
    let svg = text(23, 19, '64 query heads', 18, C.ink, 'start', 700);
    svg += text(614, 19, group + ' per KV head', 18, C.muted, 'end', 600);
    for (let h = 0; h < heads; h++) {
      const mid = 32 + 9 * (h + 0.5) * group;
      const color = h % 2 ? C.teal : C.blue;
      for (let j = 0; j < group; j++) {
        const x = 32 + 9 * (h * group + j + 0.5);
        svg += line(x, 47, mid, 107, color, 1.2);
        svg += dot(x, 47, 3.3, color);
      }
      svg += dot(mid, 107, group === 1 ? 3.6 : 6, color);
    }
    const kind = heads === 1 ? 'MQA' : heads === 64 ? 'MHA' : 'GQA';
    svg += text(23, 133, kind + '   ·   ' + heads + ' KV head' + (heads === 1 ? '' : 's'), 18, C.blue, 'start', 700);
    svg += text(614, 133, '80 layers   ×   head dim 128', 17, C.muted, 'end');
    svg += line(23, 155, 617, 155, C.rule);
    for (const [x, label] of [[24, 'KV type'], [238, 'Per token'], [417, 'Per request'], [615, 'Fit in 200 GiB']]) {
      svg += text(x, 179, label, 17, C.muted, x === 24 ? 'start' : 'end', 600);
    }
    for (const [bytes, y, color] of [[2, 217, C.blue], [1, 261, C.teal]]) {
      const size = elements * bytes;
      const unit = size < 2 ** 30 ? ' MiB' : ' GiB';
      const amount = size < 2 ** 30 ? size / 2 ** 20 : size / 2 ** 30;
      svg += text(24, y, bytes === 2 ? 'BF16' : 'FP8', 20, color, 'start', 700);
      svg += text(238, y, size / tokens / 1024 + ' KiB', 19, color, 'end', 600);
      svg += text(417, y, amount + unit, 19, color, 'end', 600);
      svg += text(615, y, Math.floor(budget / size).toLocaleString('en-US'), 23, color, 'end', 700);
    }
    return {svg, note: 'Each KV head stores one key and one value per layer per token. This 200 GiB cache budget excludes weights, page padding and scale metadata.'};
  }
});

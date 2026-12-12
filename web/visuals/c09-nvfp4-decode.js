GPUFigures.add({
  id: 'c09-nvfp4-decode',
  title: 'How does one NVFP4 code become a real value?',
  printCaption: 'The FP4 code 0111 represents 6. A stored scale of 80 and a tensor encoding scale of 64 stretch each FP4 unit by 1.25, reconstructing 7.5.',
  controls: [
    {label: 'Four-bit code (decimal)', min: 0, max: 15, initial: 7},
    {label: 'Stored block scale', options: ['32', '64', '80', '96', '128', '448'], initial: 2}
  ],
  height: 335,
  render([code, option], {rect, text, dot, line, C}) {
    const sign = code >> 3, exponent = (code >> 1) & 3, fraction = code & 1;
    const magnitude = exponent === 0 ? fraction / 2 : (1 + fraction / 2) * 2 ** (exponent - 1);
    const q = sign ? -magnitude : magnitude;
    const stored = [32, 64, 80, 96, 128, 448][option];
    const encoder = 6 * 448 / 42, scale = stored / encoder;
    const fmt = x => Object.is(x, -0) ? '−0' : String(x).replace('-', '−');
    let svg = text(155, 18, 'E2M1 element', 19, C.ink, 'middle', 650);
    svg += text(470, 18, 'Scale shared by 16 values', 19, C.ink, 'middle', 650);
    for (let i = 0; i < 4; i++) {
      const left = 38 + i * 60;
      const color = i === 0 ? C.purple : i < 3 ? C.blue : C.teal;
      svg += rect(left, 40, 54, 45, color);
      svg += text(left + 27, 62, (code >> (3 - i)) & 1, 24, C.paper, 'middle', 650, true);
    }
    svg += text(65, 104, 'Sign', 16, C.purple, 'middle', 600);
    svg += text(155, 104, 'Exponent', 16, C.blue, 'middle', 600);
    svg += text(245, 104, 'Mantissa', 16, C.teal, 'middle', 600);
    svg += text(155, 143, 'q = ' + fmt(q), 23, C.ink, 'middle', 650);
    svg += line(308, 7, 308, 162, C.rule);
    svg += text(470, 56, 'Tensor max = 42', 18, C.muted);
    svg += text(470, 89, 'Encoding scale = 2688 / 42 = 64', 18, C.ink);
    svg += text(470, 143, stored + ' / 64 = ' + scale, 23, C.teal, 'middle', 650);
    svg += rect(16, 174, 608, 49, C.mint);
    svg += text(320, 199, 'Decoded = ' + fmt(q) + ' × ' + scale + ' = ' + fmt(q * scale), 22, C.teal, 'middle', 700);
    svg += text(320, 249, 'Representable values in this block', 17, C.muted, 'middle', 600);
    svg += line(44, 280, 596, 280, C.rule, 2);
    for (const level of [-6, -4, -3, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3, 4, 6]) {
      const x = 320 + 46 * level, selected = level === q;
      svg += dot(x, 280, selected ? 9 : 5, selected ? C.teal : C.paper, selected ? C.teal : C.muted, 2);
      if (level % 2 === 0) svg += text(x, 310, fmt(level * scale), 17, C.muted);
    }
    const note = exponent === 0
      ? 'Exponent 00 has no implicit leading one. The magnitude is the mantissa bit times 0.5, before applying the block and tensor scales.'
      : 'Exponent ' + exponent + ' has bias 1. The magnitude is (1 + ' + fraction + '/2) × 2^(' + (exponent - 1) + ') = ' + magnitude + '. The block scale moves the entire grid together.';
    return {svg, note};
  }
});

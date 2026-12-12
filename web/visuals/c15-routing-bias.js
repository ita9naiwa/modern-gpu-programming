GPUFigures.add({
  id: 'c15-routing-bias',
  title: 'Can a winning expert receive zero weight?',
  printCaption: 'Group 0 wins with a top-two score of 1.0586. Experts 2 and 3 split the weight of 2.5 according to their raw affinities, yielding 1.6486 and 0.8514.',
  controls: [
    {label: 'E2 bias', options: ['−0.40', '−0.20', '0', '+0.20'], initial: 1},
    {label: 'E4 / E5 bias', options: ['0 / 0', '0.30 / 0.25', '0.55 / 0.50', '0.60 / 0.55', '0.90 / 0.85'], initial: 0}
  ],
  height: 338,
  render([level, boost], {rect, dot, line, text, C}) {
    const logits = [-1.5, 0, 1, -0.5, -105, -108, -2, -3];
    const affinity = logits.map(x => Math.fround(1 / (1 + Math.exp(-x))));
    const [b4, b5] = [[0, 0], [.3, .25], [.55, .5], [.6, .55], [.9, .85]][boost];
    const bias = [.05, -.1, [-.4, -.2, 0, .2][level], .15, b4, b5, 0, 0];
    const score = affinity.map((s, i) => s + bias[i]);
    const top = [[0, 1, 2, 3], [4, 5, 6, 7]].map(group =>
      group.sort((a, b) => score[b] - score[a]).slice(0, 2));
    const sums = top.map(([a,b]) => score[a] + score[b]);
    const winner = sums[0] >= sums[1] ? 0 : 1;
    const chosen = top[winner];
    const denom = affinity[chosen[0]] + affinity[chosen[1]];
    let svg = dot(24, 19, 5, C.orange);
    svg += text(39, 19, 'Raw affinity', 17, C.ink, 'start', 600);
    svg += rect(197, 13, 22, 12, C.blue, 'none', 2);
    svg += text(229, 19, 'Selection score', 17, C.ink, 'start', 600);
    svg += text(616, 19, 'Top two per group', 17, C.muted, 'end');
    for (let g = 0; g < 2; g++) {
      const x = 15 + g * 316;
      const active = g === winner;
      svg += rect(x, 45, 294, 37, active ? C.blue : C.faint);
      svg += text(x + 11, 64, 'Group ' + g + (active ? ' wins' : ''), 17, active ? C.paper : C.muted, 'start', 700);
      svg += text(x + 281, 64, 'Σ ' + sums[g].toFixed(4), 18, active ? C.paper : C.ink, 'end', 600);
      for (let j = 0; j < 4; j++) {
        const e = g * 4 + j;
        const y = 105 + 35 * j;
        const lead = top[g].includes(e);
        const ink = lead ? C.blue : C.muted;
        svg += text(x + 6, y, 'E' + e, 17, ink, 'start', lead ? 700 : 500);
        svg += rect(x + 48, y - 6, 161, 12, C.faint, 'none', 1);
        if (score[e] > 0) svg += rect(x + 48, y - 6, 161 * score[e], 12, lead ? C.blue : C.rule, 'none', 1);
        svg += dot(x + 48 + 161 * affinity[e], y, 5, C.orange, C.paper, 1);
        svg += text(x + 281, y, score[e].toFixed(4), 16, ink, 'end', lead ? 700 : 500);
      }
    }
    svg += line(15, 237, 625, 237, C.rule);
    svg += text(18, 263, 'Winners', 17, C.ink, 'start', 700);
    svg += text(18, 304, 'Weights', 17, C.ink, 'start', 700);
    chosen.forEach((e, j) => {
      const x = 232 + j * 259;
      svg += text(x, 263, 'E' + e + '   ·   raw ' + affinity[e].toFixed(4), 17, C.orange, 'middle', 600);
      svg += text(x, 304, (2.5 * affinity[e] / (denom + 1e-20)).toFixed(4), 23, C.teal, 'middle', 700);
    });
    const note = denom === 0
      ? 'Both raw affinities round to zero in FP32. Adding 10⁻²⁰ to the denominator makes both weights zero. Without it the division is 0/0.'
      : 'Bias changes which experts win. Their raw affinities determine the split of 2.5. Increase the E4 and E5 biases to make group 1 win.';
    return {svg, note};
  }
});

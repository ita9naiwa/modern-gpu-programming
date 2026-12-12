GPUFigures.add({
  id: 'c11-split-kv',
  title: 'What goes wrong when split-KV mixes logarithm bases?',
  printCaption: 'Applying exp to base-2 log sums gives partition A only 5.88% of the weight instead of 12.77%. The merged output rises from 0.49894 to 0.58901.',
  controls: [
    {label: 'Last score in B', min: 0, max: 8, initial: 5},
    {label: 'LSE and merge', options: ['ln → exp', 'log₂ → exp₂', 'log₂ → exp', 'Equal weights'], initial: 2}
  ],
  height: 308,
  render([last, mode], {rect, line, text, C}) {
    const base2 = mode === 1 || mode === 2;
    function partition(scores, values) {
      const m = Math.max(...scores);
      const w = scores.map(s => Math.exp(s - m));
      const sum = w.reduce((a, b) => a + b);
      const lse = m + Math.log(sum);
      const out = w.reduce((acc, wi, i) => acc + wi * values[i], 0) / sum;
      return {out, lse: base2 ? lse / Math.LN2 : lse, mass: Math.exp(lse)};
    }
    const a = partition([1, 3], [2, -1]), b = partition([2, last], [4, 0.5]);
    const exact = a.mass / (a.mass + b.mass);
    const exp = mode === 1 ? x => 2 ** x : Math.exp;
    const max = Math.max(a.lse, b.lse);
    const wa = exp(a.lse - max), wb = exp(b.lse - max);
    const chosen = mode === 3 ? 0.5 : wa / (wa + wb);
    const merge = p => p * a.out + (1 - p) * b.out;
    const fmt = n => n.toFixed(5).replace('-', '−');
    let svg = '';
    for (const [x, title, p, color, fill] of [
      [15, 'A  ·  s=[1, 3]  ·  v=[2, −1]', a, C.blue, C.sky],
      [327, 'B  ·  s=[2, ' + last + ']  ·  v=[4, 0.5]', b, C.teal, C.mint]
    ]) {
      svg += rect(x, 9, 298, 95, fill, 'none', 6);
      svg += text(x + 149, 30, title, 18, color, 'middle', 650);
      svg += text(x + 149, 58, 'Output ' + fmt(p.out), 18, C.ink, 'middle', 600);
      svg += text(x + 149, 83, 'LSE (' + (base2 ? 'log₂' : 'ln') + ') ' + fmt(p.lse), 17, C.ink);
    }
    svg += text(19, 133, 'Weights', 16, C.muted, 'start', 600);
    svg += text(278, 133, 'A share', 16, C.blue, 'middle', 600);
    svg += text(406, 133, 'B share', 16, C.teal, 'middle', 600);
    svg += text(560, 133, 'Output', 16, C.muted, 'middle', 600);
    const rule = ['ln → exp', 'log₂ → exp₂', 'log₂ → exp', 'Equal'][mode];
    for (const [y, label, p] of [[158, rule, chosen], [226, 'One softmax', exact]]) {
      svg += text(19, y + 17, label, 18, C.ink, 'start', 600);
      svg += text(278, y, (p * 100).toFixed(2) + '%', 17, C.blue, 'middle', 650);
      svg += text(406, y, ((1 - p) * 100).toFixed(2) + '%', 17, C.teal, 'middle', 650);
      svg += rect(148, y + 15, 330 * p, 17, C.blue, 'none', 0);
      svg += rect(148 + 330 * p, y + 15, 330 * (1 - p), 17, C.teal, 'none', 0);
      svg += text(560, y + 17, fmt(merge(p)), 20, mode >= 2 && y === 158 ? C.red : C.ink, 'middle', 700, true);
    }
    svg += line(17, 273, 623, 273, C.rule);
    svg += text(320, 291, 'Absolute error = ' + Math.abs(merge(chosen) - merge(exact)).toFixed(6), 18, mode < 2 ? C.teal : C.red, 'middle', 650);
    const note = [
      'Exponentiating natural-log LSE differences recovers each partition’s share of the full softmax denominator.',
      'The LSEs are in bits. Raising 2 to each shifted LSE recovers the same weights as the natural-log calculation.',
      'Using exp on base-2 LSEs gives too much weight to the larger partition mass. Switch to log₂ → exp₂ to restore the correct output.',
      'Both partitions have two keys, but their softmax masses differ. Weight each local output by its share of the total mass.'
    ][mode];
    return {svg, note};
  }
});

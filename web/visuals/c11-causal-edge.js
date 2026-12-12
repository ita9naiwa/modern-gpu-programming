GPUFigures.add({
  id: 'c11-causal-edge',
  title: 'Which rows are empty under bottom-right causal masking?',
  printCaption: 'With five queries and two keys, bottom-right alignment masks the first three rows completely. A guarded softmax returns zero on those rows.',
  controls: [
    {label: 'Query rows', min: 2, max: 8, initial: 5},
    {label: 'Key columns', min: 2, max: 8, initial: 2}
  ],
  height: 334,
  render([queries, keys], {rect, line, text, dot, C}) {
    const delta = keys - queries, empty = Math.max(0, -delta);
    const bound = delta === 0 ? 'i' : 'i ' + (delta > 0 ? '+ ' : '− ') + Math.abs(delta);
    let svg = text(320, 19, 'Keep key j when j ≤ ' + bound + '   ·   ' + empty + (empty === 1 ? ' empty row' : ' empty rows'), 20, C.ink, 'middle', 650);
    const dx = 252 / keys, dy = 220 / queries;
    for (let j = 0; j < keys; j++) {
      svg += text(55 + dx * (j + 0.5), 57, 'K' + j, 16, C.muted, 'middle', 600);
    }
    for (const [x, label] of [[360, 'Visible'], [459, 'Raw O'], [564, 'Safe O']]) {
      svg += text(x, 57, label, 17, C.muted, 'middle', 600);
    }
    for (let i = 0; i < queries; i++) {
      const y = 74 + i * dy, cy = y + dy / 2;
      const live = Math.max(0, i + delta + 1);
      // With zero logits, softmax averages the visible prefix of V = [1, 2, ...].
      const mean = (live + 1) / 2;
      svg += text(30, cy, 'Q' + i, 17, live ? C.ink : C.red, 'middle', 600);
      for (let j = 0; j < keys; j++) {
        const x = 55 + j * dx, cx = x + dx / 2, visible = j < live;
        svg += rect(x + 1.5, y + 1.5, dx - 3, dy - 3, visible ? C.mint : live ? C.faint : C.rose, 'none', 3);
        if (visible) svg += dot(cx, cy, 5, C.teal);
        else svg += line(cx - 5, cy, cx + 5, cy, live ? C.muted : C.red, 1.5);
      }
      svg += text(360, cy, live, 18, live ? C.ink : C.red, 'middle', 600);
      svg += text(459, cy, live ? mean : '0 / 0', 18, live ? C.ink : C.red, 'middle', 600);
      svg += text(564, cy, live ? mean : 0, 18, C.teal, 'middle', 700);
      if (i + 1 < queries) svg += line(320, y + dy, 614, y + dy, C.rule);
    }
    svg += text(320, 316, 'Visible scores = 0   ·   V[j] = j + 1   ·   O = mean of visible values', 17, C.muted);
    const note = empty
      ? 'Empty rows have no probability mass. Guard the running maximum and the final division, then return zero for these rows.'
      : 'Every query sees at least one key. Increase the number of queries above the key count to expose empty rows at the top.';
    return {svg, note};
  }
});

GPUFigures.add({
  id: 'c08-cluster-release',
  title: 'Which CTAs must release this shared-memory stage?',
  printCaption: 'In a 4 by 2 cluster, five CTAs share a row or column with CTA 2, including itself. With two groups each, one of ten arrivals is still pending.',
  controls: [
    {label: 'Barrier owner', min: 0, max: 7, initial: 2},
    {label: 'Arrivals', min: 0, max: 10, initial: 9}
  ],
  height: 298,
  render([owner, arrivals], {rect, line, text, dot, C}) {
    const x = owner % 4, y = Math.floor(owner / 4);
    const peers = []; // Each CTA in the row/column union signals twice.
    for (let i = 0; i < 8; i++) {
      if (i % 4 === x || Math.floor(i / 4) === y) peers.push(i);
    }
    let svg = text(216, 19, '4 × 2 cluster  ·  2 consumer groups per CTA', 18, C.ink, 'middle', 600);
    const legend = [[C.blue, 'Owner'], [C.teal, 'Row'], [C.purple, 'Column'], [C.muted, 'Other']];
    legend.forEach(([color, name], i) => {
      svg += dot(28 + 101 * i, 50, 5, color) + text(40 + 101 * i, 50, name, 16, color, 'start', 600);
    });
    for (let i = 0; i < 8; i++) {
      const left = 13 + 103 * (i % 4), top = 74 + 85 * Math.floor(i / 4);
      const index = peers.indexOf(i);
      const type = i === owner ? 0 : index < 0 ? 3 : i % 4 === x ? 2 : 1;
      const color = legend[type][0];
      svg += rect(left, top, 95, 76, [C.sky, C.mint, C.lilac, C.faint][type], i === owner ? C.blue : 'none', 6, 2);
      svg += text(left + 47, top + 21, 'CTA ' + i, 17, color, 'middle', 650);
      if (index === -1) {
        svg += text(left + 47, top + 51, '—', 19, C.muted);
      } else {
        for (let wg = 0; wg < 2; wg++) {
          const cx = left + 30 + 35 * wg;
          const arrived = 2 * index + wg < arrivals;
          svg += dot(cx, top + 51, 13, arrived ? color : C.paper, color, 1.5);
          svg += text(cx, top + 51, wg, 15, arrived ? C.paper : color, 'middle', 650);
        }
      }
    }
    const pending = 10 - arrivals;
    svg += line(437, 13, 437, 241, C.rule);
    svg += text(539, 27, 'CTA ' + owner + ' · empty', 19, C.ink, 'middle', 600);
    for (let i = 0; i < 10; i++) {
      const a = 2 * Math.PI * i / 10;
      svg += dot(539 + Math.sin(a) * 69, 130 - Math.cos(a) * 69, 10, i < arrivals ? C.teal : C.paper, i < arrivals ? C.teal : C.orange, 2);
    }
    svg += text(539, 119, pending, 34, pending ? C.orange : C.teal, 'middle', 700);
    svg += text(539, 148, 'pending', 16, C.ink);
    svg += text(539, 232, pending ? 'Wait' : 'Stage free', 20, pending ? C.orange : C.teal, 'middle', 700);
    svg += text(320, 274, '(4 row + 2 column − 1 owner) × 2 groups = 10 arrivals', 19, C.ink, 'middle', 600);
    const note = pending
      ? 'Filled circles mark groups that have signaled. Next in this example is group ' + (arrivals % 2) + ' of CTA ' + peers[Math.floor(arrivals / 2)] + '. A diagonal peer sends nothing.'
      : 'All 10 arrivals have reached the owner. Its two local groups count once each, even though the owner belongs to both sets.';
    return {svg, note};
  }
});

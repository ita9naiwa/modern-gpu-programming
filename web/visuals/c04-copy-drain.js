GPUFigures.add({
  id: 'c04-copy-drain',
  title: 'Can the last tiles be read after cp.async prefetch stops?',
  printCaption: 'With four stages and a wait before each issue, skipping empty commits leaves only six of eight tiles guaranteed ready after wait_group 2.',
  controls: [
    {label: 'Pipeline stages', options: ['2', '3', '4'], initial: 2},
    {label: 'Drain policy', options: ['Skip commits', 'Empty commits', 'Wait for all'], initial: 0}
  ],
  height: 340,
  render([index, policy], {rect, text, line, C}) {
    const stages = index + 2;
    const tiles = 8;
    const prefetch = stages - 1;
    const wait = stages - 2;
    const unsafe = [];
    let svg = text(16, 17, 'Wait before issue  ·  ' + prefetch + (prefetch === 1 ? ' prologue commit' : ' prologue commits'), 18, C.ink, 'start', 600);
    svg += text(624, 17, 'wait_group ' + wait, 18, C.blue, 'end', 600, true);
    const labels = ['Tile k', 'Commits C', 'Wait N', 'Ready count'];
    labels.forEach((label, i) => {
      svg += text(16, 59 + 37 * i, label, 17, C.muted, 'start', 600);
    });

    for (let k = 0; k < tiles; k++) {
      const x = 168 + 60 * k;
      const draining = k + prefetch >= tiles;
      const commits = policy === 1 ? prefetch + k : Math.min(tiles, prefetch + k);
      const n = policy === 2 && draining ? 0 : wait;
      const ready = Math.min(tiles, commits - n);
      const safe = k < ready;
      if (!safe) unsafe.push(k);
      if (draining) svg += rect(x - 29, 40, 58, 150, C.sand, 'none', 3);
      [k, commits, n, ready].forEach((value, i) => {
        const color = i === 3 ? (safe ? C.teal : C.red) : (i === 2 ? C.blue : C.ink);
        svg += text(x, 59 + 37 * i, value, 19, color, 'middle', i === 3 ? 700 : 500);
      });
      svg += rect(x - 26, 202, 52, 34, safe ? C.mint : C.rose, safe ? C.teal : C.red);
      svg += text(x, 219, safe ? 'yes' : 'no', 17, safe ? C.teal : C.red, 'middle', 600);
    }
    svg += text(16, 219, 'k ready?', 17, C.ink, 'start', 600);
    svg += line(16, 252, 624, 252);
    svg += rect(16, 269, 21, 18, C.sand, C.orange, 2);
    svg += text(47, 278, 'Drain  ·  no new tile to issue', 17, C.orange, 'start');
    svg += text(624, 278, 'Read k if C − N > k', 18, C.ink, 'end', 600);
    svg += text(320, 318, unsafe.length ? 'No completion guarantee for ' + (unsafe.length === 1 ? 'tile ' : 'tiles ') + unsafe.join(' and ')
      : 'All eight tiles have a completion guarantee', 19, unsafe.length ? C.red : C.teal, 'middle', 600);

    const note = unsafe.length ? 'The commit count stops at 8. Try empty commits to keep C advancing, or wait for all groups in the drain.'
      : wait === 0 ? 'With two stages, wait_group 0 drains every prior commit. No empty group is needed here.'
      : policy === 1 ? 'An empty commit moves the guarantee forward by one tile for the next wait, even when all eight copies are issued.'
      : 'A final wait_group 0 guarantees completion of all outstanding copies. A CTA barrier still precedes cross-thread reads.';
    return {svg, note};
  }
});

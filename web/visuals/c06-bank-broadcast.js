GPUFigures.add({
  id: 'c06-bank-broadcast',
  title: 'Which reads can a shared memory bank serve together?',
  printCaption: 'Eight lanes read four distinct words in bank 0. Each pair receives one broadcast, so the bank needs four wavefronts to serve all eight lanes.',
  controls: [
    {label: 'Pitch in words', options: ['1', '8', '16', '32', '33'], initial: 3},
    {label: 'Lanes per word', options: ['1', '2', '4', '8'], initial: 1}
  ],
  height: 341,
  render([stride, group], {rect, text, line, C}) {
    const pitch = [1, 8, 16, 32, 33][stride];
    const readers = 2 ** group;
    const words = Array.from({length: 8}, (_, l) => Math.floor(l / readers) * pitch);
    const queues = new Map();
    for (const word of words) {
      const bank = word % 32;
      if (!queues.has(bank)) queues.set(bank, new Set());
      queues.get(bank).add(word);
    }
    const degree = Math.max(...Array.from(queues.values(), q => q.size));
    let svg = text(16, 20, 'Lane', 16, C.muted, 'start');
    svg += text(16, 53, 'Word', 16, C.muted, 'start');
    for (let l = 0; l < 8; l++) {
      const x = 149 + 63 * l;
      svg += text(x, 20, l, 16, C.muted);
      const stripe = Math.floor(l / readers) % 2;
      svg += rect(x - 30, 35, 60, 36, stripe ? C.lilac : C.sky);
      svg += text(x, 53, words[l], 18, stripe ? C.purple : C.blue, 'middle', 600);
    }
    svg += line(16, 86, 624, 86);
    svg += text(16, 106, 'Bank', 16, C.muted, 'start');
    const rowHeight = 171 / 8;
    const width = 504 / queues.size;
    for (let w = 0; w < 8; w++) {
      const y = 125 + rowHeight * w;
      if (w < degree) svg += text(16, y + rowHeight / 2, 'Wavefront ' + (w + 1), 15, C.muted, 'start');
      else svg += line(117, y + rowHeight - 2, 621, y + rowHeight - 2, C.rule, 1, '2 4');
    }
    [...queues].forEach(([bank, q], col) => {
      const center = 117 + (col + 0.5) * width;
      svg += text(center, 106, bank, 17, C.ink, 'middle', 600);
      [...q].forEach((word, w) => {
        const stripe = (word / pitch) % 2;
        const y = 125 + rowHeight * w;
        svg += rect(center - width / 2 + 2, y, width - 4, rowHeight - 2, stripe ? C.lilac : C.sky, 'none', 2);
        const label = readers > 1 ? 'W' + word + ' × ' + readers : 'W' + word;
        svg += text(center, y + (rowHeight - 2) / 2, label, 16, stripe ? C.purple : C.blue, 'middle', 600);
      });
    });
    svg += line(16, 303, 624, 303);
    const distinct = 8 / readers;
    svg += text(16, 322, distinct + ' distinct word' + (distinct > 1 ? 's' : '') + ' across ' + queues.size +
      ' bank' + (queues.size > 1 ? 's' : ''), 18, C.ink, 'start', 600);
    svg += text(624, 322, degree + ' wavefront' + (degree === 1 ? '' : 's'), 18, degree === 1 ? C.teal : C.orange, 'end', 600);
    const note = (readers > 1 ? 'A single read of W0 supplies ' + readers + ' lanes. ' : 'Each lane requests a different word. ') +
      'Banks work in parallel, so the longest queue determines the number of wavefronts.';
    return {svg, note};
  }
});

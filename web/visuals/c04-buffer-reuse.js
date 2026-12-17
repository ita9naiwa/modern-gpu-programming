GPUFigures.add({
  id: 'c04-buffer-reuse',
  title: 'When can the epilogue overwrite buffer 0?',
  printCaption: 'Before tile 2 reuses buffer 0, a read wait with N = 1 guarantees that the engine has finished reading tile 0. Tile 1 can still be in flight.',
  controls: [{label: 'Next tile', min: 2, max: 5, initial: 2},
    {label: 'Read wait N', options: ['0','1','2'], initial: 1}],
  height: 325,
  render([t,n], {text, block, rect, arrow, C}) {
    const target = t%2, complete = t-n;
    let svg = text(16, 20, 'Before writing tile ' + t, 21, C.ink, 'start', 650)
      + text(624, 20, 'wait_group.read ' + n, 19, C.ink, 'end', 650, true);
    for (let buf = 0; buf < 2; ++buf) {
      const x = 20 + 316*buf;
      const prev = buf === target ? t-2 : t-1;
      const ready = prev < complete;
      const conflict = !ready && buf === target;
      const ink = ready ? C.teal : conflict ? C.red : C.orange;
      const fill = ready ? C.mint : conflict ? C.rose : C.sand;
      svg += text(x+142, 68, 'Buffer ' + buf, 21, C.ink, 'middle', 600)
        + rect(x, 90, 284, 84, fill, ink, 5, 1.5)
        + text(x+142, 115, 'Tile ' + prev, 23, ink, 'middle', 650)
        + text(x+142, 149, ready ? 'Read complete' : 'Read may be pending', 19, ink, 'middle', 550);
      if (buf === target) {
        svg += arrow(x+142, 177, x+142, 207, ink, 3)
          + block(x, 209, 284, 40, (ready ? 'Write tile ' : 'Unsafe to write tile ') + t, fill, ink, 20);
      } else {
        svg += text(x+142, 229, ready ? 'No overlap' : 'Can overlap the write', 19, C.muted);
      }
    }
    svg += text(320, 289, 'Reads guaranteed complete   ' + t + ' − ' + n + ' = ' + complete
      + '    ·    Required   ' + (t-1), 19, C.ink, 'middle', 600);
    return {svg, note: ['Waiting for every read serializes the two buffers.',
      'After the issuer waits and the block synchronizes, the writers can reuse buffer ' + target + '.',
      'Both reads may still be in flight. The engine may be reading the buffer that the block is about to overwrite.'][n]};
  }
});

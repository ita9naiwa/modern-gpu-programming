GPUFigures.add({
  id: 'c13-warp-slots',
  title: 'When can thread 1 read all eight warp sums?',
  printCaption: 'Lane 0 of each warp writes a shared slot. After the block barrier every thread can add all eight values, including the 9 from warp 0 and the 16 from warp 1.',
  controls: [{label: 'Reader', options: ['Before the barrier', 'After the barrier'], initial: 1}],
  height: 353,
  render([ready], {rect, text, arrow, line, path, C}) {
    let svg = text(320, 20, 'Writer thread   ·   lane 0 in each warp', 20, C.ink, 'middle', 650);
    for (let i=0; i<8; i++) {
      const x = 54+76*i, color = [C.blue, C.teal][i] || C.muted;
      svg += text(x, 53, i*32, 20, color, 'middle', 650)
        + arrow(x, 70, x, 96, color)
        + rect(x-35, 101, 70, 69, [C.sky,C.mint][i] || C.faint, C.rule)
        + text(x, 118, 'slot '+i, 16, color)
        + text(x, 148, [9,16][i] || 0, 23, color, 'middle', 700);
      if (ready) svg += line(x, 179, x, 243, color, 2);
    }
    svg += rect(18, 191, 604, 37, ready ? C.teal : C.orange)
      + text(320, 209, ready ? 'arch.sync_threads() complete' : 'arch.sync_threads() pending', 19, C.paper, 'middle', 650);
    if (ready) {
      svg += path('M54 243 H586', C.muted)
        + arrow(320, 243, 320, 267, C.muted)
        + text(320, 288, 'Thread 1 reads all eight slots', 20, C.ink, 'middle', 600)
        + text(320, 326, '9 + 16 + 0 + 0 + 0 + 0 + 0 + 0 = 25', 22, C.teal, 'middle', 650);
    } else {
      svg += text(320, 269, 'Thread 1 still has to wait', 21, C.orange, 'middle', 650)
        + text(320, 305, 'The writes shown above may still be in progress.', 19, C.ink);
    }
    return {svg, note: ready
      ? 'All threads repeat the same seven additions. This avoids another barrier to distribute the row total.'
      : 'The writer index divided by 32 gives its slot. A shuffle finishes a warp sum, but it cannot guarantee that other warps have stored theirs.'};
  }
});

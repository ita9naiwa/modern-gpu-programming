GPUFigures.add({
  id: 'c13-column-owners',
  title: 'Which warps read columns 32 and 257?',
  printCaption: 'With 256 threads stepping through a row, thread 32 reads column 32 on pass 0 and thread 1 reads column 257 on pass 1. Their values belong to different warps.',
  controls: [{label: 'Assignment', options: ['Stride 256 per thread', '16 consecutive columns'], initial: 0}],
  height: 309,
  render([consecutive], {rect, text, line, C}) {
    const threads = [0, 1, 2, 16, 32, 255];
    const x = j => 151 + 85*j;
    let svg = text(320, 21, consecutive ? 'Column = 16 × thread + pass' : 'Column = 256 × pass + thread', 22, C.ink, 'middle', 650);
    for (const [j, n, warp] of [[0,4,0], [4,1,1], [5,1,7]]) {
      const col = warp === 0 ? C.blue : warp === 1 ? C.teal : C.muted;
      svg += line(x(j)-37, 74, x(j+n-1)+37, 74, col, 3)
        + text(x(j)+(n-1)*42.5, 56, 'Warp '+warp, 18, col, 'middle', 650);
    }
    svg += text(18, 95, 'Thread', 18, C.muted, 'start', 600);
    threads.forEach((t,j) => { svg += text(x(j), 95, t, 19, C.ink, 'middle', 600); });
    for (let pass=0; pass<3; pass++) {
      const y = 133+43*pass;
      svg += text(18, y, 'Pass '+pass, 19, C.muted, 'start', 600);
      threads.forEach((t,j) => {
        const c = consecutive ? 16*t+pass : 256*pass+t;
        const hit = c===32 || c===257;
        svg += rect(x(j)-39, y-19, 78, 38, hit ? C.orange : j<4 ? C.sky : j===4 ? C.mint : C.faint)
          + text(x(j), y, c, 20, hit ? C.paper : C.ink, 'middle', hit ? 700 : 500);
      });
    }
    svg += text(320, 263, 'Selected threads   ·   Cells give column numbers', 18, C.muted)
      + text(320, 290, consecutive ? 'Warp 0 holds both nonzero entries' : 'Warp 0 holds the 3 and warp 1 holds the 4', 20, C.orange, 'middle', 650);
    return {svg, note: consecutive
      ? 'Threads 2 and 16 are in warp 0. Neighboring lanes now start 16 columns apart.'
      : 'Neighboring lanes read neighboring columns. The reduction must combine the contributions from warp 0 and warp 1.'};
  }
});

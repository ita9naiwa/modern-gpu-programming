GPUFigures.add({
  id: 'c06-distinct-words',
  title: 'Eight requests in three wavefronts',
  printCaption: 'A single read of word 0 serves lanes 0–3. Bank 1 supplies word 1 in the same wavefront. Of the five distinct words requested, only word 64 needs a third pass.',
  controls: [{label: 'Wavefront', options: ['All','1','2','3'], initial: 0}],
  height: 352,
  render([pass], {text, rect, line, C}) {
    const words = [0,0,0,0,32,64,1,33];
    const banks = [0,1].map(b => [...new Set(words.filter(w => w%32===b))]);
    const cycle = w => 1 + banks[w%32].indexOf(w);
    const active = w => !pass || pass===cycle(w);
    let svg = text(85, 25, 'Lane', 19, C.ink, 'end', 600)
      + text(85, 65, 'Word', 19, C.ink, 'end', 600);
    words.forEach((w,i) => {
      const x=104+i*65, show=active(w);
      svg += text(x+30, 25, i, 19, show ? C.ink : C.muted, 'middle', 600)
        + rect(x, 46, 60, 38, show ? (w%2 ? C.mint : C.sky) : C.faint, C.rule)
        + text(x+30, 65, w, 20, show ? (w%2 ? C.teal : C.blue) : C.muted, 'middle', 650);
    });
    svg += line(107, 94, 355, 94, C.blue, 2) + line(107, 89, 107, 99, C.blue, 2)
      + line(355, 89, 355, 99, C.blue, 2) + text(231, 115, 'One broadcast', 18, C.blue, 'middle', 600)
      + text(10, 157, 'Wavefront', 18, C.ink, 'start', 650);
    for (let b=0; b<2; ++b) {
      const x=126+253*b, ink=b ? C.teal : C.blue;
      svg += text(x+120, 157, 'Bank ' + b, 21, ink, 'middle', 700);
      for(let t=1; t<=3; ++t) {
        const w = banks[b][t-1], y=176+56*(t-1), hit = !pass || pass===t;
        if(b===0) svg += text(53,y+23,t,21,hit ? C.ink : C.muted,'middle',650);
        if(w===undefined) {
          svg += text(x+120,y+23,'Idle',19,C.muted);
          continue;
        }
        const receivers = w===0 ? 'lanes 0–3' : 'lane ' + words.indexOf(w);
        svg += rect(x,y,240,46,hit ? (b ? C.mint : C.sky) : C.faint, hit ? ink : C.rule,6)
          + text(x+120, y+23, 'Word '+w+'  →  '+receivers,19,hit ? ink : C.muted,'middle',600);
      }
    }
    return {svg,note:[
      'Bank 0 serves three distinct words and bank 1 serves two. The banks work in parallel, so three wavefronts suffice.',
      'Four lanes receive word 0 together while lane 6 receives word 1 from bank 1.',
      'Lanes 4 and 7 receive words 32 and 33 from different banks.',
      'Lane 5 still needs word 64. Bank 1 has already served both of its words.'
    ][pass]};
  }
});

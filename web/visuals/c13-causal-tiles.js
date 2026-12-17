GPUFigures.add({
  id: 'c13-causal-tiles',
  title: 'How much of the last key tile can a query use?',
  printCaption: 'Query 257 uses two full key tiles and keys 256 and 257 in tile 2. Other queries in the same block use different prefixes of that tile.',
  controls: [{label: 'Query', min: 0, max: 1023, initial: 257}],
  height: 364,
  render([query], {rect, line, text, path, C}) {
    const block = Math.floor(query/128), start = block*128, prefix = query-start+1;
    let svg = text(171, 18, 'Key tile', 19, C.ink, 'middle', 650)
      + text(10, 49, 'Q', 17, C.muted, 'start', 650);
    for (let i=0; i<8; i++) {
      const y = 68+32*i;
      svg += text(59+32*i, 49, i, 17, C.muted)
        + text(19, y+15, i, 18, i===block ? C.orange : C.muted, 'middle', i===block ? 700 : 500);
      for (let j=0; j<8; j++) {
        const x = 44+32*j;
        svg += rect(x, y, 30, 30, j<i ? (i===block ? C.blue : C.sky) : C.faint, 'none', 1);
        if (i===j) svg += path('M'+x+' '+y+'v30h30Z', 'none', 0, i===block ? C.orange : C.sand);
      }
    }
    svg += rect(42, 66+block*32, 259, 34, 'none', C.orange, 2, 2)
      + text(170, 344, 'Q = query block', 17, C.muted)
      + text(475, 39, 'Query '+query, 22, C.ink, 'middle', 700)
      + text(475, 77, block+(block===1?' full tile':' full tiles')+' × 128 keys', 20, C.blue, 'middle', 600)
      + text(475, 117, '+ '+prefix+' in tile '+block, 20, C.orange, 'middle', 650);
    for (let n=0; n<128; n++) {
      const x = 348 + (n%16)*16, y = 144+Math.floor(n/16)*14;
      svg += rect(x, y, 14, 12, n<prefix ? C.orange : C.faint, 'none', 2);
    }
    svg += text(475, 274, 'Keys '+start+'–'+(start+127)+' in row order', 17, C.muted)
      + line(335, 300, 617, 300, C.rule)
      + text(475, 330, (query+1)+' visible '+(query ? 'keys':'key'), 22, C.ink, 'middle', 650);
    return {svg, note: 'Each square on the left covers 128 queries and 128 keys. The right grid lists the last tile’s keys in row order. Query '+query+' sees '+(prefix===1 ? 'only key '+start : 'keys '+start+' through '+query)+' in that tile.'};
  }
});

GPUFigures.add({
  id: 'c04-fence-order',
  title: 'Can the copy engine still read 6?',
  printCaption: 'A barrier before the proxy fences lets thread 0 issue the bulk store before thread 77 has fenced its write. The copy engine may still read 6.',
  controls: [{label: 'Order', options: ['Barrier first', 'Fence first'], initial: 0}],
  height: 347,
  render([safe], {text, arrow, block, line, C}) {
    const x = [133, 342, 541];
    let svg = arrow(18, 44, 18, 296, C.muted, 2);
    ['Thread 77', 'Thread 0', 'Copy engine'].forEach((name, i) => {
      svg += text(x[i], 20, name, 21, C.ink, 'middle', 650)
        + line(x[i], 42, x[i], 295, C.rule, 2, '5 4');
    });
    const store = 63, fence0 = safe ? 109 : 164;
    const fence77 = safe ? 144 : 274, barrier = safe ? 196 : 116;
    const issue = safe ? 256 : 218;
    svg += block(39, store-18, 188, 36, 'tile[77] = 7', C.sky, C.blue, 20)
      + block(x[1]-86, fence0-18, 172, 36, 'Proxy fence', C.mint, C.teal, 19)
      + block(x[0]-86, fence77-18, 172, 36, 'Proxy fence', safe ? C.mint : C.rose, safe ? C.teal : C.red, 19)
      + block(39, barrier-17, 389, 34, 'CTA barrier', C.lilac, C.purple, 20)
      + block(x[1]-86, issue-18, 172, 36, 'Issue store', C.sky, C.blue, 19)
      + arrow(429, issue, 454, issue, C.ink, 2.5)
      + block(456, issue-18, 170, 36, safe ? 'Reads 7' : 'May read 6',
        safe ? C.mint : C.rose, safe ? C.teal : C.red, 20);
    svg += text(320, 323, safe ? 'Both fences finish before the store starts.'
      : 'Thread 77 can execute its fence too late.', 20, safe ? C.teal : C.red, 'middle', 650);
    return {svg, note: safe ? 'The CTA barrier prevents thread 0 from issuing the store until every writer has fenced its own writes.'
      : 'Time runs downward. In this schedule the fence in thread 0 orders only its own writes. Thread 77 has yet to issue its fence.'};
  }
});

GPUFigures.add({
  id: 'c06-chunk-pairs',
  title: 'Moving an entire 16 B chunk',
  printCaption: 'XOR with 5 exchanges chunks 0 and 5, 1 and 4, 2 and 7, and 3 and 6. The third FP16 value of chunk 2 stays third when the chunk moves to slot 7.',
  controls: [
    {label: 'Row', min:0, max:7, initial:5},
    {label: 'Chunk', min:0, max:7, initial:2}
  ],
  height: 336,
  render([r,k], {rect, text, line, path, C}) {
    const slot = r^k, cx=i=>49+77*i;
    let svg = text(13,19,'Logical chunks in row '+r,20,C.ink,'start',650)
      +text(624,19,'Each chunk holds eight FP16 values',18,C.muted,'end');
    // Nonselected connections first, so the selected path is never obscured.
    for(const i of [...Array(8).keys()].filter(i=>i!==k).concat(k)) {
      const x=cx(i), y=cx(i^r), selected=i===k;
      const d='M'+x+' 92 C'+x+' 145 '+y+' 145 '+y+' 200';
      if(selected) svg+=path(d,C.paper,8);
      svg+=path(d,selected?C.orange:'#91a6be',selected?4:1.8)
        +text(x,54,'k'+i,20,selected?C.orange:C.blue,'middle',650)
        +text(y,239,'k'+i,20,selected?C.orange:C.teal,'middle',650)
        +text(y,270,i^r,20,selected?C.orange:C.muted,'middle',650);
      for (const [left,top,tint] of [[x-35,68,C.sky],[y-35,196,C.mint]]) {
        svg+=rect(left,top,70,24,selected?C.sand:tint,selected?C.orange:C.muted,3,selected?2:1);
        for (let j=1;j<8;++j) svg+=line(left+j*8.75,top,left+j*8.75,top+24,selected?C.orange:C.rule);
        if(selected) svg+=rect(left+17.5,top,8.75,24,C.orange,'none',0);
      }
    }
    const src=r*64+8*k+2, dst=r*64+8*slot+2;
    svg+=text(12,311,'Physical slot   '+k+' ⊕ '+r+' = '+slot,20,C.ink,'start',620)
      +text(627,311,'Element offset   '+src+' → '+dst,20,C.orange,'end',650);
    return {svg,note:'Chunk '+k+' occupies slot '+slot+'. Its element at position 2 moves from column '+(8*k+2)+
      ' to column '+(8*slot+2)+'. The same XOR maps slot '+slot+' back to chunk '+k+'.'};
  }
});

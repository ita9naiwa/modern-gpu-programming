GPUFigures.add({
  id: 'c07-wait-tail',
  title: 'Which groups can still be in flight at the multiply?',
  printCaption: 'At iteration 5 the outlined tile is ready. In iterations 6 and 7 the outline falls on a group that may still be in flight.',
  controls: [{label:'Wait count', options:['Always 2','Reduce at the end'],initial:0}],
  height: 417,
  render([fixed], {text,rect,line,C}) {
    let svg = text(213,18,'Committed groups',20,C.ink,'middle',650);
    for (const [x,label] of [[31,'k'],[407,'Newer'],[478,'Wait N'],[573,'Tile k']]) {
      svg+=text(x,52,label,18,C.ink,'middle',600);
    }
    for(let g=0;g<8;g++) svg+=text(80+38*g,52,g,18,C.muted);
    for(let k=0;k<8;k++) {
      const y=86+34*k, last=Math.min(k+2,7), newer=last-k;
      const n=fixed?newer:2, ready=last-n, safe=ready>=k;
      const col=safe?C.teal:C.red;
      svg+=text(31,y,k,18,C.ink,'middle',650);
      for(let g=0;g<=last;g++) {
        const color=g<=ready ? C.teal : C.sand;
        svg+=rect(65+38*g,y-12,30,24,color,g<=ready?'none':C.orange,3);
      }
      svg+=rect(62+38*k,y-15,36,30,'none',safe?C.ink:C.red,4,3)
        +text(407,y,newer,19,C.ink)
        +text(478,y,n,19,C.ink)
        +text(573,y,safe?'Ready':'At risk',18,col,'middle',650);
    }
    svg+=line(10,273,630,273,C.rule,1.5)
      +rect(57,363,25,19,C.teal)
      +text(93,372,'Guaranteed complete',18,C.ink,'start')
      +rect(328,363,25,19,C.sand,C.orange)
      +text(364,372,'Possibly in flight',18,C.ink,'start')
      +text(320,402,fixed?'The last two waits permit one group, then none.':'Iterations 6 and 7 need one of the last two groups.',19,fixed?C.teal:C.red,'middle',600);
    return {svg,note:'Each group holds one tile. “Newer” counts groups committed after the tile being read. The wait guarantees that tile only when N is no larger than the newer count.'};
  }
});

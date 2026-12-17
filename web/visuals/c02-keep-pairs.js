GPUFigures.add({
  id: 'c02-keep-pairs',
  title: 'Which rows survive, and how many pairs fit?',
  printCaption: 'Taking every third element keeps rows 0 and 3 of each column. The resulting four pairs start at offsets 0, 8, 16 and 24. A count of four keeps the first two pairs.',
  controls: [{label: 'Count', options: ['2','4','6','8'], initial: 1}],
  height: 334,
  render([choice], {grid,block,text,line,arrow,C}) {
    const pairs=choice+1;
    const label=(x,y,s,c=C.ink,size=20)=>text(x,y,s,size,c,'middle',650);
    const offsets=(start,y,w,h,active,fill,color)=>grid(start,y,4,2,w,h,(r,c,x,top)=>
      block(x,top,w-4,h-4,3*r+8*c,c<active?fill:C.faint,c<active?color:C.muted,20));
    let svg=label(120,20,'Offsets in A')+label(474,20,'Take every third',C.blue)
      +grid(12,51,4,6,55,39,(r,c,x,y)=>block(x,y,51,35,r+c*8,r%3?C.faint:C.sky,r%3?C.muted:C.blue,19))
      +offsets(337,50,70,43,4,C.sky,C.blue)
      +label(475,191,'Keep the first '+2*pairs,C.teal)
      +offsets(337,212,70,43,pairs,C.mint,C.teal);
    for (const r of [0,1]) {
      const from=68.5+117*r,to=69.5+43*r;
      svg+=arrow(237,from,328,to,C.blue,2.3);
    }
    for(let p=0;p<pairs;p++) {
      const cx=370+70*p;
      svg+=line(cx,137,cx,161,C.teal,2.5)+arrow(cx,161,cx,169,C.teal,2.5);
    }
    svg+=label(120,311,'(6,4) : (1,8)',C.ink,19)
      +label(475,316,'(2,'+pairs+') : (3,8)',C.teal,19);
    const note=pairs===1?'Each pair contains two offsets, so the first column alone supplies both values.':
      'Each column contributes two offsets. The first '+(pairs*2)+' values fill '+pairs+' columns. Their row and column strides are still 3 and 8.';
    return {svg,note};
  }
});

GPUFigures.add({
  id:'c02-complement', full:'ch05-fig04',
  title:'Which shifts fill the gaps left by a stride of two?',
  steps:['One copy','Fill the holes','Repeat'],
  controls:[], printStep:2,
  printCaption:'One copy of 4:2 visits even addresses. Shifting by one fills the odd addresses. Repeat the pair every eight cells to cover 24 addresses.',
  height:252,
  render(_, {block,grid,text,C}, step) {
    const rows=step<2?1:3;
    let svg=text(18,22,'Start offsets',17,C.muted,'start')+text(187,22,'Memory offsets',17,C.muted,'start');
    for(let r=0;r<rows;r++){
      const y=47+52*r;
      svg+=block(20,y,61,41,8*r,C.blue,C.paper);
      if(step>0)svg+=block(87,y,61,41,8*r+1,C.teal,C.paper);
      svg+=grid(187,y,8,1,55,42,(_,c,x)=>{
        const odd=c%2;
        return block(x,y,49,41,8*r+c,!odd?C.sky:step?C.mint:C.faint,!odd?C.blue:step?C.teal:C.muted);
      });
    }
    if(step<2){
      svg+=text(187,140,'0, 2, 4, 6',23,C.blue,'start',600);
      svg+=text(187,176,step?'1, 3, 5, 7':'Four empty slots',23,step?C.teal:C.muted,'start',600);
    }
    svg+=text(320,226,['4 values  ×  stride 2','2 copies  ×  4 values','3 groups  ×  2 copies  ×  4 values'][step],20,C.ink,'middle',600);
    return {svg,note:['The first copy starts at 0. Stride 2 leaves every odd address free.','Start the second copy at 1. Each of the first eight cells is now covered exactly once.','The six starts are 0, 1, 8, 9, 16 and 17. These are exactly the offsets of (2, 3):(1, 8).'][step]};
  }
});

GPUFigures.add({
  id:'c08-last-commit',
  title:'What does the last empty commit buy us?',
  printCaption:'At the last wait, empty group 5 is the newest group. The wait covers all four real copies, including the one that supplies tile 3.',
  controls:[],steps:['Prologue','k = 0','k = 1','k = 2','k = 3','Skip group 5'],printStep:4,
  height:323,
  render(_, {rect,block,text,C},s){
    const skip=s===5, active=Math.min(s,4);
    let svg=text(10,19,'Group',18,C.muted,'start')+text(565,19,'Read',18,C.muted);
    for(let j=0;j<5;j++){
      const x=143+78*j;
      svg+=text(x,19,j+1,20,C.ink,'middle',650)+text(x,46,j===4?'Empty':'Tile '+j,17,C.muted);
    }
    for(let r=0;r<=4;r++){
      const last=r-(r===4&&skip?1:0), y=65+r*43;
      if(r===active)svg+=rect(3,y-3,634,42,C.paper,C.ink,5,1.7);
      svg+=text(95,y+18,r?'k = '+(r-1):'Prologue',18,C.ink,'end',600);
      for(let j=0;j<=last;j++){
        const covered=j<last, empty=j===4;
        svg+=block(108+78*j,y,70,36,covered?'Done':empty?'Empty':skip&&r===4?'Latest':'New',
          covered?C.mint:empty?C.lilac:C.sand,covered?C.teal:empty?C.purple:C.orange,17);
      }
      svg+=text(565,y+18,!r?'—':skip&&r===4?'Tile 3 at risk':'Tile '+(r-1),18,skip&&r===4?C.red:C.ink,'middle',600);
    }
    svg+=text(320,302,skip?'Group 4 may still be copying tile 3.':!s?'The prologue commits tile 0 without waiting.':
      s===1?'After wait_group(1), group 1 is complete.':'After wait_group(1), groups 1 through '+s+' are complete.',19,C.ink,'middle',600);
    return {svg,note:skip?'Without the empty commit, group 4 is still the newest. Neither of the last two waits guarantees that it has finished.':
      'Each row adds one group. Only the newest group is outside the wait. The block then synchronizes before reading another thread’s data.'};
  }
});

GPUFigures.add({
  id:'c02-value-ranges',
  title:"Which cells have two owners?",
  printCaption:"With value stride 24, neighboring ranges overlap by eight cells. The last 24 cells have no owner. A stride of 32 removes both problems.",
  controls:[{"label":"Value stride","options":["24","32"],"initial":0}],
  height:284,
  render([s],{text,block,rect,line,C}){
    const d=24+8*s,x=i=>97+4.1*i;
    let svg=text(12,18,'Cell',18,C.muted,'start');
    for(let i=0;i<=128;i+=16)svg+=text(x(i),18,i,16,C.muted)+line(x(i),36,x(i),205,C.rule,1);
    for(let i=0;i<4;i++){
      const lo=i*d,hi=lo+31;
      svg+=text(12,57+41*i,'v = '+i,19,C.ink,'start')
        +block(x(lo),40+41*i,32*4.1,34,lo+'–'+hi,i%2?C.teal:C.blue,C.paper,19);
    }
    svg+=text(12,226,'Owners',18,C.ink,'start');
    for(let i=0;i<128;i+=8){
      let count=0;
      for(let v=0;v<4;v++)if(i>=v*d&&i<v*d+32)count++;
      svg+=block(x(i),209,31,34,count,[C.rose,C.mint,C.sand][count],[C.red,C.teal,C.orange][count],18);
    }
    svg+=text(320,267,s?'128 cells with one owner each':'24 shared    ·    80 with one owner    ·    24 unclaimed',19,C.ink,'middle',600);
    return {svg,note:'Each box in the bottom strip counts owners per cell for a group of eight cells. '+(s?'Thread 24 alone owns cell 24.':'Threads 0 and 24 both own cell 24.')};
  }
});

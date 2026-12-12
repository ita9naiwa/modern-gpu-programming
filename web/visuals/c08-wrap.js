GPUFigures.add({
  id:'c08-wrap',full:'ch07-fig03',
  title:'How can tile 8 reuse the slot of tile 4?',
  printCaption:'Tiles 0, 4 and 8 reuse stage 0. The consumer waits with alternating full-barrier parity and the producer uses the opposite empty-barrier parity.',
  controls:[{label:'Tile',min:0,max:11,initial:8}],
  height:267,
  render([k],{grid,block,text,arrow,line,C}){
    const stage=k%4,lap=Math.floor(k/4),phase=lap%2;
    let svg=grid(93,48,4,3,78,61,(r,c,x,y)=>{
      const n=4*r+c;
      return block(x,y,72,53,'t'+n,n===k?C.blue:c===stage?C.sky:C.faint,n===k?C.paper:c===stage?C.blue:C.muted,19);
    });
    for(let i=0;i<3;i++)svg+=text(74,74+i*61,'Lap '+i,17,i===lap?C.blue:C.muted,'end',600);
    for(let j=0;j<4;j++)svg+=text(129+78*j,22,'Slot '+j,16,stage===j?C.blue:C.muted,'middle',600);
    svg+=line(420,20,420,232);
    svg+=text(528,31,'Tile '+k+' → slot '+stage,18,C.ink,'middle',600);
    svg+=text(528,86,'Producer · empty',17,C.muted)+block(457,103,142,39,'Parity '+(1-phase),C.sand,C.orange);
    svg+=text(528,178,'Consumer · full',17,C.muted)+block(457,195,142,39,'Parity '+phase,C.mint,C.teal);
    return {svg,note:k<4?'The first four tiles use different slots. The producer starts with parity 1 so it can acquire the initially empty stages.':
      'Tile '+k+' must wait for the release of tile '+(k-4)+'. Reusing the same slot flips each wait parity. These are software wait values.'};
  }
});

GPUFigures.add({
  id:'c14-dispatch',
  title:'Which tokens arrive at each expert?',
  printCaption:'Rank 2 receives one slice from each sender. Its own slice stays local. The other three move intact across the network.',
  controls:[{label:'Destination rank',min:0,max:3,initial:2}],
  height:323,
  render([r],{text,rect,arrow,C}){
    const ink=[C.blue,C.teal,C.purple,C.orange],fill=[C.sky,C.mint,C.lilac,C.sand];
    let svg=text(154,22,'Before dispatch',22,C.ink,'middle',650)
      +text(486,22,'After dispatch',22,C.ink,'middle',650);
    for(let i=0;i<4;i++){
      const y=95+43*i;
      if(i===0)svg+=text(185,45,'Destination rank',17,C.muted);
      svg+=text(76,y,'Rank '+i,19,ink[i],'end',600)
        +text(564,y,'Rank '+i,19,i===r?C.ink:C.muted,'start',600);
      for(let j=0;j<4;j++){
        const x=88+50*j,z=358+50*j;
        if(i===0)svg+=text(x+22,66,j,17,C.muted)+text(z+22,66,j,17,ink[j]);
        const tile=(left,src,dst)=>rect(left,y-17,44,34,dst===r?ink[src]:fill[src],src===dst?ink[src]:'none',4,2)
          +text(left+22,y,src+'→'+dst,16,dst===r?C.paper:ink[src],'middle',600);
        svg+=tile(x,i,j)+tile(z,j,i);
      }
      svg+=arrow(288,y,352,80+43*r+10*i,ink[i],2.5);
    }
    svg+=text(455,45,'Source rank',17,C.muted)
      +text(320,266,'Each label gives the source → destination.',19,C.ink)
      +text(320,296,'Rank '+r+' keeps '+r+'→'+r+' and receives three other slices.',20,C.ink,'middle',600);
    return {svg,note:'Rows on the left are send buffers. Column '+r+' becomes the receive buffer on rank '+r+'. The outlined diagonal stays local.'};
  }
});

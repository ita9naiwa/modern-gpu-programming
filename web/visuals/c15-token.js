GPUFigures.add({
  id:'c15-token',full:'ch15-fig01',
  title:'How do two experts return one answer?',
  printCaption:'For one scalar output coordinate, weights 0.75 and 0.25 combine expert values 4 and 12 into 6. A shared branch, when present, adds its own contribution separately.',
  steps:['Route','Run experts','Combine'],printStep:2,controls:[{label:'Expert A weight',options:['0.25','0.50','0.75'],initial:2}],height:220,
  render([k],{text,block,arrow,C},s){
    const a=(k+1)/4,b=1-a;
    let svg=block(16,64,112,57,'Token',C.faint,C.ink,20);
    [a,b].forEach((w,i)=>{
      const y=21+92*i,ink=i?C.teal:C.blue;
      svg+=arrow(130,93,180,y+25,ink)
        +block(185,y,138,52,(i?'B':'A')+' · '+w.toFixed(2),i?C.mint:C.sky,ink,19);
      if(s>0)svg+=arrow(329,y+26,367,y+26,ink)+block(371,y,69,52,i?12:4,i?C.mint:C.sky,ink,21);
      if(s===2)svg+=arrow(444,y+26,498,93,ink);
    });
    if(s===2)svg+=block(503,64,116,57,a*4+b*12,C.lilac,C.purple,24);
    svg+=text(320,193,['Top 2 · normalized toy weights','One output coordinate from each expert',a+' × 4 + '+b+' × 12 = '+(a*4+b*12)][s],20);
    return {svg,note:['Both assignments point back to the same original token.','An expert computes its own output. The router weight travels with the assignment.','Restore the token order and sum the weighted contributions. This view isolates the routed branch.'][s]};
  }
});

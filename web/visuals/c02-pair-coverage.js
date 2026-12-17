GPUFigures.add({
  id:'c02-pair-coverage',
  title:"Filling the gaps between pairs",
  printCaption:"Starting copies at 0, 2 and 4 fills both six-slot groups. Each copy reads a pair and a second pair six slots farther along.",
  controls:[{"label":"Copies","options":["1","2","3"],"initial":2}],
  height:248,
  render([k],{text,grid,block,line,C}){
    let svg=text(16,20,'Slot',18,C.muted,'start');
    const colors=[C.blue,C.teal,C.purple];
    for(let j=0;j<12;j++)svg+=text(124+j*44,20,j,18,C.muted);
    for(let r=0;r<3;r++){
      svg+=text(16,61+r*44,'Start '+2*r,18,r<=k?colors[r]:C.muted,'start',600);
      svg+=grid(104,42+r*44,12,1,44,38,(_,j,x,y)=>{
        const on=r<=k&&Math.floor((j%6)/2)===r;
        return block(x,y,40,37,on?j:'',on?colors[r]:C.faint,C.paper,18);
      });
    }
    svg+=text(16,213,'All reads',18,C.ink,'start',600)
      +grid(104,193,12,1,44,40,(_,j,x,y)=>{
        const r=Math.floor((j%6)/2);
        return block(x,y,40,40,j,r<=k?colors[r]:C.faint,r<=k?C.paper:C.muted,18);
      })+line(366,36,366,238,C.ink,1.5,'4 3');
    return {svg,note:(k+1)*4+' of the first 12 slots are covered. '+(k<2?'The next gap starts at '+(2*k+2)+'.':'Repeating the pattern at slot 12 covers the other half of the row.')};
  }
});

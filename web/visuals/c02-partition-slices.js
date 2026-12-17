GPUFigures.add({
  id:'c02-partition-slices',
  title:"Two slices of one buffer",
  printCaption:"Fixing the right tile selects slots 4 through 7. Fixing the bottom-right position within a tile selects slots 3 and 7.",
  controls:[{"label":"Tile","options":["Left","Right"],"initial":1},{"label":"Local index","min":0,"max":3,"initial":3}],
  height:221,
  render([t,i],{grid,text,block,line,C}){
    let svg='';
    for(let k=0;k<2;k++){
      const x=14+318*k,ink=k?C.teal:C.blue;
      svg+=text(x+146,22,k?'Local cell ('+(i%2)+', '+Math.floor(i/2)+')':(t?'Right':'Left')+' tile',21,ink,'middle',650);
      svg+=grid(x,52,4,2,74,53,(r,c,X,Y)=>{
        const j=r+2*c,selected=k?j%4===i:Math.floor(j/4)===t;
        return block(X,Y,68,47,j,selected?ink:C.faint,selected?C.paper:C.muted,22);
      })+line(x+145,43,x+145,160,C.muted,1.5,'4 3')
        +text(x+145,189,k?'One cell per tile':'All four cells in one tile',19,C.ink);
    }
    return {svg,note:'The slices meet at slot '+(4*t+i)+'. Both use the same base pointer.'};
  }
});

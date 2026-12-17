GPUFigures.add({
  id:'c02-zip-modes',
  title:"Regrouping the coordinates of a tile",
  printCaption:"Zipping moves the local column b beside the local row a. Each coordinate keeps its stride, so the last cell still has offset 31.",
  controls:[{"label":"Row","min":0,"max":3,"initial":3},{"label":"Column","min":0,"max":7,"initial":7}],
  height:277,
  render([r,n],{block,text,arrow,rect,C}){
    const a=r%2,b=n%4,c=Math.floor(r/2),d=Math.floor(n/4);
    const data=[a,b,c,d],steps=[1,4,2,16],keys=['a','b','c','d'];
    const x=i=>26+147*i+(i>1?9:0);
    let svg=text(164,19,'Row '+r,19,C.ink,'middle',600)+text(467,19,'Column '+n,19,C.ink,'middle',600);
    for(let i=0;i<4;i++){
      const j=[0,2,1,3][i],ink=i<2?C.blue:C.teal;
      const value=keys[i]+' × '+steps[i]+' = '+data[i]*steps[i];
      svg+=block(x(j),42,137,45,keys[i]+' = '+data[i],ink,C.paper,21)
        +arrow(x(j)+68,92,x(i)+68,153,ink,2.5)
        +block(x(i),158,137,45,value,i<2?C.sky:C.mint,ink,19);
    }
    svg+=text(164,226,'Local offset '+(a+4*b),19,C.blue,'middle',600)
      +text(467,226,'Tile start '+(2*c+16*d),19,C.teal,'middle',600)
      +text(320,260,'Offset = '+(a+4*b)+' + '+(2*c+16*d)+' = '+(r+4*n),20,C.ink,'middle',650);
    return {svg,note:'The logical pairs are (a, c) and (b, d). Zipping gives (a, b) for the cell and (c, d) for the tile.'};
  }
});

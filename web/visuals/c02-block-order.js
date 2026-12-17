GPUFigures.add({
  id:'c02-block-order',
  title:"Which block contributes the next row?",
  printCaption:"In column 0 the blocked layout takes both rows of one block before changing blocks. The raked layout takes the first row of each block in turn. Each panel shows the five local columns of block column 0.",
  controls:[{"label":"Column","min":0,"max":19,"initial":0}],
  height:340,
  render([c],{text,grid,block,rect,C}){
    let svg='';
    for(let k=0;k<2;k++){
      const x=12+322*k;
      const b=k?c%4:Math.floor(c/5),n=k?Math.floor(c/4):c%5;
      svg+=text(x+146,18,k?'Raked':'Blocked',21,C.ink,'middle',650)
        +text(x+146,49,'Column '+c+'    ·    block column '+b,18,C.muted);
      svg+=grid(x,75,5,6,59,38,(r,j,X,Y)=>{
        const i=k?r%3:Math.floor(r/2),a=k?Math.floor(r/3):r%2;
        const ink=[C.blue,C.teal,C.purple][i],tint=[C.sky,C.mint,C.lilac][i];
        return block(X,Y,55,34,30*b+10*i+5*a+j,j===n?ink:tint,j===n?C.paper:ink,19);
      });
      svg+=text(x+146,320,'Local column '+n,18,C.ink);
    }
    return {svg,note:'Each side shows all five local columns of one block column. Each color marks one block. The dark cells form column '+c+' of the full matrix.'};
  }
});

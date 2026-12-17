GPUFigures.add({
  id:'c02-storage-orders',
  title:"Copying one cell between storage orders",
  printCaption:"The value 17 stays in row 2, column 1. Column 1 starts at input slot 4 and row 2 starts at output slot 6.",
  controls:[{"label":"Row","min":0,"max":3,"initial":2},{"label":"Column","min":0,"max":2,"initial":1}],
  height:311,
  render([r,c],{grid,text,block,arrow,C}){
    let svg='';
    for(const [x,src,color,tint] of [[21,true,C.blue,C.sky],[361,false,C.teal,C.mint]]){
      svg+=text(x+128,20,src?'Input · column-major':'Output · row-major',21,color,'middle',700);
      svg+=grid(x,45,3,4,88,46,(i,j,X,Y)=>{
        const selected=i===r&&j===c, run=src?j===c:i===r;
        return block(X,Y,82,40,src?i+4*j:3*i+j,selected?color:run?tint:C.faint,selected?C.paper:run?color:C.muted,22);
      });
      const formula=src?r+' + 4 × '+c+' = '+(r+4*c):'3 × '+r+' + '+c+' = '+(3*r+c);
      svg+=text(x+128,253,formula,22,color,'middle',600);
    }
    svg+=arrow(292,65+r*46,350,65+r*46,C.ink,3)
      +text(320,292,'Cell ('+r+', '+c+')     ·     read slot '+(r+4*c)+'     →     write slot '+(3*r+c),20,C.ink);
    return {svg,note:'The shaded column holds four consecutive inputs. The shaded row holds three consecutive outputs.'};
  }
});

GPUFigures.add({
  id:'c02-column-pairs',
  title:"Splitting a column number into two coordinates",
  printCaption:"Columns 2 and 3 belong to the second pair. The position within each pair starts at zero.",
  controls:[{"label":"Column","min":0,"max":3,"initial":2}],
  height:197,
  render([n],{rect,text,block,arrow,C}){
    let svg=text(15,27,'Column',19,C.muted,'start');
    for(let k=0;k<2;k++){
      const x=119+254*k, color=k?C.teal:C.blue;
      svg+=rect(x,58,241,105,k?C.mint:C.sky,color,8)
        +text(x+120,80,'Pair '+k+'  ·  Thread '+k,19,color,'middle',650);
      for(let i=0;i<2;i++){
        const j=2*k+i,X=x+10+113*i;
        svg+=block(X,8,107,36,j,j===n?color:C.faint,j===n?C.paper:C.ink,21)
          +block(X,102,107,48,'Place '+i,j===n?color:C.paper,j===n?C.paper:color,19);
        if(j===n)svg+=arrow(X+53,45,X+53,66,color,2);
      }
    }
    svg+=text(320,182,'Column '+n+'     →     (place, pair) = ('+n%2+', '+Math.floor(n/2)+')',19,C.ink,'middle',600);
    return {svg,note:'Dividing the column by two gives the pair number. The remainder gives the place in the pair.'};
  }
});

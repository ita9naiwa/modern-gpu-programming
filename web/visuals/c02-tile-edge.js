GPUFigures.add({
  id:'c02-tile-edge',
  title:"The last tile along each axis",
  printCaption:"The 8 by 8 grid reaches beyond 1,000 rows and 500 columns. Block (7,7) has 104 valid rows and 52 valid columns.",
  controls:[{"label":"Block row","min":0,"max":7,"initial":7},{"label":"Block column","min":0,"max":7,"initial":7}],
  height:300,
  render([r,c],{grid,text,rect,line,C}){
    const h=r===7?104:128,w=c===7?52:64;
    let svg=text(145,21,'Block grid',21,C.ink,'middle',650)
      +grid(28,48,8,8,29,29,(i,j,x,y)=>{
        const on=i===r&&j===c;
        return rect(x,y,26,26,C.rose,'none',2)+rect(x,y,j===7?21:26,i===7?21:26,on?C.teal:C.mint,'none',2)
          +(on?rect(x-1,y-1,28,28,'none',C.ink,2,2):'');
      });
    svg+=text(451,21,'Block ('+r+', '+c+')',21,C.ink,'middle',650)
      +rect(308,48,292,165,C.rose,'none',3)
      +rect(308,48,292*w/64,165*h/128,C.mint,'none',3)
      +text(308+146*w/64,48+82*h/128,h+' × '+w,21,C.teal,'middle',650)
      +text(454,244,(h*w).toLocaleString('en-US')+' valid cells',20,C.teal,'middle',600)
      +text(454,276,(8192-h*w).toLocaleString('en-US')+' skipped',18,C.red);
    return {svg,note:'The block starts at row '+128*r+', column '+64*c+'. Pink marks cells outside the matrix.'};
  }
});

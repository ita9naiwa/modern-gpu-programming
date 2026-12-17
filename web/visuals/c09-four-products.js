GPUFigures.add({
  id:'c09-four-products',
  title:'Which products contribute to C[70, 5]?',
  printCaption:'Only four products contribute to the cell in row 70, column 5. The first tile contributes 17 and the second adds 53, giving 70 at K = 128.',
  controls:[{label:'Reduction length K', options:['64','128'],initial:1}],
  height:339,
  render([both],{rect,line,text,arrow,C}){
    let svg='';
    ['K position','A row 70','B column 5','Product','Tile sum'].forEach((s,i)=>{
      svg+=text(14,[54,94,135,183,254][i],s,18,C.muted,'start',600);
    });
    for(let t=0;t<2;t++){
      const x=130+252*t, active=!t||both;
      const color=active?(t?C.teal:C.blue):C.muted, fill=active?(t?C.mint:C.sky):C.faint;
      svg+=rect(x,4,240,201,fill)
        +text(x+120,24,active?'Tile '+t+'   ·   K '+64*t+'–'+(64*t+63):'Outside K = 64',19,color,'middle',650);
      for(let j=0;j<2;j++){
        const cx=x+60+j*120, a=2*t+j+1,b=a+4;
        svg+=text(cx,54,t*64+j,19,color,'middle',600);
        if(!active)continue;
        svg+=rect(cx-43,75,86,78,C.paper)+text(cx,94,a,22,C.ink)
          +text(cx,135,b,22,C.ink)+text(cx-26,135,'×',20,C.muted)
          +line(cx-42,158,cx+42,158,color,2)+text(cx,183,a*b,23,color,'middle',700)
          +arrow(cx,208,cx+(j?-33:33),232,color,2);
      }
      if(active){
        svg+=rect(x+36,236,168,36,color)
          +text(x+120,254,t?'21 + 32 = 53':'5 + 12 = 17',20,C.paper,'middle',600);
      }
    }
    svg+=line(12,286,622,286,C.rule)
      +text(320,312,'C[70, 5]   =   '+(both?'17 + 53   =   70':'17'),23,C.ink,'middle',700);
    return {svg,note:both?'The two tiles contribute to the same output cell. A result of 53 means the first contribution was lost.':'Positions 2–63 contribute zero. With just one tile, restarting the sum at each tile still gives the right answer.'};
  }
});

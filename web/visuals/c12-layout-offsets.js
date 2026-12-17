GPUFigures.add({
  id:'c12-layout-offsets',
  title:'What changes when a 2 × 4 tile switches strides?',
  printCaption:'Logical index 5 selects row 1, column 2 in both layouts. That cell moves from offset 5 to offset 6 when the column stride changes from two to one.',
  controls:[{label:'Logical index',min:0,max:7,initial:5}],
  height:234,
  render([i],{grid,text,rect,C}){
    const r=i%2,c=Math.floor(i/2);
    let svg=text(320,22,'Index '+i+'    →    row '+r+', column '+c,22,C.ink,'middle',700);
    for(const [j,title,color,fill] of [[0,'Colex index',C.blue,C.sky],[1,'Strides (1, 2)',C.teal,C.mint],[2,'Strides (4, 1)',C.purple,C.lilac]]){
      const left=38+210*j;
      svg+=text(left+81,62,title,19,color,'middle',700);
      for(let k=0;k<4;k++)svg+=text(left+19+41*k,94,k,17,C.muted);
      for(let k=0;k<2;k++)svg+=text(left-16,129+40*k,k,17,C.muted);
      svg+=grid(left,111,4,2,41,40,(a,b,x,y)=>{
        const v=j===2?4*a+b:a+2*b, selected=a===r&&b===c;
        return rect(x,y,38,36,selected?color:fill,'none',4)
          +text(x+19,y+18,v,20,selected?C.paper:color,'middle',650);
      });
      svg+=text(left+81,212,j?'Offset '+(j===1?i:4*r+c):'Index '+i,19,color,'middle',650);
    }
    return {svg,note:'The row and column labels are the same in all three grids. The first layout stores columns contiguously. The second stores rows contiguously.'};
  }
});

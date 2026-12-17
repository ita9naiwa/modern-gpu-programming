GPUFigures.add({
  id:'c02-input-fragments',
  title:"Which input values belong to a lane?",
  printCaption:"Lane 0 holds values from two rows of A and one row of B at the same four positions along K. The second pair of columns starts eight columns after the first.",
  controls:[{"label":"Lane","min":0,"max":31,"initial":0}],
  height:375,
  render([lane],{grid,text,rect,line,C}){
    const i=Math.floor(lane/4),j=2*(lane%4);
    let svg=text(320,20,'Lane '+lane+'     ·     k = '+[j,j+1,j+8,j+9].join(', '),21,C.ink,'middle',650);
    for(let b=0;b<2;b++){
      const x=14+b*319,ink=b?C.teal:C.blue;
      svg+=text(x+143,59,b?'B   (n, k)':'A   (m, k)',20,ink,'middle',650);
      for(let c=0;c<16;c++){
        if(c%8===j)svg+=text(x+17+c*18,89,c+'–'+(c+1),17,ink,'middle',600);
      }
      svg+=grid(x,107,16,b?8:16,18,14,(r,c,X,Y)=>{
        const row=r%8===i,col=Math.floor((c%8)/2)===lane%4;
        return rect(X,Y,16,12,row&&col?ink:row||col?(b?C.mint:C.sky):C.faint,'none',2);
      })+line(x+143,101,x+143,b?223:332,C.muted,1,'4 3');
    }
    svg+=text(156,353,'Rows '+i+' and '+(i+8)+'    ·    8 values',19,C.blue,'middle',600)
      +text(476,248,'Row '+i+'    ·    4 values',19,C.teal,'middle',600)
      +text(476,295,'B offsets   ·   n + 8k',19,C.ink)
      +text(476,330,[j,j+1,j+8,j+9].map(k=>i+8*k).join(', '),20,C.teal,'middle',650);
    return {svg,note:'Dark cells belong to lane '+lane+'. The row comes from the quotient of '+lane+' divided by four. The remainder selects the column pair in each half.'};
  }
});

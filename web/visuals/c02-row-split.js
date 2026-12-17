GPUFigures.add({
  id:'c02-row-split',
  title:"Why a row step can go backwards",
  printCaption:"Cell (2,1) selects index 7 in the second column of A. Its offset is 10. Each pair of rows in the view draws from a different column of A.",
  controls:[{"label":"Row","min":0,"max":3,"initial":2},{"label":"Column","min":0,"max":2,"initial":1}],
  height:337,
  render([m,n],{text,grid,block,arrow,C}){
    const j=m*3+n,offset=i=>8*(i%6)+2*Math.floor(i/6);
    const cell=(x,y,i,v,w,h)=>{
      const color=i<6?C.blue:C.teal;
      return block(x,y,w-4,h-4,v,i===j?color:i<6?C.sky:C.mint,i===j?C.paper:color,20);
    };
    let svg=text(320,17,'Cell ('+m+', '+n+')     →     index '+j+'     →     offset '+offset(j),21,C.ink,'middle',650);
    svg+=text(97,60,'Index B(m, n)',19,C.ink,'middle',600)
      +text(320,60,'Offsets in A',19,C.ink,'middle',600)
      +text(543,60,'Offset A(B(m, n))',19,C.ink,'middle',600);
    for(let k=0;k<2;k++){
      svg+=grid(12+446*k,104,3,4,58,43,(r,c,x,y)=>{
        const i=r*3+c;
        return cell(x,y+(r>=2?6:0),i,k?offset(i):i,58,43);
      });
    }
    svg+=grid(248,84,2,6,74,37,(r,c,x,y)=>cell(x,y,r+6*c,offset(r+6*c),74,37))
      +arrow(192,191,238,191,C.muted,2)+arrow(402,191,448,191,C.muted,2);
    svg+=text(320,318,'Column '+n+' of the view     ·     '+[0,1,2,3].map(r=>offset(r*3+n)).join('   →   '),19,C.ink);
    return {svg,note:'In column '+n+' the first step adds 24. Changing columns in A then brings the offset back by 22 slots before the last step adds 24 again.'};
  }
});

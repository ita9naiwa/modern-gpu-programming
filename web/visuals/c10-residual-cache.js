GPUFigures.add({
  id: 'c10-residual-cache',
  title: 'Where does thread 0 keep the residual?',
  printCaption: 'Thread 0 stores the rounded sum for the caller and keeps a copy in registers. Its square contributes to the row reduction before the second loop reuses the copy.',
  controls: [{label:'Column',options:['0','1','2','3','4'],initial:0}],
  height: 316,
  render([j], {text, block, arrow, line, dot, C}) {
    const v = [3,4,0,0,0][j], lanes = [102,310,529];
    let svg = text(18,23,'Loop 1',19,C.ink,'start',650)
      +block(234,3,152,40,'hq = '+v,C.sky,C.blue,21)
      +line(310,43,310,56,C.ink,2)+dot(310,56,3)
      +line(lanes[0],56,lanes[2],56,C.ink,2);
    const traces = [
      ['rH_tmp['+j+']','mH[0, '+j+']','Caller',C.orange,C.sand],
      ['rH_cache[0, '+j+']','In registers','',C.blue,C.sky],
      ['hf × hf = '+v*v,'local_sq','Row reduction',C.teal,C.mint]
    ];
    traces.forEach(([src,dest,label,color,fill],i)=>{
      const x=lanes[i];
      svg+=arrow(x,56,x,76,color,2)
        +block(x-94,78,188,40,src,fill,color,20);
      if(i===1) {
        svg+=arrow(x,118,x,260,color,2.5)
          +block(x-91,150,182,38,dest,C.paper,color,19);
      } else {
        svg+=arrow(x,118,x,148,color,2)
          +block(x-94,150,188,40,dest,fill,color,20)
          +text(x,213,label,19,color,'middle',650);
      }
    });
    svg+=arrow(529,231,529,260,C.teal,2.5)
      +text(18,285,'Loop 2',19,C.ink,'start',650)
      +block(132,262,492,44,'y[0, '+j+']  =  '+v+' × rstd × w['+j+']',C.faint,C.ink,21);
    return {svg,note:'The block reduces the local sums to compute rstd. The 4,096-column row spans two tiles. All five example columns belong to thread 0 in tile 0.'};
  }
});

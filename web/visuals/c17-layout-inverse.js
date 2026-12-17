GPUFigures.add({
  id:'c17-layout-inverse',
  title:'How does the same cell identify two hardware slots?',
  printCaption:'Thread 40 holds element 40 on its first pass. The vectorized store needs the same cell in thread 5 of warp 0. The destination layout maps that slot back to element 40.',
  controls:[{label:'Element',options:['0','9','40','129'],initial:2}],
  height:268,
  render([choice],{text,block,rect,arrow,C}){
    const e=[0,9,40,129][choice];
    const src=e%128,dst=Math.floor(e/8),a=Math.floor(e/128),b=e%8;
    const loc=t=>'Warp '+Math.floor(t/32)+'   lane '+(t%32);
    let svg=text(120,17,'Source slot',20,C.blue,'middle',700)
      +text(520,17,'Destination slot',20,C.teal,'middle',700);
    for(const [x,t,s,ink,tint] of [[18,src,a,C.blue,C.sky],[418,dst,b,C.teal,C.mint]]){
      svg+=rect(x,39,204,129,tint,ink,7)
        +text(x+102,65,loc(t),20,ink,'middle',600)
        +text(x+102,97,'Thread '+t,20,ink);
      for(let i=0;i<8;i++)svg+=block(x+7+i*24,122,21,31,i===s?i:'',i===s?ink:C.paper,C.paper,17);
    }
    svg+=block(260,72,120,60,'Cell '+e,C.sand,C.orange,22)
      +arrow(222,102,257,102,C.blue,3)+arrow(418,102,383,102,C.teal,3)
      +text(121,193,src+' + 128 × '+a+' = '+e,19,C.blue,'middle',600)
      +text(519,193,'8 × '+dst+' + '+b+' = '+e,19,C.teal,'middle',600)
      +arrow(110,231,528,231,C.ink,2.5)
      +text(320,251,'Convert from source to destination',18,C.ink);
    const cost=src===dst?'stays in the same thread':Math.floor(src/32)===Math.floor(dst/32)?'changes lanes within one warp':'crosses warps';
    return {svg,note:'The boxes number each thread’s eight slots from zero. To convert element '+e+', invert the destination mapping. This element '+cost+'.'};
  }
});

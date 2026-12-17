GPUFigures.add({
  id:'c17-thread-stride',
  title:'Which thread fetches element 9?',
  printCaption:'The same BF16 array admits two assignments. Thread 1 owns element 9 in the left layout. In the right layout thread 9 owns it and reads element 137 on the next pass.',
  controls:[{label:'Element',options:['0','9','40','129','905'],initial:1}],
  height:375,
  render([choice],{text,rect,block,line,C}){
    const e=[0,9,40,129,905][choice];
    let svg=line(320,6,320,318);
    for(const [x,wide,ink,tint] of [[0,true,C.blue,C.sky],[320,false,C.teal,C.mint]]){
      const owner=wide?Math.floor(e/8):e%128;
      svg+=text(x+160,21,wide?'Eight together':'One per pass',22,ink,'middle',700);
      const threads=[...new Set([0,1,9,owner])].sort((a,b)=>a-b);
      const dx=threads.length===4?73:96;
      const offset=x+160-threads.length*dx/2;
      threads.forEach((t,j)=>{
        const X=offset+dx*j;
        svg+=text(X+dx/2,57,'T'+t,19,t===owner?ink:C.muted,'middle',650);
        if(wide)svg+=rect(X+3,77,dx-6,236,t===owner?tint:C.faint,t===owner?ink:C.rule,6);
        for(let k=0;k<8;k++){
          const n=wide?t*8+k:t+128*k,Y=78+29.5*k,hit=n===e;
          if(!wide||hit) svg+=rect(X+4,Y,dx-8,27,hit?C.orange:t===owner?tint:C.faint,'none',4);
          svg+=text(X+dx/2,Y+13,n,19,hit?C.paper:t===owner?ink:C.muted,'middle',hit?700:500);
        }
      });
      svg+=text(x+160,346,wide?'Stride 1   ·   2 bytes':'Stride 128   ·   256 bytes',19,ink,'middle',600);
    }
    return {svg,note:'Each column lists the eight elements of one thread. Element '+e+' belongs to thread '+Math.floor(e/8)+' on the left and thread '+(e%128)+' on the right. Only selected threads are shown.'};
  }
});

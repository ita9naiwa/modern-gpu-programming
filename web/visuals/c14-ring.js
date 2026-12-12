GPUFigures.add({
  id:'c14-ring',full:'ch12-fig01',
  title:'Where is chunk 0 after each hop?',
  printCaption:'Chunk 0 accumulates 1 + 10 + 100 + 1000 at GPU 3 in three hops. The next three hops copy the completed sum without adding again.',
  controls:[{label:'Hop',min:0,max:6,initial:3}],height:241,
  render([s],{text,block,arrow,path,C}){
    const sums=[1,11,111,1111],current=s%4;
    let svg=text(320,21,s>3?'All-gather  ·  copy the sum':'Reduce-scatter  ·  add one term',20);
    for(let i=0;i<4;i++){
      const x=20+i*154,active=i===current,done=s>=3&&(i===3||i<s-3);
      let value=done?1111:active?sums[s]:i>s?10**i:'–';
      svg+=text(x+65,66,'GPU '+i,18,C.muted)
        +block(x,90,129,51,value,done?C.mint:active?C.sky:C.faint,done?C.teal:active?C.blue:C.muted,23);
      if(s&&current===i){
        if(i)svg+=arrow(x-22,116,x-3,116,s>3?C.teal:C.blue,3);
        else svg+=path('M547 143 V164 H85',C.teal,3)+arrow(85,164,85,143,C.teal,3);
      }
    }
    svg+=block(20,183,591,44,!s?'Start at GPU 0':s<=3?sums[s-1]+' + '+10**s+' = '+sums[s]:s-2+' GPUs hold 1111',s>3?C.mint:C.sky);
    return {svg,note:s<4?'Only chunk 0 is shown. A dash means this GPU has passed its contribution onward. The other three chunks travel in parallel.':'The completed chunk travels from GPU 3 back around the ring. After hop 6 all four GPUs have it.'};
  }
});

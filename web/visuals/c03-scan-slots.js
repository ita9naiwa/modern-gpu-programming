GPUFigures.add({
  id:'c03-scan-slots',
  title:'Which output positions belong to each input?',
  printCaption:'Lane 4 has two earlier passes. Its exclusive sum gives slot 2, and its inclusive sum gives the next free slot, 3. Lanes 5 and 6 leave that slot for lane 7.',
  controls:[{label:'Input',options:['Pass flags','Output lengths'],initial:0}],
  height:312,
  render([mode],{text,block,arrow,C}){
    const a=mode?[2,5,1,4]:[0,1,1,0,1,0,0,1];
    const n=a.length,total=a.reduce((s,v)=>s+v,0);
    const color=[C.blue,C.teal,C.orange,C.purple];
    const span=480/n,cell=480/total;
    let svg='';
    ['Lane','Input','Inclusive','Exclusive','Slot'].forEach((v,r)=>{
      svg+=text(14,[22,64,108,152,252][r],v,20,C.ink,'start',600);
    });
    let prefix=0,rank=0;
    a.forEach((len,i)=>{
      const x=144+i*span,ink=len?color[rank]:C.muted;
      svg+=text(x+span/2,22,i,19,ink,'middle',650)
        +block(x+2,44,span-4,40,len,len?ink:C.faint,len?C.paper:C.muted,21)
        +block(x+2,134,span-4,36,prefix,C.faint,ink,20)
        +text(x+span/2,108,prefix+len,20,ink);
      if(len){
        const left=144+prefix*cell;
        svg+=arrow(x+span/2,171,left+cell*len/2,227,ink,2.5);
        for(let j=0;j<len;j++)
          svg+=block(left+j*cell+1,232,cell-2,40,prefix+j,ink,C.paper,20);
        svg+=text(left+cell*len/2,294,'L'+i,18,ink,'middle',650);
        prefix+=len;
        rank++;
      }
    });
    return {svg,note:mode?'Lane 1 writes five values starting at slot 2. Its inclusive sum is 7, the first slot available to lane 2.':'A zero leaves the prefix unchanged. Only lanes with a 1 write to the output.'};
  }
});

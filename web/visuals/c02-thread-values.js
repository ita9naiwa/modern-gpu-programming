GPUFigures.add({
  id:'c02-thread-values',
  title:'What changes when two threads divide eight values?',
  printCaption:'The same eight cells can be split into even and odd addresses or two contiguous runs. Each thread owns four values in either layout.',
  controls:[{label:'Thread',options:['0','1'],initial:0}],
  height:220,
  render([t],{block,text,grid,C}) {
    let svg=text(14,18,'Offset',17,C.muted,'start');
    for(let i=0;i<8;i++)svg+=text(154+61*i,18,i,18,C.muted);
    ['t + 2v','4t + v'].forEach((label,k)=>{
      const y=44+k*69;
      svg+=text(14,y+27,label,20,C.ink,'start',600,true);
      svg+=grid(126,y,8,1,61,50,(_,j,x)=>{
        const owner=k?Math.floor(j/4):j%2, v=k?j%4:Math.floor(j/2);
        return block(x,y,56,53,owner===t?'v'+v:'–',owner===t?(k?C.teal:C.blue):C.faint,owner===t?C.paper:C.muted);
      });
    });
    svg+=text(320,196,'Thread '+t+'   ·   four local values, v0 through v3',18,C.ink);
    return {svg,note:'The first layout gives thread '+t+' every other cell. The second packs its four values together, which makes one aligned vector load possible for FP32.'};
  }
});

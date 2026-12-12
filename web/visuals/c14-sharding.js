GPUFigures.add({
  id:'c14-sharding',
  title:'What still has a full copy on every rank?',
  printCaption:'At eight ranks, ZeRO-2 shards gradients and optimizer state while retaining full weights. Its persistent model state averages 3.75 bytes per parameter per rank.',
  controls:[{label:'Ranks',options:['2','4','8','16'],initial:2}],steps:['DDP','ZeRO-1','ZeRO-2','ZeRO-3'],printStep:2,height:246,
  render([k],{text,rect,block,C},s){
    const n=2**(1+k);
    let total=0,svg='';
    [2,2,12].forEach((bytes,i)=>{
      let part=s>=3-i, b=part?bytes/n:bytes,y=20+54*i;
      total+=b;
      svg+=text(20,y+18,['Weights','Gradients','Optimizer'][i],18,C.ink,'start')+rect(131,y,336,36,C.faint)
        +rect(131,y,28*b,36,part?C.teal:C.blue,'none',1)+text(615,y+18,(part?bytes+' / '+n+' = ':'')+b+' B',17,C.ink,'end');
    });
    svg+=block(19,191,600,42,'Per rank  ·  '+total+' B per parameter  ·  '+(7*total)+' GB for 7B',C.sky,C.blue);
    return {svg,note:'Blue denotes replicated state and green denotes a shard. The 12 optimizer bytes include the FP32 master weight. Activations and temporary buffers are separate.'};
  }
});

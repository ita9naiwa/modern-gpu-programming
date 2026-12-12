GPUFigures.add({
  id:'c04-proxies',full:'ch03-fig03',
  title:'Who last wrote the shared tile?',
  printCaption:'After generic stores, all writers issue a proxy fence. A CTA barrier gathers the writers before the elected thread issues the TMA store.',
  controls:[{label:'Direction',options:['TMA to threads','Threads to TMA'],initial:1}],
  steps:['Write','Order','Read'],printStep:2,height:220,
  render([dir],{block,text,arrow,line,C},step) {
    const a=dir?'Threads':'TMA', b=dir?'TMA':'Threads';
    let svg=block(12,67,140,59,a,C.sky,C.blue,21)+block(490,67,138,59,b,step===2?C.mint:C.faint,step===2?C.teal:C.muted,21);
    svg+=text(82,42,'Writer',17,C.muted)+text(559,42,'Reader',17,C.muted);
    svg+=arrow(154,97,220,97,C.blue,3);
    svg+=block(222,67,195,59,'Shared tile',C.sky,C.blue,20);
    if(step===2)svg+=arrow(420,97,488,97,C.teal,3);
    else svg+=line(454,76,454,118,C.orange,4);
    svg+=text(320,166,[
      dir?'st.shared':'TMA load into shared memory',
      dir?'fence.proxy.async.shared::cta   →   bar.sync':'mbarrier completion   →   successful wait',
      dir?'One thread issues the TMA store':'Waiting threads can read the data'
    ][step],19,C.ink,'middle',600);
    return {svg,note:(dir?[
      'Several threads may write the tile through the generic proxy. A TMA store will read it through the async proxy.',
      'Every writer orders its own writes with a proxy fence. A CTA barrier then brings those writers together with the issuer.',
      'The async read may now start. Wait for the engine to finish reading before reusing this shared buffer.'
    ]:[
      'The TMA engine writes the tile asynchronously. Issuing the load does not make the destination ready.',
      'When arrivals and transaction bytes are satisfied, the phase completes. Consumers wait on that phase.',
      'A successful acquire wait makes the completed writes visible to the waiting threads. They may now load from shared memory.'
    ])[step]};
  }
});

GPUFigures.add({
  id:'c12-epilogue',
  title:'Why are both a fence and a barrier needed?',
  printCaption:'K2a epilogue writers store through the generic proxy and issue a proxy fence. After the writers rendezvous, warp 0 issues the TMA store.',
  steps:['Fill','Fence','Meet','Issue'],printStep:3,controls:[],height:238,
  render([],{block,text,line,arrow,C},s){
    let svg='';
    ['SMEM writes','Proxy fence','Barrier','TMA store'].forEach((v,i)=>svg+=text(89+154*i,22,v,17,i<=s?C.ink:C.muted));
    for(let i=0;i<3;i++){
      let y=48+47*i;
      svg+=block(22,y,133,37,'Writer '+i,C.sky,C.blue);
      if(s>0)svg+=arrow(161,y+19,189,y+19,C.blue)+block(194,y,98,37,'Fence',C.mint,C.teal);
      if(s>1)svg+=arrow(300,y+19,388,y+19,C.teal);
    }
    if(s>1)svg+=line(396,44,396,184,C.purple,6);
    if(s>2)svg+=arrow(406,114,480,114,C.purple)+block(488,92,126,43,'Warp 0',C.lilac,C.purple);
    svg+=text(320,210,['Line 1031','Line 1033','Line 1037','Lines 1040–1041'][s],18,C.muted);
    return {svg,note:['Three representative writers fill different parts of the same shared tile.','Each writer orders its generic writes for the async proxy. A fence alone does not wait for peers.','The CTA barrier joins the epilogue writers after their fences.','Warp 0 can now start the asynchronous transfer. Completion of that transfer is a separate event.'][s]};
  }
});

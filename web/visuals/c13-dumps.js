GPUFigures.add({
  id:'c13-dumps',
  title:'Did these two kernels use the same copy path?',
  printCaption:'In the chapter dumps, Triton K3 uses cp.async while Triton K4 uses TMA. Static opcode counts describe the compiled examples and do not measure runtime.',
  controls:[{label:'Pair',options:['Triton','Helion','cuTile'],initial:0}],height:225,
  render([p],{text,rect,block,C}){
    const pairs=[[[0,'cp.async'],[12,'TMA']],[[16,'TMA'],[2,'Both']],[[16,'TMA'],[10,'TMA']]];
    let svg=text(22,23,'Static UTMA instructions in SASS',19,C.ink,'start');
    pairs[p].forEach(([count,route],i)=>{
      const y=51+70*i;
      svg+=text(20,y+20,i?'Attention':'GEMM',18,C.muted,'start')+rect(126,y,290,40,C.faint)
        +(count?rect(126,y,290*count/16,40,i?C.teal:C.blue):'')+text(450,y+20,count,21)
        +block(485,y,132,40,route,i?C.mint:C.sky,i?C.teal:C.blue);
    });
    svg+=text(320,197,['Same tool, different transfer instructions','Both = TMA and cp.async','Both dumps use TMA'][p],18,C.muted);
    return {svg,note:'Each bar counts occurrences in one compiled dump. Loop trips, executed bytes and elapsed time cannot be inferred from its length.'};
  }
});

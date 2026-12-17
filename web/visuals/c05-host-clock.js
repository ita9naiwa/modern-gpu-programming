GPUFigures.add({
  id: 'c05-host-clock',
  title: 'When does the timer stop?',
  printCaption: 'Python returns at 0.1 ms. Waiting for the GPU result extends the measured interval to 8 ms including dispatch.',
  controls:[{label:'Stop timer',options:['At return','After synchronization'],initial:0}],
  height:219,
  render([sync],{text,block,rect,line,dot,C}){
    const end=sync?604:267;
    let svg=text(18,21,'Host timer',21,C.ink,'start',650)+text(621,21,'Elapsed '+(sync?'8':'0.1')+' ms',21,C.blue,'end',650)
      +rect(118,51,end-118,102,C.sky)
      +text(18,78,'Python',19,C.ink,'start',600)
      +block(118,60,149,36,'Queue work',C.blue,C.paper,19)
      +block(271,60,333,36,sync?'Wait for completion':'Free to run other code',sync?C.sand:C.faint,sync?C.orange:C.muted,19)
      +text(18,128,'Stream',19,C.ink,'start',600)
      +block(211,110,393,36,'GPU work',C.teal,C.paper,19);
    for(const [x,label] of [[118,'0'],[267,'0.1 ms'],[604,'8 ms']])
      svg+=line(x,49,x,157,x===end?C.blue:C.muted,x===end?2:1,'4 3')
        +text(x,173,label,18,x===end?C.blue:C.ink,'middle',600);
    svg+=dot(end,49,5,C.blue)+text(320,204,'Time from call start  ·  schematic, not to scale',17,C.muted);
    return {svg,note:sync?'The end of the measurement depends on GPU completion. A device-wide wait can include other streams.':'The host timer stops with 7.9 ms still to go before the result is available.'};
  }
});

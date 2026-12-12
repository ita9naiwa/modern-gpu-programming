GPUFigures.add({
  id:'c12-stream',
  title:'Does the reader wait for the writer?',
  printCaption:'Submitting the CuTe launch on the active PyTorch stream orders the read after the write. Independent streams need an explicit dependency for the same guarantee.',
  controls:[{label:'Stream',options:['Same','Independent','Event wait'],initial:0}],height:217,
  render([mode],{text,block,arrow,line,C}){
    const x=mode===1?234:398, y=mode?113:46;
    let svg=text(22,69,'Torch',18,C.ink,'start')+text(22,136,'Other',18,C.muted,'start')
      +line(107,69,604,69)+line(107,136,604,136)
      +block(112,46,226,46,'Write X',C.sky,C.blue,20)
      +block(x,y,198,46,'Read X',mode===1?C.rose:C.mint,mode===1?C.red:C.teal,20)
      +arrow(109,187,600,187,C.muted)+text(105,187,'Time',16,C.muted,'end');
    if(mode!==1)svg+=arrow(341,69,393,y+23,C.teal,3);
    else svg+=line(234,96,338,96,C.red,3);
    return {svg,note:['The same stream serializes the two operations even if the host submits them back to back.','Here the read can start before the write finishes. Sharing a pointer alone gives no ordering guarantee.','Record an event after the write. Make the other stream wait for that event before reading X.'][mode]};
  }
});

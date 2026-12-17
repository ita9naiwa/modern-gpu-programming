GPUFigures.add({
  id:'c08-release-cursor',
  title:'Which slot can the consumer release after a WGMMA wait?',
  printCaption:'After tile 4 issues in slot 0, wait_group(2) covers tiles 0 through 2. The consumer can release slot 2 while tiles 3 and 4 may still be in flight.',
  controls:[{label:'Last tile issued',min:0,max:11,initial:4},{label:'Batches allowed in flight',min:0,max:3,initial:2}],
  height:329,
  render([k,n],{text,block,rect,arrow,C}){
    const safe=k-n;
    let svg=text(320,21,'After wait_group('+n+')',22,C.ink,'middle',650);
    for(let i=0;i<4;i++){
      const x=16+i*153;
      const tile=k-((k-i+4)%4);
      const release=tile>=0&&tile===safe, held=tile>=0&&tile>safe;
      const fg=release?C.teal:held?C.orange:C.muted;
      svg+=text(x+74,94,'Slot '+i,19,C.ink,'middle',600);
      svg+=rect(x,117,147,87,release?C.mint:held?C.sand:C.faint,fg,5,release?2.5:1);
      svg+=text(x+74,142,tile<0?'—':'Tile '+tile,22,fg,'middle',650);
      svg+=text(x+74,181,tile<0?'Unused':held?'Hold':release?'Release':'Released',18,fg,'middle',600);
      if(tile===k)svg+=text(x+74,53,'Just issued',18,C.blue,'middle',650)+arrow(x+74,66,x+74,80,C.blue);
      if(release)svg+=arrow(x+74,232,x+74,207,C.teal)+text(x+74,252,'Safe to free',18,C.teal,'middle',650);
    }
    const summary=safe<0?'No batch has to be complete yet.':
      'Tile '+safe+' is complete. Release slot '+(safe%4)+' on lap '+Math.floor(safe/4)+'.';
    svg+=block(12,279,616,40,summary,safe<0?C.sand:C.mint,safe<0?C.orange:C.teal,20);
    return {svg,note:'Each tile has one batch. '+(safe<0?'The wait can return before any of the issued batches finish.':
      n===0?'A zero limit waits for every issued batch.':'The wait covers every batch through tile '+safe+'. '+(n===1?'The newest batch may still be reading its inputs.':'The newest '+n+' batches may still be reading their inputs.'))};
  }
});

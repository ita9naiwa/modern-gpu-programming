GPUFigures.add({
  id:'c16-down-chunks',
  title:'How can one output row use a finished chunk?',
  printCaption:'Once all 37 producers of chunk 0 publish, a CTA can multiply the first 3,584 columns of its output row by that chunk. It writes the result after all four contributions.',
  controls:[{label:'Ready chunks in order',min:0,max:4,initial:1}],
  height:325,
  render([ready],{text,rect,block,line,arrow,C}){
    let svg=text(16,21,'148 producer CTAs',20,C.ink,'start',700)
      +text(621,21,'14,336 SwiGLU values',20,C.ink,'end',700);
    for(let j=0;j<4;j++){
      const x=14+154*j, active=j<ready;
      const ink=active?C.teal:C.muted;
      svg+=text(x+75,60,'CTAs '+j*37+'–'+(j*37+36),18,ink,'middle',600)
        +block(x,80,149,37,active?'37 of 37':'< 37',active?C.teal:C.faint,active?C.paper:C.muted,19)
        +text(x+75,139,'Chunk '+j,18,ink,'middle',600);
      if(active)svg+=arrow(x+75,156,x+75,182,C.teal,2.5);
       svg+=rect(x,191,149,50,active?C.sky:C.faint);
      svg+=text(x+75,216,(j*3584).toLocaleString('en-US')+'–'+(j*3584+3583).toLocaleString('en-US'),17,active?C.blue:C.muted,'middle',600);
    }
    svg+=text(320,264,'Column ranges in one row of W₂',19,C.ink,'middle',600)
      +text(320,301,ready===4?'Four contributions complete. Write the row.':ready===0?'No chunk is ready for this row.':ready+' of 4 contributions available for this row',20,ready===4?C.teal:C.blue,'middle',700);
    return {svg,note:'Each counter belongs to a group of 37 producers. All 148 CTAs consume ready chunks for their own rows. The example shows chunks becoming ready in index order.'};
  }
});

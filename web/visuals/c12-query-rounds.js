GPUFigures.add({
  id:'c12-query-rounds',
  title:'How many query tiles fit in each round of K6?',
  printCaption:'Each segment represents four SMs, with one resident CTA per SM. At 4,096 tokens, all 148 CTAs process three query tiles apiece. Only 68 have a fourth tile.',
  controls:[{label:'Tokens',min:1024,max:4096,step:256,initial:4096}],
  height:316,
  render([s],{text,rect,line,C}){
    const tiles=s/256*8*4, ctas=Math.min(tiles,148);
    let svg=text(18,23,'4 batches × 8 heads × '+s/256+' tiles',20,C.ink,'start',650)
      +text(622,23,tiles+' tiles on '+ctas+' CTAs',20,C.blue,'end',700);
    const left=119, width=444;
    svg+=text(left,61,'SM 0',17,C.muted,'start')
      +text(left+width,61,'SM 147',17,C.muted,'end')
      +text(619,61,'Tiles',17,C.muted,'end');
    for(let round=0;round<4;round++){
      const y=83+44*round;
      const count=Math.min(148,Math.max(0,tiles-148*round));
      const color=count===148?C.blue:count?C.teal:C.muted;
      svg+=text(14,y+15,'Round '+(round+1),19,color,'start',600)
        +rect(left,y,width,30,C.faint,C.rule,2)
        +text(619,y+15,count,19,color,'end',700);
      if(count)svg+=rect(left,y,count*3,30,color,'none',2);
      for(let j=4;j<148;j+=4)svg+=line(left+j*3,y,left+j*3,y+30,C.paper,1);
    }
    svg+=line(14,259,626,259,C.rule)
      +text(320,287,tiles+' ÷ 148 = '+(tiles/148).toFixed(2)+' rounds averaged over all SMs',20,C.ink,'middle',650);
    return {svg,note:'Each segment represents four SMs in an equal-time model. '+(tiles<148?(148-tiles)+' SMs get no tile.':'The last '+tiles%148+' tiles reuse CTAs already in the grid.')+' This is a work count, not a timing measurement.'};
  }
});

GPUFigures.add({
  id: 'c15-swap-tile',
  title: 'What changes when the token dimension moves?',
  printCaption: 'With two tokens, the regular tile uses two of 128 rows. Swap-AB uses two of 16 columns for the same 128 output channels.',
  controls:[{label:'Tokens',min:1,max:16,initial:2}],
  height:362,
  render([n],{text,rect,line,C}){
    let svg=text(162,21,'Regular',22,C.blue,'middle',650)
      +text(474,21,'Swap-AB',22,C.teal,'middle',650)
      +text(162,53,'128 channels',18,C.muted)
      +text(474,53,'16 tokens',18,C.muted);
    for(const [x,w,fill] of [[46,230,C.sky],[460,28.75,C.mint]])
      svg+=rect(x,73,w,230,fill,C.rule,0);
    svg+=rect(46,73,230,230*n/128,C.blue,'none',0)
      +rect(460,73,230*n/128,230,C.teal,'none',0);
    for(let j=1;j<8;j++)
      svg+=line(46,73+j*28.75,276,73+j*28.75,C.paper,1)
        +line(460,73+j*28.75,488.75,73+j*28.75,C.paper,1);
    svg+=text(161,174,'128 token rows',19,C.blue,'middle',600)
      +text(161,203,(128-n)+' empty',19,C.blue)
      +text(442,179,'128',19,C.teal,'end',650)+text(442,205,'channels',18,C.teal,'end')
      +text(503,179,16-n+' empty',18,C.teal,'start',600)+text(503,205,'columns',18,C.teal,'start')
      +text(162,335,n+' / 128 rows',20,C.blue,'middle',650)
      +text(474,335,n+' / 16 columns',20,C.teal,'middle',650);
    return {svg,note:'Both tiles compute '+(128*n)+' useful outputs. The darker area covers '+(100*n/128).toFixed(1)+'% of the regular tile and '+(100*n/16).toFixed(1)+'% of the swapped tile.'};
  }
});

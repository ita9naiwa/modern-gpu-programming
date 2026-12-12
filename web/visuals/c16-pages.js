GPUFigures.add({
  id:'c16-pages',full:'ch16-fig04',
  title:'What fits beside thirteen shared-memory pages?',
  printCaption:'Thirteen 16 KiB pages plus 19 KiB of fixed state exactly use the 227 KiB shared-memory budget in this design.',
  controls:[{label:'Pages',min:10,max:14,initial:13}],height:215,
  render([n],{text,block,rect,line,C}){
    let used=19+16*n,free=227-used;
    let svg=text(22,23,'One CTA  ·  KiB',19,C.ink,'start')+text(615,23,'Budget 227',18,C.muted,'end')
      +rect(22,63,2.4*227,57,C.faint)+block(22,63,44,57,19,C.lilac,C.purple,16);
    for(let j=0;j<n;j++)svg+=rect(68+j*38.4,63,36,57,j===13?C.red:C.blue);
    svg+=line(567,46,567,136,C.ink,2)+text(22,146,'Fixed state',16,C.purple,'start')+text(342,146,n+' pages × 16 KiB',17,C.blue)
      +block(22,170,590,38,used+' KiB used   ·   '+(free>=0?free+' KiB left':-free+' KiB over budget'),free>=0?C.mint:C.rose,free>=0?C.teal:C.red);
    return {svg,note:free<0?'The fourteenth page exceeds the opt-in limit. TMEM is a separate resource.':'The purple segment is reserved for fixed state. Each blue page consumes the same 16 KiB, independent of which warp uses it.'};
  }
});

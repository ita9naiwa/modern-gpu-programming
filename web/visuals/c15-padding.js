GPUFigures.add({
  id:'c15-padding',full:'ch15-fig02',
  title:'What does the 129th row cost?',
  printCaption:'For one expert with 129 assignments, a tile height of 128 rounds up to 256 slots. Just one real assignment occupies the second tile.',
  controls:[{label:'Assigned rows',min:0,max:256,initial:129},{label:'Alignment',options:['16','128'],initial:1}],height:219,
  render([n,k],{text,rect,block,line,C}){
    const a=k?128:16,slots=Math.ceil(n/a)*a;
    let svg=text(29,24,'Rows assigned to one expert',19,C.ink,'start')
      +text(602,24,slots/a+' tiles',18,C.muted,'end')+rect(29,55,576,55,C.faint);
    if(slots>n) svg+=rect(29+2.25*n,55,2.25*(slots-n),55,C.sand,'none',0);
    if(n)svg+=rect(29,55,2.25*n,55,C.blue,'none',0);
    for(let i=a;i<256;i+=a)svg+=line(29+2.25*i,49,29+2.25*i,116,C.paper,1.5);
    svg+=text(27,136,'0',16)+text(317,136,128,16)+text(601,136,256,16)
      +block(29,162,182,42,n+' real',C.sky,C.blue)
      +block(219,162,189,42,slots-n+' padding',C.sand,C.orange)
      +block(416,162,189,42,slots+' slots',C.faint);
    return {svg,note:!n?'An empty expert needs no tile.':slots===n?'Every allocated slot is filled. No sentinel rows are needed.':'The last tile has '+(n%a)+' live rows and '+(slots-n)+' padding rows. Grey space is outside the allocation.'};
  }
});

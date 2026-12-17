GPUFigures.add({
  id:'c02-padded-columns',
  title:"How far does the last write reach?",
  printCaption:"Four columns of two values occupy eight slots. At a stride of three, slots 2, 5 and 8 are empty and the last write reaches slot 10.",
  controls:[{"label":"Column stride","options":["2","3","4"],"initial":1}],
  height:212,
  render([p],{text,rect,block,line,C}){
    const stride=p+2,n=3*stride+2,w=602/n;
    let svg=text(320,19,'Column stride '+stride+'     ·     8 values     ·     '+n+' slots',21,C.ink,'middle',650);
    for(let i=0;i<n;i++){
      const j=Math.floor(i/stride),x=19+i*w,used=i%stride<2;
      const tint=j%2?C.mint:C.sky,color=j%2?C.teal:C.blue;
      if(i%stride===0)svg+=text(x+w-2,60,'Col '+j,18,color,'middle',600);
      svg+=block(x,79,w-4,49,i,used?tint:C.faint,used?color:C.muted,21);
      if(!used)svg+=line(x+6,122,x+w-10,122,C.muted,2,'4 3');
    }
    const end=19+8*w-4;
    svg+=line(19,145,end,145,C.blue,2)+line(19,137,19,151,C.blue,2)+line(end,137,end,151,C.blue,2)
      +text((end+19)/2,174,'Eight-slot allocation',19,C.blue,'middle',600);
    if(n>8)svg+=rect(end+3,75,622-end,57,'none',C.red,5,2)
      +text((end+624)/2,174,'Out of bounds',18,C.red,'middle',600);
    return {svg,note:'The last column starts at '+3*stride+' and ends at '+(n-1)+'. Only the gaps between columns contribute to the span.'};
  }
});

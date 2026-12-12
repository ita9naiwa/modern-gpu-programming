GPUFigures.add({
  id:'c12-smem',full:'ch13-fig06',
  title:'Which stage does a TMA offset point to?',
  printCaption:'After the first 16,512 bytes, six A stages precede six B stages. Stage 0 begins at byte 16,512 for A and 114,816 for B.',
  controls:[{label:'Stage',min:0,max:5,initial:0}],height:225,
  render([k],{text,block,arrow,C}){
    let svg=text(22,23,'Prefix · 16,512 B',18,C.muted,'start')+text(618,23,'Each slot · 16,384 B',18,C.ink,'end');
    for(let i=0;i<2;i++){
      let y=51+82*i, base=16512+i*98304;
      svg+=text(24,y+21,i?'B':'A',20,C.ink,'start');
      for(let j=0;j<6;j++) svg+=block(56+j*94,y,90,40,j,j===k?(i?C.teal:C.blue):C.faint,j===k?C.paper:C.muted,20);
      svg+=text(56,y+60,base.toLocaleString('en-US')+' + '+k+' × 16,384 = '+(base+16384*k).toLocaleString('en-US')+' B',18,i?C.teal:C.blue,'start');
    }
    return {svg,note:'Stage '+k+' selects the same slot number in two separate arrays. The addresses differ by six slots, or 98,304 bytes.'};
  }
});

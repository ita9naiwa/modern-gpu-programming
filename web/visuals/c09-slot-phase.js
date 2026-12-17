GPUFigures.add({
  id:'c09-slot-phase',
  title:'When does an input slot change phase?',
  printCaption:'Tile 4 reuses slot 0 after tile 0 releases it. The phase changes from 0 to 1 on the second trip through the four slots. All eight tiles contribute to the same sum.',
  controls:[{label:'K tile',min:0,max:7,initial:4}],
  height:303,
  render([tile],{text,rect,line,arrow,C}){
    const slot=tile%4,phase=tile>>2;
    let svg=text(14,24,'SMEM',20,C.ink,'start',650);
    for(let p=0;p<2;p++)svg+=text(14,75+91*p,'Phase '+p,19,p?C.teal:C.blue,'start',650);
    for(let i=0;i<4;i++){
      const x=170+i*129;
      svg+=text(x,24,'Slot '+i,19,i===slot?C.ink:C.muted,'middle',650)
        +arrow(x,101,x,138,i===slot?C.orange:C.rule,i===slot?3:2);
      for(let p=0;p<2;p++){
        const t=i+4*p,y=75+p*91,ink=p?C.teal:C.blue;
        svg+=rect(x-59,y-23,118,46,t===tile?ink:p?C.mint:C.sky,t===tile?C.orange:'none',5,3)
          +text(x,y,'Tile '+t,20,t===tile?C.paper:ink,'middle',650);
      }
    }
    svg+=line(13,209,626,209,C.rule)+text(14,242,'TMEM',20,C.ink,'start',650)
      +rect(111,219,505,46,C.lilac)+text(364,242,'One accumulator   ·   32 MMAs',20,C.purple,'middle',650)
      +text(320,287,'Tile '+tile+'   ·   K '+64*tile+'–'+(64*tile+63)+'   ·   slot '+slot+'   ·   phase '+phase,19,C.ink,'middle',600);
    return {svg,note:'After the four MMAs for tile '+tile+', a commit releases slot '+slot+'. '+(phase?'It already held tile '+slot+' in phase 0.':'Tile '+(tile+4)+' will use this slot in phase 1.')+' A separate commit signals the final sum.'};
  }
});

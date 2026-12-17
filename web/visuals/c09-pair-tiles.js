GPUFigures.add({
  id:'c09-pair-tiles',
  title:'Which CTA supplies each operand of a paired MMA?',
  printCaption:'CTA 0 loads column 5 of B for both output tiles. Row 70 of A contributes to CTA 0’s result, and row 198 contributes to CTA 1’s result at local row 70.',
  controls:[{label:'Output column',min:0,max:255,initial:5}],
  height:354,
  render([col],{rect,text,line,dot,C}){
    const x=197+col+0.5;
    let svg=text(97,24,'A rows',20,C.ink,'middle',650)
      +text(325,24,'B columns',20,C.ink,'middle',650)
      +text(542,24,'C in TMEM',20,C.ink,'middle',650);
    for(let i=0;i<2;i++){
      const top=98+96*i,left=197+128*i,ink=i?C.teal:C.blue,fill=i?C.mint:C.sky;
      const range=i?'128–255':'0–127',y=top+53;
      svg+=rect(left,45,128,36,fill,ink,2)+text(left+64,63,range,18,ink,'middle',650)
        +text(16,top+25,'CTA '+i,19,ink,'start',650)
        +text(16,top+52,range,18,ink,'start',600)
        +rect(115,top,62,95,fill,ink,2)+rect(197,top,256,95,fill,ink,2)
        +line(115,y,453,y,C.orange,2)
        +text(470,top+24,'CTA '+i,20,ink,'start',650)
        +text(470,top+49,'C['+(70+128*i)+', '+col+']',18,C.ink,'start',600)
        +text(470,top+74,'Local row 70',18,C.muted,'start');
    }
    svg+=line(x,81,x,289,C.orange,2);
    for(let i=0;i<2;i++)svg+=dot(x,151+96*i,6,C.orange,C.paper,1.5);
    svg+=text(320,319,'CTA '+(col>>7)+' loads B column '+col+' for both rows.',21,C.orange,'middle',650)
      +text(320,343,'Blue belongs to CTA 0 and green to CTA 1.',16,C.muted);
    return {svg,note:'For each 16-position step along K, both CTAs contribute 128 rows of A and 128 columns of B. Each keeps its own 128 × 256 portion of the result.'};
  }
});

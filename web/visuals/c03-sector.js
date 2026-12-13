GPUFigures.add({
  id:'c03-sector',full:'ch02-fig02',
  title:'Which four bytes does a lane actually use?',
  steps:['One word','One sector','A full warp'],
  printStep:1,
  printCaption:'The orange word belongs to lane 11. It occupies bytes 44 through 47 in sector 1. Trace the other seven words in that sector back to lanes 8 through 10 and 12 through 15.',
  controls:[{label:'Lane',min:0,max:31,initial:11}],
  height:224,
  render([lane],{grid,text,block,rect,line,C},step){
    const sector=lane>>3,offset=lane*4;
    let svg=text(14,21,'Aligned base   +   '+offset+' B',19,C.ink,'start',600);
    svg+=text(626,21,'Lane '+lane,19,C.orange,'end',700);
    for(let s=0;s<4;s++){
      const x=12+s*155;
      svg+=rect(x,56,151,71,s===sector?C.sky:C.faint,'none',4);
      svg+=text(x+76,74,'Sector '+s,16,s===sector?C.blue:C.muted,'middle',600);
      for(let j=0;j<8;j++) {
        const i=8*s+j,selected=i===lane,used=step===2||step===1&&s===sector;
        svg+=rect(x+5+18*j,92,15,28,selected?C.orange:used?C.blue:C.paper,C.rule,2);
      }
      svg+=text(x+76,145,32*s+'–'+(32*s+31)+' B',16,C.muted);
    }
    const word='Bytes '+offset+'–'+(offset+3)+'   ·   one FP32 value';
    svg+=block(46,170,548,44,[word,'8 lanes × 4 B = 32 B','4 sectors × 32 B = 128 B'][step],C.faint,C.ink,20);
    return {svg,note:['The orange word is the four bytes requested by one lane. Its containing sector is the unit of this transaction model.',
      'Lanes '+(8*sector)+' through '+(8*sector+7)+' fill the same sector. All 32 bytes are useful.',
      'The four groups of eight lanes cover a cache line exactly. A different stride changes which sectors are touched.'][step]};
  }
});

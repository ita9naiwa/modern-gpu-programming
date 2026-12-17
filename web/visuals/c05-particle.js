GPUFigures.add({
  id: 'c05-particle',
  title: 'Which sector supplies each x coordinate?',
  printCaption: 'Eight threads read the x coordinates from three input sectors and write them to one output sector. Thread 2 copies slot 6 to slot 2.',
  controls:[{label:'Thread',min:0,max:7,initial:2}],
  height:247,
  render([t],{text,rect,line,arrow,C}){
    let svg=text(16,21,'Particle records',20,C.ink,'start',650)
      +text(624,21,'Thread '+t+' reads slot '+3*t,20,C.orange,'end',650);
    for(let s=0;s<3;s++){
      const x=14+204*s;
      svg+=rect(x,49,200,63,C.faint,C.rule)
        +text(x+100,65,'Sector '+s,18,C.muted);
      for(let k=0;k<8;k++){
        const j=8*s+k,active=j===3*t;
        svg+=rect(x+4+24*k,81,23,27,active?C.orange:j%3?C.paper:C.sky)
          +text(x+15.5+24*k,94,'xyz'[j%3]+Math.floor(j/3),16,active?C.paper:j%3?C.muted:C.blue,'middle',600);
      }
    }
    const src=29.5+204*Math.floor(3*t/8)+24*(3*t%8);
    svg+=rect(14,166,608,39,C.mint,C.teal)
      +arrow(src,113,52+76*t,165,C.orange,2.5);
    for(let j=0;j<8;j++)
      svg+=rect(17+76*j,169,70,33,j===t?C.orange:C.mint)
        +text(52+76*j,185,'x'+j,20,j===t?C.paper:C.teal,'middle',650);
    svg+=text(16,227,'Output sector 0',20,C.teal,'start',650)
      +text(624,227,'Writes slot '+t,20,C.orange,'end',650);
    return {svg,note:'Each input cell holds a float. Byte '+12*t+' lies in sector '+Math.floor(12*t/32)+'. The output uses byte '+4*t+' in sector 0.'};
  }
});

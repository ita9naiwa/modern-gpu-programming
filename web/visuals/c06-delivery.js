GPUFigures.add({
  id: 'c06-delivery',
  title: 'Which lanes supply addresses and which receive data?',
  printCaption: 'In an untransposed FP16 ldmatrix.x1 load, lane 1 supplies the address of row 1. It receives columns 2 and 3 of row 0. Lanes 4–7 receive row 1.',
  controls: [{label:'Address lane', min:0, max:7, initial:1}],
  height: 405,
  render([lane], {rect, line, text, arrow, C}) {
    let svg=text(79,18,'Address',19,C.blue,'middle',650)
      +text(269,18,'FP16 columns',19,C.ink,'middle',650)
      +text(514,18,'Receiving lanes',19,C.teal,'middle',650)
      +text(79,49,'Lane / row',17,C.muted,'middle',600);
    for (let c=0;c<8;++c) svg+=text(175+28*c,49,c,17,C.muted);
    for (let j=0;j<4;++j) svg+=text(434+j*55,49,'pair '+j,16,C.muted,'middle',500);
    for(let r=0;r<8;++r){
      const y=78+r*34,hit=r===lane;
      svg+=rect(34,y-15,89,30,hit ? C.blue : C.sky, 'none',4)
        +text(78,y,'L'+r,18,hit ? C.paper : C.blue,'middle',650)
        +arrow(128,y,154,y,hit?C.blue:C.rule,hit?3:2);
      for(let j=0;j<4;++j) {
        const id=r*4+j, target=id===lane, ink=target ? C.orange : hit ? C.teal : C.muted;
        const x=162+j*56;
        svg+=rect(x,y-14,52,28,target?C.sand:hit?C.mint:C.faint,target?C.orange:hit?C.teal:C.rule,3)
          +line(x+26,y-14,x+26,y+14,target?C.orange:hit?C.teal:C.rule)
          +rect(409+j*55,y-14,51,28,target?C.orange:hit?C.teal:C.faint,'none',4)
          +text(434+j*55,y,'L'+id,17,(hit||target)?C.paper:ink,'middle',600);
      }
      svg+=arrow(385,y,405,y,hit?C.teal:C.rule,2);
    }
    const start=2*(lane%4),r=Math.floor(lane/4);
    svg+=text(320,352,'Lane '+lane+' supplies row '+lane+' for lanes '+4*lane+'–'+(4*lane+3)+'.',20,C.blue,'middle',650)
      +text(320,385,'Lane '+lane+' receives row '+r+', columns '+start+' and '+(start+1)+'.',20,C.orange,'middle',650);
    return {svg,note:'Each pair of FP16 elements goes to one lane. Lane '+lane+
      ' supplies one 16 B row address and receives a 4 B pair. The orange pair belongs to that lane.'};
  }
});

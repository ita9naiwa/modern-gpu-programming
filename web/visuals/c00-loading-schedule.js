GPUFigures.add({
  id: 'c00-loading-schedule',
  title: 'How long does the multiplier wait for the next tile?',
  printCaption: 'Slots 0 and 1 each hold a tile until its multiply ends. With two slots, the multiplier runs out of work from 12 to 18 and from 22 to 28.',
  controls: [{label:'Slots', min:2, max:8, initial:2}],
  height: 381,
  render([slots], {rect,text,line,block,C}) {
    const free = Array(slots).fill(0), rows = [];
    let finish = 0;
    for (let tile=0; tile<6; tile++) {
      const slot = tile % slots;
      const load = free[slot], ready = load + 8;
      const start = Math.max(ready,finish);
      finish = free[slot] = start + 2;
      rows.push({tile,slot,load,ready,start,finish});
    }
    const x = t=>141+15*t;
    let svg = '';
    for (const [left, width, label, bg, fg] of [
      [14,100,'Load',C.sky,C.blue], [127,168,'Wait for MMA',C.faint,C.muted],
      [308,112,'MMA',C.teal,C.paper], [433,194,'No tile ready',C.sand,C.orange]
    ]) svg+=block(left,5,width,32,label,bg,fg,18);
    svg+=text(29,63,'Tile',17,C.muted)+text(90,63,'Slot',17,C.muted);
    for (let t=0;t<=32;t+=2) {
      svg+=text(x(t),63,t,17,C.ink)+line(x(t),80,x(t),337,C.rule,1,'3 3');
    }
    let previous = 8;
    for (const {tile,slot,load,ready,start,finish:end} of rows) {
      const y = 82+tile*35;
      svg+=text(29,y+14,tile,19,C.ink,'middle',650)
        +text(90,y+14,slot,19,C.ink)
        +block(x(load),y,120,28,load+'–'+ready,C.sky,C.blue,17);
      if (ready<start) svg+=rect(x(ready),y,x(start)-x(ready),28,C.faint,C.rule,2);
      svg+=rect(x(start),y,30,28,C.teal);
      if (previous<start) svg+=block(x(previous),302,x(start)-x(previous),32,previous+'–'+start,C.sand,C.orange,17);
      svg+=block(x(start)+1,302,28,32,tile,C.teal,C.paper,18);
      previous=end;
    }
    svg+=text(12,318,'MMA tile',19,C.ink,'start',650)
      +text(12,363,'Idle after startup   '+(finish-20)+' time units',19,C.orange,'start',650)
      +text(626,363,'Last tile finishes at '+finish,19,C.teal,'end',650);
    const first = rows[slots];
    const note = first ? 'Tile '+slots+' takes slot 0 at time 10. Its load finishes at 18. '+
      (finish>20 ? 'The multiplier has to wait '+(18-rows[slots-1].finish)+' time units for this tile.' : 'The multiplier can start a new tile every two time units.') :
      'All six loads start together. The multiplier starts at time 8 and stays busy until time 20.';
    return {svg,note};
  }
});

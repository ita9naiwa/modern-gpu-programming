GPUFigures.add({
  id:'c02-colex',
  title:'Why does index 7 land at (1, 2)?',
  controls:[{label:'Index',min:0,max:11,initial:7}],
  printCaption:'In shape (3, 4), three consecutive colex indices fill a column. Dividing 7 by 3 gives column 2 and remainder 1, the row.',
  height:235,
  render([i], {block,text,grid,arrow,C}) {
    const r=i%3,c=Math.floor(i/3);
    let svg=text(147,23,'Shape (3, 4)',18,C.muted);
    svg+=grid(20,55,4,3,65,52,(m,n,x,y)=>{
      const j=3*n+m;
      return block(x,y,60,47,j,j===i?C.blue:n===c?C.sky:C.faint,j===i?C.paper:n===c?C.blue:C.muted,21);
    });
    svg+=arrow(50+65*c,36,50+65*c,52,C.blue);
    svg+=arrow(306,78+52*r,282,78+52*r,C.orange);
    svg+=text(340,48,i+' = 3 × '+c+' + '+r,26,C.ink,'start',700);
    svg+=text(340,99,'Quotient',17,C.muted,'start');
    svg+=text(600,99,'column '+c,20,C.blue,'end',600);
    svg+=text(340,136,'Remainder',17,C.muted,'start');
    svg+=text(600,136,'row '+r,20,C.orange,'end',600);
    svg+=block(340,166,260,49,'(m, n) = ('+r+', '+c+')',C.sky,C.blue,21);
    return {svg,note:'The first coordinate changes fastest. The grid shows index order. Memory offsets come later, when you supply strides.'};
  }
});

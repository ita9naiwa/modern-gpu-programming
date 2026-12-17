GPUFigures.add({
  id: 'c12-view-stride',
  title: 'Which elements form a row of the transpose?',
  printCaption: 'The first row of x.T uses offsets 0 and 8. The adjacent element at offset 1 belongs to the next row of the transpose.',
  controls: [{label:'Row of x.T',min:0,max:7,initial:0}],
  height: 324,
  render([r],{text,block,rect,line,arrow,grid,C}) {
    const a = r, b = r + 8, bad = r + 1;
    let svg = text(202,21,'x   ·   2 × 8 BF16',21,C.ink,'middle',700)
      + text(531,21,'x.T   ·   8 × 2',21,C.ink,'middle',700);
    const cell = (x,y,w,h,v) => {
      const active = v === a || v === b, wrong = v === bad;
      const color = v === a ? C.blue : C.teal;
      return rect(x,y,w,h,active?color:wrong?C.rose:C.faint,wrong?C.red:C.rule,4)
        + text(x+w/2,y+h/2,v,19,active?C.paper:wrong?C.red:C.ink,'middle',600);
    };
    svg += grid(14,47,8,2,48,44,(i,j,x,y)=>cell(x,y,43,39,8*i+j))
      + arrow(404,89,449,89,C.muted,2.5)
      + grid(474,42,2,8,60,35,(i,j,x,y)=>cell(x,y,55,30,i+8*j))
      + text(614,57+35*r,'←',23,C.teal,'middle',700)
      + line(14,149,396,149,C.rule);
    for (const [y,step,v,col] of [[177,8,b,C.teal],[263,1,bad,C.red]]) {
      svg += text(16,y,'Stride '+step,20,col,'start',700)
        + text(16,y+32,'Offsets',18,C.muted,'start')
        + block(117,y+11,47,38,a,C.sky,C.blue,20)
        + block(169,y+11,47,38,v,step===8?C.mint:C.rose,col,20)
        + arrow(226,y+30,278,y+30,C.muted)
        + text(336,y,'Doubled',18,C.muted,'middle',600)
        + block(288,y+11,47,38,2*a,C.sky,C.blue,20)
        + block(340,y+11,47,38,2*v,step===8?C.mint:C.rose,col,20);
    }
    return {svg,note:'Row '+r+' starts at element '+a+'. The second element lies 16 bytes away at offset '+b+'. A stride of one reads element '+bad+' instead.'};
  }
});

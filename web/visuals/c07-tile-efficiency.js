GPUFigures.add({
  id: 'c07-tile-efficiency',
  title: 'How many of the four output tiles are full?',
  printCaption: 'A 130 × 130 output fills one tile, two narrow strips and the four orange squares in the enlarged corner. The gray positions fall outside C.',
  controls: [{label:'Side of C',min:129,max:136,initial:130}],
  height: 355,
  render([n], {text,rect,line,grid,C}) {
    const edge=n-128, efficiency=100*n*n/(4*128*128);
    let svg=text(152,20,'Four 128 × 128 tiles',21,C.ink,'middle',650)
      +text(465,20,'Lower right tile',21,C.ink,'middle',650)
      +text(465,50,'First eight rows and columns',17,C.muted);
    // The overview uses one drawing unit per output, the inset uses 21.
    svg+=rect(22,46,256,256,C.faint,C.rule,0)
      +rect(22,46,128,128,C.blue,'none',0)
      +rect(150,46,edge,128,C.teal,'none',0)
      +rect(22,174,128,edge,C.teal,'none',0)
      +rect(150,174,edge,edge,C.orange,'none',0)
      +text(86,112,'128 × 128',19,C.paper,'middle',650)
      +text(218,112,'128 × '+edge,19,C.teal,'middle',650)
      +text(86,240,edge+' × 128',19,C.teal,'middle',650)
      +text(218,240,edge+' × '+edge,19,C.orange,'middle',650)
      +line(150,182,150,302,C.rule,1.5)
      +line(158,174,278,174,C.rule,1.5)
      +rect(150,174,8,8,'none',C.orange,0,1.5)
      +line(158,174,387,73,C.orange,1.5,'4 4')
      +line(158,182,387,241,C.orange,1.5,'4 4');
    svg+=grid(387,73,8,8,21,21,(i,j,x,y)=>
      rect(x,y,19,19,i<edge&&j<edge?C.orange:C.faint,'none',2));
    svg+=text(470,267,edge+' × '+edge+' = '+(edge*edge)+' valid',20,C.orange,'middle',650)
      +text(470,293,'out of 16,384 positions',18,C.muted)
      +text(320,332,n+' × '+n+' outputs   /   256 × 256 positions   =   '+efficiency.toFixed(1)+'%',20,C.ink,'middle',650);
    return {svg,note:'The blue tile is full. Each green strip is '+edge+' '+(edge===1?'entry':'entries')+' wide. The orange squares are the only valid outputs in the lower right tile. Gray positions fall outside C.'};
  }
});

GPUFigures.add({
  id:'c02-tile-address', full:'ch05-fig05',
  title:'How does a tile coordinate become one memory offset?',
  steps:['Choose a tile','Find a cell','Read its offset'],
  controls:[{label:'Tile',options:['0,0','1,0','0,1','1,1','0,2','1,2'],initial:5}],
  printStep:2,
  printCaption:'In an 8 by 24 column-major matrix, tile (1, 2) starts at (4, 16). Adding the local cell (3, 7) gives (7, 23), at offset 191.',
  height:243,
  render([tile],{block,grid,text,rect,C},step) {
    const tr=tile%2,tc=Math.floor(tile/2),r=4*tr+3,c=8*tc+7;
    let svg=text(193,22,'8 × 24 matrix',18,C.muted)+text(503,22,'Tile ('+tr+', '+tc+')',18,C.blue,'middle',600);
    svg+=grid(14,46,3,2,119,68,(i,j,x,y)=>{
      if(i!==tr||j!==tc) return block(x,y,114,63,i+', '+j,C.faint,C.muted,16);
      let sub=rect(x,y,114,63,C.sky,C.blue,4,2);
      if(step===0) return sub+text(x+57,y+31,'4 × 8',18,C.blue,'middle',700);
      return sub+grid(x+2,y+2,8,4,14,15,(a,b,X,Y)=>rect(X,Y,12,13,a===3&&b===7?C.orange:C.sky,C.paper,1));
    });
    if(!step) {
      svg+=block(392,56,228,103,'4 rows × 8 columns',C.sky,C.blue);
    } else {
      svg+=grid(389,52,8,4,30,29,(i,j,x,y)=>rect(x,y,27,26,i===3&&j===7?C.orange:C.sky,'none',3));
    }
    const line=[
      'Origin = ('+4*tr+', '+8*tc+')',
      '('+4*tr+', '+8*tc+') + (3, 7) = ('+r+', '+c+')',
      'Offset = '+r+' + 8 × '+c+' = '+(r+8*c)
    ];
    svg+=text(320,213,line[step],22,step===0?C.blue:C.orange,'middle',700);
    return {svg,note:['The first tile index advances by four rows. The second advances by eight columns.',
      'Choose the last cell of this tile. The orange square has local coordinates (3, 7) in every tile.',
      'Stride 1 moves down a row. Stride 8 moves across a column. Tiling changed the coordinates and kept the original address.'][step]};
  }
});

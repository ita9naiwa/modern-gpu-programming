GPUFigures.add({
  id:'c08-box-cell',
  title:'Which input element lands at local row 1, column 2?',
  printCaption:'Box (3, 1, 2) starts at (3, 128, 128). Moving one row down and two columns right picks input (3, 129, 130), which lands at offset 66 in the plain shared layout.',
  controls:[{label:'Row tile',min:0,max:1,initial:1},{label:'Column tile',min:0,max:3,initial:2}],
  height:340,
  render([m,k], {text,grid,arrow,rect,dot,C}){
    const r=128*m, c=64*k;
    let svg=text(153,20,'Batch 3  ·  256 × 256',20,C.ink,'middle',650)
      +text(487,20,'Corner of box (3, '+m+', '+k+')',20,C.blue,'middle',650);
    for(let i=0;i<4;i++){
      svg+=text(71+60*i,54,i*64,17,C.muted)+text(404+56*i,54,c+i,17,C.muted);
    }
    for(let i=0;i<2;i++)svg+=text(32,87+90*i,i*128,17,C.muted,'end');
    svg+=grid(41,72,4,2,60,90,(i,j,x,y)=>{
      const chosen=i===m&&j===k;
      return rect(x,y,58,88,chosen?C.sky:C.faint,chosen?C.blue:C.rule,3,chosen?2:1)
        +text(x+29,y+44,i+', '+j,18,chosen?C.blue:C.muted,'middle',600);
    });
    svg+=dot(46+60*k,77+90*m,5,C.blue)+arrow(290,160,324,160,C.blue,2.5);
    for(let i=0;i<3;i++)svg+=text(366,101+60*i,r+i,17,C.muted,'end');
    svg+=grid(376,72,4,3,56,60,(i,j,x,y)=>{
      const origin=i===0&&j===0, target=i===1&&j===2;
      return rect(x,y,54,58,target?C.mint:C.sky,origin?C.blue:target?C.teal:'none',3,2)
        +text(x+27,y+29,64*i+j,19,target?C.teal:C.blue,'middle',650);
    });
    svg+=text(320,279,'Box origin    (3, '+m+', '+k+') × (1, 128, 64) = (3, '+r+', '+c+')',20,C.blue,'middle',600)
      +text(320,315,'Input (3, '+(r+1)+', '+(c+2)+')    →    offset 1 × 64 + 2 = 66',21,C.teal,'middle',650);
    return {svg,note:'The numbers outside both grids are input coordinates. The right grid shows offsets in shared memory. Changing the box moves its origin, but the row stride in the copy stays at 64 elements.'};
  }
});

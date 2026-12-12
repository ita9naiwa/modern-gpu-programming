GPUFigures.add({
  id:'c06-compose',
  title:'Which bits does the same swizzle change?',
  steps:['Linearize','XOR','Reassemble'],printStep:2,
  printCaption:'In row-major order, (5, 18) is FP16 element 338. XOR of 5 and 2 gives 7, so the new offset is 5 x 64 + 7 x 8 + 2 = 378 elements.',
  controls:[{label:'Layout',options:['Row-major','Column-major'],initial:0}],
  height:244,
  render([column],{text,grid,block,arrow,line,C},step){
    const x=column?5+8*18:64*5+18;
    const key=x>>6, field=x>>3&7, z=field^key, y=x^(key<<3);
    let svg=text(320,20,'(5, 18)   →   '+(column?'5 + 8 × 18':'64 × 5 + 18')+' = '+x+' elements',20,C.ink,'middle',600);
    ['Key','Chunk','Within chunk'].forEach((v,i)=>{
      const cx=121+199*i;
      svg+=text(cx,64,v,17,C.muted);
      const bits=(n,y,fill,fg)=>grid(cx-82,y,3,1,56,41,(_,j,sx)=>block(sx,y,53,40,(n>>(2-j))&1,fill,fg,21));
      svg+=bits([key,field,x&7][i],84,[C.sky,C.sand,C.faint][i],[C.blue,C.orange,C.ink][i]);
      if(step===2||step===1&&i===1)svg+=bits([key,z,x&7][i],147,i===1?C.mint:C.faint,i===1?C.teal:C.muted);
    });
    svg+=text(320,218,['Read the three 3-bit fields',field+' XOR '+key+' = '+z,'New offset = '+y+' FP16 elements'][step],20,C.teal,'middle',700);
    return {svg,note:['The logical coordinate is fixed. Changing the layout changes its linear offset before any bits are mixed.',
      'Only the middle three bits are replaced. Their new value is the old chunk XOR the high three bits.',
      'The high and low fields stay intact. Apply the identical XOR again to recover the original element offset.'][step]};
  }
});

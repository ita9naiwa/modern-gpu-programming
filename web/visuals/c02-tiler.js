GPUFigures.add({
  id:'c02-tiler',
  title:'Which coordinates survive a strided tiler?',
  printCaption:'A three-row tiler with stride four visits rows 0, 4 and 8. In mode 0 of the worked layout this gives a stride of 4 × 59 = 236 elements.',
  controls:[{label:'Row step',options:['1','4'],initial:1},{label:'Column step',options:['1','2'],initial:1}],height:266,
  render([r,c],{text,grid,rect,block,C}){
    const a=r?4:1,b=c?2:1;
    let svg=grid(23,32,16,12,19,17,(i,j,x,y)=>rect(x,y,17,15,i%a===0&&i<3*a&&j%b===0&&j<8*b?C.blue:C.faint))
      +text(173,15,'First 16 columns',16,C.muted)
      +text(173,249,'12 source rows',16,C.muted)
      +text(477,44,'3 × 8 view',22)
      +block(343,80,272,48,'Rows 0, '+a+', '+2*a,C.sky,C.blue)
      +block(343,140,272,48,'Columns 0, '+b+', …, '+7*b,C.mint,C.teal)
      +text(479,220,'Row stride = '+59*a,19,C.ink);
    return {svg,note:'The grid shows logical coordinates only. Advancing one view row moves '+a+' source row'+(a===1?'':'s')+' at 59 elements each. The data stays in place.'};
  }
});

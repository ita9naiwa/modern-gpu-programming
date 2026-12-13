GPUFigures.add({
  id:'c02-engine',
  title:'What does the engine add to a layout?',
  printCaption:'For the same row-major layout, coordinate (1, 2) always gives offset 6. Changing the base pointer changes the FP32 address without changing that offset.',
  controls:[{label:'Base address',options:['1024','2048'],initial:0},{label:'Column',min:0,max:3,initial:2}],height:222,
  render([k,c],{grid,block,arrow,text,C}){
    let base=1024*(1+k),offset=4+c;
    let svg=text(141,26,'Layout  ·  (2,4):(4,1)',19)
      +grid(20,53,4,2,61,44,(i,j,x,y)=>block(x,y,58,41,4*i+j,i&&c===j?C.blue:C.faint,i&&c===j?C.paper:C.ink,20))
      +arrow(275,97,326,97,C.blue)+text(475,26,'Engine  ·  FP32',19)
      +block(341,53,277,85,'ptr['+offset+']',C.mint,C.teal,26)
      +block(20,164,598,43,base+' B + '+offset+' elements × 4 B/element = '+(base+4*offset)+' B',C.sky,C.blue,19);
    return {svg,note:'Keep row 1 fixed. Changing the column changes the element offset. Switching the base address leaves the layout unchanged.'};
  }
});

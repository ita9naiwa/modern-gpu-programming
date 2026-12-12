GPUFigures.add({
  id:'c13-row',
  title:'How do three programs name the same row?',
  printCaption:'A CuTe thread selects individual columns of row 2. Triton names a vector of column indices while cuTile loads the row as a single tile in this example.',
  controls:[{label:'Row',min:0,max:3,initial:2},{label:'View',options:['CuTe','Triton','cuTile'],initial:0}],height:218,
  render([r,i],{text,rect,grid,block,C}){
    let svg=grid(25,19,12,4,49,32,(row,col,x,y)=>rect(x,y,i===2?49:46,28,row===r?i===0&&col!==3?C.sky:C.blue:C.faint,'none',i===2?0:3))
      +block(25,165,587,40,['row = '+r+'     ·     column = k × 256 + t','row = '+r+'     ·     cols = tl.arange(0, BLOCK)','index = ('+r+', 0)     ·     shape = (1, TILE_N)'][i],C.mint,C.teal);
    return {svg,note:['For the first group of columns, thread 3 takes column 3. The diagram shows only the start of each row.','A program addresses a vector of columns. This view leaves physical thread assignment to the compiler.','Here the column tile spans the row. Each blue strip represents one logical load.'][i]};
  }
});

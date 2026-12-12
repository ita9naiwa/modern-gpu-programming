GPUFigures.add({
  id:'c07-fragment',full:'ch04-fig05',
  title:'Which lane updates one output coordinate?',
  printCaption:'For the m16n8k16 C fragment, row 10 belongs to lane group 2 and column 5 selects lane 2 in that group. Lane 10 owns the result in its fourth register.',
  controls:[{label:'Row',min:0,max:15,initial:10},{label:'Column',min:0,max:7,initial:5}],
  height:312,
  render([r,c],{text,block,rect,grid,line,C}){
    const group=r%8,lane=group*4+(c>>1),v=2*(r>>3)+c%2;
    let svg=grid(25,11,8,16,25,18,(i,j,x,y)=>{
      const hit=i===r&&c===j, same=(i%8===group&&(j>>1)===(c>>1));
      return rect(x,y,23,16,hit?C.orange:same?C.blue:i%8===group?C.sky:C.faint,'none',1);
    });
    svg+=line(18,154,232,154,C.rule,2);
    svg+=text(267,37,'Row '+r+'   ·   column '+c,20,C.orange,'start',700);
    svg+=text(267,82,'Row mod 8 = '+group,18,C.muted,'start');
    svg+=text(267,116,'Column pair = '+Math.floor(c/2),18,C.muted,'start');
    svg+=text(267,163,'Lane = 4 × '+group+' + '+(c>>1)+' = '+lane,22,C.blue,'start',700);
    svg+=grid(267,201,4,1,83,42,(_,i,x,y)=>block(x,y,76,42,'v'+i,i===v?C.orange:C.sky,i===v?C.paper:C.blue));
    svg+=text(267,274,'Four registers in lane '+lane,17,C.muted,'start');
    return {svg,note:'The two adjacent columns recur eight rows below. The orange entry is v'+v+' of lane '+lane+'. The three blue cells belong to that same lane.'};
  }
});

GPUFigures.add({
  id:'c03-reservations',
  title:'Which warp gets the first slots?',
  printCaption:'Warps A, B and C reserve five, seven and two slots. The returned counter is the left edge of each range. Changing the order moves the ranges but leaves the final count at 14.',
  controls:[{label:'Second order',options:['ACB','BAC','BCA','CAB','CBA'],initial:3}],
  height:272,
  render([order],{text,block,line,arrow,C}){
    const ranges={A:[5,C.blue],B:[7,C.teal],C:[2,C.purple]};
    let svg='';
    ['ABC',['ACB','BAC','BCA','CAB','CBA'][order]].forEach((seq,r)=>{
      const y=28+134*r;
      svg+=text(26,y,seq.split('').join(' → '),21,C.ink,'start',650)
        +text(614,y,'Final count 14',18,C.muted,'end',550);
      let base=0;
      for(const warp of seq){
        const [count,ink]=ranges[warp];
        const left=26+base*42;
        svg+=text(left+count*21-1,y+34,warp,20,ink,'middle',700);
        for(let j=0;j<count;j++) svg+=block(left+42*j,y+51,40,34,base+j,ink,C.paper,19);
        svg+=arrow(left+20,y+26,left+20,y+49,ink,2.5);
        base+=count;
      }
    });
    svg+=line(24,133,616,133);
    return {svg,note:'The arrows mark the first slots. Each warp receives the counter before its own addition and reserves all its slots at once.'};
  }
});

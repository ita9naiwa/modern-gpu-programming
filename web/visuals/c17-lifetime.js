GPUFigures.add({
  id:'c17-lifetime',
  title:'Can these two tiles share a memory region?',
  printCaption:'In this toy schedule, A is live through step 3 and B starts at step 4. Matching 16 KiB regions can overlap in space because the tile lifetimes do not overlap in time.',
  controls:[{label:'B starts',min:1,max:5,initial:4}],height:251,
  render([start],{text,block,rect,C}){
    const overlap=start<=3;
    let svg=text(14,25,'Step',17,C.muted,'start');
    for(let i=0;i<8;i++){
      const x=79+68*i;
      svg+=text(x+32,25,i,17,C.muted)
        +block(x,48,64,45,i<=3?'A':'',i<=3?C.sky:C.faint,C.blue)
        +block(x,99,64,45,i>=start&&i<start+3?'B':'',i>=start&&i<start+3?C.mint:C.faint,C.teal);
      if(i>=start&&i<=3)svg+=rect(x,47,64,98,'none',C.red,4,2);
    }
    svg+=text(14,71,'16 KiB',16,C.blue,'start')+text(14,122,'16 KiB',16,C.teal,'start')
      +block(16,172,601,55,overlap?'Both live at step '+start+'  ·  need 32 KiB':'One region can serve both tiles  ·  16 KiB',overlap?C.rose:C.mint,overlap?C.red:C.teal,20);
    return {svg,note:overlap?'A is still needed when B begins. Writing B to the same bytes would destroy a live value.':'A ends before B starts. Reuse is possible if last use has completed and placement constraints agree.'};
  }
});

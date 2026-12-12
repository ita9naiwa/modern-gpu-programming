GPUFigures.add({
  id:'c12-unroll',
  title:'Where does the loop go?',
  printCaption:'For four rows of K7, compile-time unrolling exposes byte offsets of 0, 128, 256 and 384 from the same per-lane address. A runtime loop carries the row index.',
  controls:[{label:'Rows',min:2,max:6,initial:4}],height:223,
  render([n],{text,block,arrow,path,C}){
    let svg=text(20,22,'range_constexpr  ·  generated loads',18,C.blue,'start',600)
      +text(620,22,'byte offsets',17,C.muted,'end');
    for(let i=0;i<n;i++) svg+=block(20+i*100,45,95,49,'+'+(128*i),C.sky,C.blue,20);
    svg+=text(20,120,'range  ·  loop in the IR',18,C.teal,'start',600)
      +block(20,144,145,44,'r = 0',C.faint)+arrow(174,166,210,166)
      +block(219,144,190,44,'Load at +128r',C.mint,C.teal)+arrow(419,166,454,166)
      +block(462,144,151,44,'++r < '+n+' ?',C.mint,C.teal)
      +path('M539 189 V208 H315',C.teal)+arrow(315,208,315,189,C.teal);

    return {svg,note:'Each K7 row spans 32 FP32 words. With '+n+' rows, the last load is '+128*(n-1)+' bytes past the first. Later optimization can change the IR loop.'};
  }
});

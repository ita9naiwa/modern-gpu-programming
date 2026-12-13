GPUFigures.add({
  id:'c15-gate',
  title:'Why does the intermediate width halve?',
  printCaption:'FC1 produces two I-wide vectors per row. SwiGLU applies SiLU to the gate and multiplies matching elements of the other half, leaving I values for FC2.',
  controls:[{label:'Pair',min:0,max:3,initial:1}],steps:['Split','Gate','Pack'],printStep:1,height:245,
  render([k],{text,block,arrow,C},s){
    let svg=text(21,23,'One FC1 row  ·  I = 4  ·  up first, then gate',18,C.muted,'start');
    for(let j=0;j<4;j++){
      const active=j===k;
      svg+=block(324+j*74,50,70,45,'g'+j,active?C.blue:C.sky,active?C.paper:C.blue,20)
        +block(22+j*74,50,70,45,'u'+j,active?C.teal:C.mint,active?C.paper:C.teal,20);
      if(s)svg+=block(171+j*74,150,70,45,'h'+j,active?C.purple:C.lilac,active?C.paper:C.purple,20);
    }
    if(s)svg+=arrow(57+74*k,99,200+74*k,146,C.teal)+arrow(359+74*k,99,212+74*k,146,C.blue);
    else svg+=text(168,125,'Up',19,C.teal)+text(469,125,'Gate',19,C.blue);
    svg+=text(320,222,['Two halves, four matching pairs','h'+k+' = SiLU(g'+k+') × u'+k,'Per 16 outputs: 8 packed bytes + 1 scale byte'][s],19,C.ink);
    return {svg,note:['The two highlighted positions have the same feature index.','Each pair becomes one output. The operation preserves the number of rows.','In the full kernel, quantize groups of 16 outputs for FC2. The toy row above shows four positions only.'][s]};
  }
});

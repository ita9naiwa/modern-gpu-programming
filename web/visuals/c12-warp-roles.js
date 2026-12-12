GPUFigures.add({
  id:'c12-warp-roles',full:'ch13-fig04',
  title:'Which warp takes the next handoff in K4?',
  printCaption:'Warp 5 feeds SMEM, warp 4 issues MMA into TMEM and warps 0 through 3 drain the accumulator. Two accumulator stages allow different tiles to overlap.',
  steps:['Load','Multiply','Drain','Overlap'],printStep:3,controls:[],height:232,
  render([],{text,block,arrow,C},s){
    const jobs=['Load','MMA','Store'],warps=['Warp 5','Warp 4','Warps 0–3'];
    let svg='';
    jobs.forEach((job,i)=>{
      let x=16+222*i, live=s===i||s===3&&i>0;
      svg+=text(x+81,31,warps[i],19,live?C.blue:C.muted)
        +block(x,56,162,55,job,live?C.blue:C.faint,live?C.paper:C.muted,22)
        +text(x+81,143,live?s===3&&i===1?'Tile i + 1':'Tile i':'',18,C.blue);
      if(i<2)svg+=arrow(x+170,84,x+214,84,s>i?C.teal:C.rule,3);
    });
    svg+=block(16,172,606,44,['TMA → SMEM stage','SMEM operands → TMEM accumulator','TMEM → registers → output','MMA writes stage 1 while the epilogue reads stage 0'][s],C.mint,C.teal);
    return {svg,note:['The producer starts an asynchronous transfer and associates it with the stage barrier.','The MMA warp waits for the inputs to become ready before issuing work.','After MMA completion the epilogue warps can read their share of the finished result.','The two highlighted roles can run concurrently because their accumulator slots are distinct.'][s]};
  }
});

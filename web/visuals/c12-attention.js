GPUFigures.add({
  id:'c12-attention',
  title:'What connects the two GEMMs in K6?',
  printCaption:'Within a K6 attention tile, softmax warps turn scores into weights. The second GEMM reads those weights directly from TMEM and multiplies them by V.',
  steps:['Scores','Weights','Output'],printStep:2,controls:[],height:210,
  render([],{text,block,arrow,C},s){
    let svg='';
    ['Q × Kᵀ','Softmax','P × V'].forEach((name,i)=>{
      let x=17+i*214;
      svg+=text(x+88,25,['GEMM 1','Warp work','GEMM 2'][i],18,C.muted)
        +block(x,49,176,57,name,i===s?C.blue:C.faint,i===s?C.paper:C.ink,23)
        +block(x,136,176,49,['S · scores','P · weights','O · partial sum'][i],i<=s?C.mint:C.faint,i<=s?C.teal:C.muted);
      if(i<s)svg+=arrow(x+180,159,x+210,159,C.teal);
    });
    return {svg,note:['The first GEMM compares query rows with keys in the current tile. Its output is a tile of scores.','The softmax warps update the row maximum, exponentiate shifted scores and keep track of the normalization sum.','The second GEMM reads P directly from TMEM. Its contribution is added to the rescaled running output before final normalization.'][s]};
  }
});

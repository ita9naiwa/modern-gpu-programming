GPUFigures.add({
  id:'c14-tp',
  title:'Where do the two tensor-parallel paths meet?',
  printCaption:'Each rank applies its own column block of A and a local activation, then its matching row block of B. The two partial outputs must be added.',
  steps:['Split A','Activate','Multiply B','Sum'],printStep:3,controls:[],height:238,
  render([],{text,block,arrow,C},s){
    let svg=text(18,20,'Same input on both ranks',17,C.muted,'start');
    for(let i=0;i<2;i++){
      const y=41+i*72,fill=i?C.mint:C.sky,ink=i?C.teal:C.blue;
      svg+=block(16,y,122,48,'X × A'+i,fill,ink,20);
      if(s>0)svg+=arrow(144,y+24,178,y+24,ink)+block(185,y,108,48,'ReLU',fill,ink);
      if(s>1)svg+=arrow(300,y+24,334,y+24,ink)+block(340,y,95,48,'× B'+i,fill,ink,20);
      if(s>2)svg+=arrow(441,y+24,486,99,ink);
    }
    if(s===3)svg+=block(491,75,132,48,'All-reduce',C.lilac,C.purple);
    svg+=block(16,181,607,43,['Each rank produces different hidden features','ReLU acts on each feature separately','Both partial results have the full output shape','Y = ReLU(XA0) B0 + ReLU(XA1) B1'][s],C.faint);
    return {svg,note:['Each column block of A selects different output features.','No communication is needed for this elementwise operation.','Each row block of B consumes exactly the features held by its rank.','Add contributions to the same output elements. An all-reduce gives both ranks the result.'][s]};
  }
});

GPUFigures.add({
  id:'c11-alias',full:'ch09-fig04',
  title:'Can probabilities fit in a full TMEM allocation?',
  printCaption:'For d = 128, BF16 probabilities reuse the right 64 columns of each 128-column FP32 score tile after the corresponding scores have been consumed.',
  steps:['Fill TMEM','Reuse S0','Reuse S1'], printStep:2,controls:[],height:219,
  render([],{text,block,rect,C},s){
    let svg=text(24,24,'TMEM columns',18,C.muted,'start')+text(616,24,'512 / 512',19,C.ink,'end');
    for(let i=0;i<4;i++){
      const x=24+i*148;
      svg+=text(x,59,128*i,16,C.muted,'start');
      if(i<s){
        svg+=rect(x,78,70,68,C.faint)+block(x+73,78,72,68,'P'+i,C.mint,C.teal,21)
          +text(x+73,59,i*128+64,16,C.teal,'start');
      }else svg+=block(x,78,145,68,(i<2?'S':'O')+(i%2),i<2?C.sky:C.lilac,i<2?C.blue:C.purple,21);
    }
    svg+=block(24,163,589,44,s?'128 × 128 × 2 B   →   64 columns per P tile':'4 × 128 FP32 columns   →   no room left',s?C.mint:C.faint);
    return {svg,note:['Two score tiles and two output tiles already occupy all 512 columns.','Once the old scores are no longer needed, pack two BF16 probabilities per 32-bit cell. P0 reuses columns 64–127.','P1 uses columns 192–255. The grey regions remain allocated. Neither output tile has moved.'][s]};
  }
});

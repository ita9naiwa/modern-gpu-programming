GPUFigures.add({
  id:'c09-pair-loads',full:'ch08-fig03',
  title:'Which operand is loaded twice?',
  printCaption:'For the same 256 × 256 output and K step of 64, sharing B reduces the total BF16 operand load from 96 to 64 KiB across the two CTAs.',
  steps:['Separate CTAs','Share B','Count bytes'], printStep:2, controls:[],height:222,
  render([],{text,block,rect,C},s){
    let svg=text(24,22,'BF16 operands per CTA',19,C.ink,'start')+text(606,22,'KiB',18,C.muted,'end');
    for(let i=0;i<2;i++){
      let y=45+i*57;
      svg+=text(24,y+22,'CTA '+i,18,C.ink,'start')+block(96,y,145,44,'A'+i+' · 16',C.sky,C.blue)
        +block(245,y,145,44,'B'+(s?i:0)+' · 16',C.mint,C.teal)
        +(s?rect(394,y,145,44,C.paper,C.rule):block(394,y,145,44,'B1 · 16',C.mint,C.teal))
        +text(604,y+22,s?'32':'48',22,C.ink,'end',700);
    }
    svg+=block(24,164,582,46,['Two copies of B0 and B1  ·  96 KiB total','One copy of each half  ·  64 KiB total','Same work ÷ ⅔ of the bytes  =  1.5× FLOP/B'][s],s?C.mint:C.faint);
    return {svg,note:['Each CTA produces half the rows. Both need all the columns of B.','Each partner brings half of B to the pair. Both still contribute their own rows of A.','SMEM intensity rises from 85.3 to 128 FLOP/B per CTA. The ratio describes data reuse. Actual speedup requires timing.'][s]};
  }
});

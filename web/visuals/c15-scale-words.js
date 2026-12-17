GPUFigures.add({
  id: 'c15-scale-words',
  title: 'Where does the second scale read start?',
  printCaption: 'Two K = 96 instructions use twelve scale bytes. The first two bytes of word 1 go to the first instruction and the last two to the second.',
  controls:[{label:'K per instruction',options:['64','96'],initial:1}],
  height:217,
  render([wide],{text,block,rect,C}){
    const n=wide?6:4;
    let svg=text(320,20,'192 values   ·   16 values per scale   ·   12 bytes',20,C.ink,'middle',650);
    for(let j=0;j<3;j++)
      svg+=text(120+200*j,57,'Word '+j,19,C.muted,'middle',600)
        +rect(22+j*200,74,196,50,C.paper,C.muted,4,1.5);
    for(let b=0;b<12;b++){
      const i=Math.floor(b/n),ink=[C.blue,C.teal,C.purple][i];
      svg+=block(26+50*b,78,38,42,b,ink,C.paper,19);
      if(b%n===0)svg+=block(22+b*50,130,n*50-4,37,'Instruction '+(i+1),[C.sky,C.mint,C.lilac][i],ink,19);
    }
    svg+=text(320,193,wide?'Second read starts in word 1 at byte 2':'Each instruction uses one complete word',19,C.ink,'middle',600);
    return {svg,note:wide?'Both operand scale IDs change from zero to two for the second read.':'Each 64-value step takes four scale bytes. All three reads start at byte zero within a word.'};
  }
});

GPUFigures.add({
  id:'c14-hybrid',
  title:'How can eight KV heads use sixteen GPUs?',
  printCaption:'Within each half of the sequence, an all-to-all assigns one KV head to each GPU. GPUs 0 and 8 exchange the two halves of head 0 in a ring.',
  controls:[{label:'KV head',min:0,max:7,initial:0}],
  height:308,
  render([h],{text,rect,arrow,line,C}){
    let svg=text(18,22,'KV head',19,C.muted,'start');
    for(let g=0;g<2;g++){
      const y=68+124*g,ink=g?C.teal:C.blue,fill=g?C.mint:C.sky;
      svg+=text(18,y-12,g?'Second half':'First half',18,ink,'start',650)
        +text(18,y+12,'65,536 tokens',17,ink,'start')
        +line(148,y+(g?35:-35),621,y+(g?35:-35),ink,2);
      for(let j=0;j<8;j++){
        const x=151+60*j,sel=j===h;
        if(!g)svg+=text(x+25,18,j,18,sel?C.ink:C.muted,'middle',sel?700:500);
        svg+=rect(x,y-24,50,48,sel?ink:fill,ink,5)
          +text(x+25,y,j+8*g,21,sel?C.paper:ink,'middle',650);
        if(!g){
          const c=sel?C.orange:C.rule,w=sel?3:1.5;
          svg+=arrow(x+16,99,x+16,161,c,w)+arrow(x+34,161,x+34,99,c,w);
        }
      }
    }
    svg+=text(320,250,'Each box gives the GPU number after the all-to-all.',19,C.muted)
      +text(320,284,'Head '+h+'    •    GPU '+h+'  ↔  GPU '+(h+8)+'    •    131,072 tokens',21,C.ink,'middle',650);
    return {svg,note:'Each row is one Ulysses group. The two GPUs in each column exchange K and V for the same head. All eight pairs can run in parallel.'};
  }
});

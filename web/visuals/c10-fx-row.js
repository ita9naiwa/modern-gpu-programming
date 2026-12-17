GPUFigures.add({
  id: 'c10-fx-row',
  title: 'Where do the two paths from h meet?',
  printCaption: 'The upper path computes one scale for the whole row. The multiply needs both that scale and the original elements of h. A graph break before weighting forces n into memory.',
  controls: [{label:'Capture',options:['One graph','Break before weighting'],initial:0}],
  height: 253,
  render([split], {text, rect, arrow, block, line, dot, C}) {
    let svg = text(11,131,'x, r',19,C.ink,'start',650)+arrow(47,131,68,131)
      +block(70,111,107,40,'h = x + r',C.sky,C.blue,20)
      +line(124,111,124,47,C.teal,2.5)
      +arrow(124,47,165,47,C.teal,2.5)
      +arrow(177,131,361,131,C.blue,2.5)
      +text(262,110,'h in each column',18,C.blue,'middle',600);
    ['pow(2)','mean','add(eps)','rsqrt'].forEach((op,i)=>{
      const x=167+119*i;
      svg+=block(x,27,96,40,op,C.mint,C.teal,19);
      if(i<3) svg+=arrow(x+96,47,x+117,47,C.teal);
    });
    svg+=line(572,67,572,131,C.teal,2.5)+arrow(572,131,454,131,C.teal,2.5)
      +text(511,108,'row scale',18,C.teal,'middle',600)
      +block(363,111,89,40,'mul',C.lilac,C.purple,20)
      +arrow(407,151,407,210,C.purple,2.5)
      +text(388,167,'n',20,C.purple,'end',700)
      +block(363,211,126,38,'mul(w)',C.lilac,C.purple,20)
      +arrow(489,230,550,230,C.purple,2.5)
      +text(565,230,'y',22,C.purple,'middle',700);
    if(split) {
      svg+=line(10,186,629,186,C.red,2,'7 4')
        +text(15,169,'Graph 1 writes n',19,C.red,'start',600)
        +text(15,218,'Graph 2 reads n',19,C.red,'start',600);
    } else {
      svg+=text(15,194,'The same kernel can',19,C.muted,'start',500)
        +text(15,221,'use n immediately.',19,C.muted,'start',500);
    }
    return {svg,note:split ? 'For 8,192 × 8,192 BF16 elements the write and read of n total 256 MiB.' : 'A single FX graph permits fusion. The generated kernel may still reload h after the reduction.'};
  }
});

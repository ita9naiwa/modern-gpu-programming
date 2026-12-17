GPUFigures.add({
  id: 'c15-assignment',
  title: 'How does the scatter preserve the routing slot?',
  printCaption: 'Assignment 7 is the second route for token 3. With four rows per tile it lands in slot 10 of the padded array, in the tile for expert 4.',
  controls:[{label:'Assignment',min:0,max:7,initial:7}],
  height:276,
  render([r],{text,rect,block,arrow,C}){
    const experts=[1,4,1,2,4,2,1,4],slots=[0,8,1,4,9,5,2,10];
    let svg=text(16,19,'Assignments in token order',20,C.ink,'start',650)
      +text(624,19,'Expert '+experts[r],20,C.purple,'end',650);
    for(let i=0;i<8;i++){
      const x=56+75*i;
      if(i%2===0)svg+=text(x+37.5,54,'Token '+i/2,18,C.muted,'middle',600);
      svg+=block(x-34,72,68,33,i,i===r?C.purple:C.lilac,i===r?C.paper:C.purple,20);
    }
    for(let i=0;i<12;i++){
      const x=45+i*50,v=slots.indexOf(i);
      if(i%4===0)svg+=rect(x-24,154,198,42,C.paper,C.teal,4,1.5)
        +text(x+75,244,'Expert '+[1,2,4][i/4],19,C.teal,'middle',650);
      svg+=block(x-20,158,40,34,v===-1?'·':v,v===-1?C.faint:v===r?C.purple:C.mint,v===r?C.paper:C.teal,21)
        +text(x,211,i,17,v===r?C.purple:C.muted,'middle',v===r?700:500);
    }
    svg+=arrow(56+75*r,107,45+slots[r]*50,153,C.purple,2.5);
    return {svg,note:'Slot '+slots[r]+' contains '+r+'. Dividing by 2 gives token '+Math.floor(r/2)+' with remainder '+r%2+', the index of the routing weight. Dots mark padding.'};
  }
});

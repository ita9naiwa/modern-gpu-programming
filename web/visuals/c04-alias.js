GPUFigures.add({
  id:'c04-alias',
  title:'Are these two pointer ranges really disjoint?',
  printCaption:'In a six-element example, reading buf[1:] overlaps writing buf[:-1] at indices 1 through 4. Separate names do not imply separate storage.',
  controls:[{label:'Views',options:['Separate','In place','Shifted'],initial:2}],height:221,
  render([k],{text,block,rect,C}){
    let svg=text(22,23,'Physical index',17,C.muted,'start');
    for(let j=0;j<6;j++){
      let x=158+76*j,r=k===2?j>0:k===1||j>=3,w=k===2?j<5:k===1||j<3;
      svg+=text(x+34,23,j,18,C.muted)+block(x,47,69,42,r?'R':'',r?C.sky:C.faint,C.blue)
        +block(x,97,69,42,w?'W':'',w?C.sand:C.faint,C.orange)
        +(r&&w?rect(x-1,45,71,96,'none',C.red,3,2):'');
    }
    svg+=text(22,68,'Read',18,C.blue,'start')+text(22,118,'Write',18,C.orange,'start')
      +block(22,166,585,41,['No overlap','Six shared positions','Four shared positions'][k],k?C.rose:C.mint,k?C.red:C.teal);
    return {svg,note:k?'Each outlined column receives both a read and a write. The read-only condition for the non-coherent load is violated.':'The shown stores never touch the input range. The read-only condition still has to hold for all other writers.'};
  }
});

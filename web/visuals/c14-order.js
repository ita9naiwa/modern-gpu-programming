GPUFigures.add({
  id:'c14-order',
  title:'What happens if one rank skips a collective?',
  printCaption:'Both ranks must issue matching collectives in order on the communicator. If one skips the all-reduce, its next operation no longer matches the peer.',
  controls:[{label:'Rank 1',options:['All calls','Skip second'],initial:1}],height:218,
  render([skip],{text,block,line,C}){
    let svg='';
    const ops=['Broadcast','All-reduce','All-gather'];
    for(let i=0;i<3;i++){
      let x=97+176*i,ok=!skip||i===0;
      svg+=text(x+84,22,'Call '+(i+1),17,C.muted)
        +block(x,46,165,46,ops[i],C.sky,C.blue)
        +line(x+82,95,x+82,124,ok?C.teal:C.red,3,ok?'':'5 3')
        +block(x,128,165,46,ops[i+(ok?0:1)]||'–',ok?C.mint:C.rose,ok?C.teal:C.red);
    }
    svg+=text(17,68,'Rank 0',17,C.muted,'start')+text(17,150,'Rank 1',17,C.muted,'start')
      +text(320,199,skip?'First mismatch at call 2':'All three pairs match',18,skip?C.red:C.teal);
    return {svg,note:skip?'The remaining calls shift left on rank 1. The two sides can hang or report an error.':'Each column represents the same position in the collective sequence on both ranks.'};
  }
});

GPUFigures.add({
  id:'c17-scoreboard',full:'ch17-fig04',
  title:'Which scoreboard bit does the consumer wait on?',
  printCaption:'A producer tagged with scoreboard 2 is matched by bit 2 of a consumer wait mask. With just that dependency the six-bit mask is 000100.',
  controls:[{label:'Scoreboard',min:0,max:5,initial:2}],steps:['Produce','Wait','Release'],printStep:1,height:240,
  render([k],{text,block,C},s){
    let svg=text(19,27,'Slot',18,C.muted,'start')+text(19,82,'Pending',18,C.muted,'start')+text(19,142,'Wait mask',18,C.muted,'start');
    for(let i=0;i<6;i++){
      const x=126+82*i,bit=5-i,hit=bit===k;
      svg+=text(x+38,27,bit,19,C.ink)
        +block(x,56,76,48,hit&&s!==2?'Busy':'Free',hit&&s!==2?C.sand:C.faint,hit&&s!==2?C.orange:C.muted)
        +block(x,118,76,48,s?Number(hit):'–',hit&&s?C.sky:C.faint,hit&&s?C.blue:C.muted,22);
    }
    svg+=block(19,186,594,43,['Producer sets slot '+k,'Wait mask = '+(1<<k).toString(2).padStart(6,'0')+'  ·  consumer blocked','Slot '+k+' is clear  ·  dependency satisfied'][s],s===2?C.mint:C.faint);
    return {svg,note:['The producer names a scoreboard by number. Follow its column down to the wait mask.','The consumer names a set of dependencies with bits. Slot 0 is on the right.','Once the producer completes, the pending state changes. The instruction’s encoded mask stays the same.'][s]};
  }
});

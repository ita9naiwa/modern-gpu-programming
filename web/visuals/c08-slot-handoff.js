GPUFigures.add({
  id:'c08-slot-handoff',
  title:'Who can use slot 0 now?',
  printCaption:'The full barrier lets the consumer read tile 0. Only the return signal on the empty barrier lets the producer overwrite it with tile 4.',
  controls:[],steps:['Load tile 0','Read row 1','Release','Load tile 4'],printStep:1,
  height:302,
  render(_, {text,block,arrow,rect,C},s){
    let svg=text(320,17,'Slot 0 in a four-slot ring',21,C.ink,'middle',650);
    svg+=block(14,48,190,44,'Load tile 0',C.sky,C.blue,20)
      +block(436,48,190,44,'Load tile 4',C.sky,C.blue,20)
      +text(320,70,'Producer',20,C.blue,'middle',650);
    svg+=arrow(109,93,109,122,C.blue)+arrow(109,163,109,194,C.teal)
      +arrow(531,194,531,163,C.teal)+arrow(531,122,531,93,C.blue);
    svg+=block(36,123,146,39,'full[0]',s>=1?C.mint:C.faint,s>=1?C.teal:C.muted,20)
      +block(458,123,146,39,'empty[0]',s>=2?C.sky:C.faint,s>=2?C.blue:C.muted,20);
    svg+=text(320,172,'Consumer',20,C.teal,'middle',650)
      +block(14,195,190,44,'Read row 1',C.mint,C.teal,20)
      +arrow(211,217,427,217,C.teal)
      +text(320,202,'Finish all rows',18,C.teal,'middle',600)
      +block(436,195,190,44,'Release',C.mint,C.teal,20);
    svg+=rect([11,11,433,433][s],[45,192,192,45][s],196,50,'none',C.orange,6,3);
    svg+=text(320,275,[
      'The consumer waits for all bytes of tile 0.',
      'The producer must wait even though tile 0 is full.',
      'The last reader signals that slot 0 is free.',
      'The producer can write to slot 0 again.'
    ][s],20,C.orange,'middle',650);
    return {svg,note:[
      'The producer registers the bytes on full[0] and asks TMA to copy tile 0.',
      'After full[0] changes phase, the consumer can read. Reusing slot 0 now could destroy the row it needs.',
      'Each designated consumer signals empty[0] after its last read. The final arrival completes the phase.',
      'The wait on empty[0] succeeds. The producer starts another round on full[0].'
    ][s]};
  }
});

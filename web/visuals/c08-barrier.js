GPUFigures.add({
  id:'c08-barrier',full:'ch07-fig02',
  title:'Why is the barrier closed after the producer arrives?',
  steps:['Initialize','Expect','A arrives','B arrives'],
  controls:[],printStep:2,
  printCaption:'The producer has arrived and A has supplied 8 KiB. The remaining 8 KiB from B still holds phase zero open. Both counts must reach zero.',
  height:224,
  render(_, {rect,text,block,dot,arrow,C},s) {
    const bytes=[0,16,8,0][s];
    const pending=[1,0,0,1][s],phase=+(s===3);
    let svg=text(13,23,'Pending arrivals',18,C.muted,'start');
    svg+=block(188,6,135,40,pending+(s===3?' · rearmed':''),pending?C.sky:C.mint,pending?C.blue:C.teal);
    svg+=text(13,87,'Pending bytes',18,C.muted,'start');
    svg+=block(188,67,135,40,bytes+' KiB',bytes?C.sand:C.mint,bytes?C.orange:C.teal);
    svg+=arrow(337,55,399,55,C.muted);
    svg+=block(411,6,215,100,'Phase '+phase,phase?C.mint:C.faint,phase?C.teal:C.ink,26);
    ['A','B'].forEach((v,i)=>{
      const done=s>=i+2;
      svg+=block(14+157*i,149,150,55,v+'  ·  '+(done?'8 KiB in':'8 KiB'),done?C.teal:s?C.sand:C.faint,done?C.paper:s?C.orange:C.muted);
    });
    svg+=text(517,155,'Wait for phase 0',17,C.muted);
    svg+=text(517,189,phase?'Ready':'Waiting',21,phase?C.teal:C.orange,'middle',700);
    return {svg,note:['One producer arrival is expected. No transaction bytes have been registered yet.',
      'The producer arrives and declares 16 KiB in the same operation. Arrivals reach zero, but neither transfer has completed.',
      'Transfer A subtracts 8 KiB. The consumer still cannot use the tile.',
      'B supplies the final bytes. Both counts reach zero, the phase flips, and the arrival count resets for the next round.'][s]};
  }
});

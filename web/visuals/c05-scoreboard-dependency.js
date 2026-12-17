GPUFigures.add({
  id: 'c05-scoreboard-dependency',
  title: 'Which instruction has to wait for x?',
  printCaption: 'The warp can calculate the next address while the load is in flight. The add needs x. In this example the warp reaches the add at time 2 and waits until time 6.',
  controls: [{label: 'x ready at', min: 2, max: 8, initial: 6}],
  height: 306,
  render([ready], {rect,block,text,line,arrow,C}) {
    const x=t=>242+43*t;
    let svg=text(12,23,'Instruction',18,C.muted,'start',600)+text(242,23,'Illustrative time units',18,C.muted,'start',600);
    for(let t=0;t<=9;t++){
      svg+=text(x(t),58,t,18,C.ink)+line(x(t),76,x(t),253,C.rule,1,'4 3');
    }
    const names=['x = input[i]', 'next = i + stride', 'sum = sum + x'];
    for(let i=0;i<3;i++)svg+=text(12,103+i*62,names[i],19,C.ink,'start',550,true);
    svg+=block(x(0),83,ready*43,40,'Load x',C.sky,C.blue,19)
      +rect(x(1),145,43,40,C.purple)
      +arrow(x(ready),124,x(ready),201,C.blue,2.6)
      +block(x(ready),207,43,40,'+',C.teal,C.paper,24)
      +text(12,281,'Address calculation',18,C.purple,'start',650);
    if(ready>2) {
      svg+=block(x(2),207,43*(ready-2)-2,40,ready===3?'1':'Wait '+(ready-2),C.sand,C.orange,18);
    }
    svg+=text(622,281,'Add waits '+(ready-2)+' time '+(ready===3?'unit':'units'),19,C.orange,'end',650);
    const note=ready===2?'The load completes just as the warp reaches the add. Both inputs are ready.':
      'The warp reaches the add at time 2. Until x arrives at time '+ready+', the scheduler can issue an instruction from another eligible warp.';
    return {svg,note};
  }
});

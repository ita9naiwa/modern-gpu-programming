GPUFigures.add({
  id:'c08-double-buffer',
  title:'Can the producer wait without slowing down the multiply?',
  printCaption:'The producer waits from time 600 to 800 for slot 0. Tile 1 is already in slot 1, so the next multiply starts on time.',
  controls:[{label:'Time',min:0,max:1800,step:50,initial:700}],
  height:254,
  render([t],{text,line,rect,block,dot,C}){
    const x=u=>85+u*0.29;
    let svg=text(12,25,'Time',18,C.muted,'start');
    for(const u of [0,300,600,800,1100,1300,1800]){
      svg+=text(x(u),25,u,18,C.ink)+line(x(u),44,x(u),171,C.rule,1,'3 3');
    }
    for(const i of [0,1]){
      const y=54+59*i;
      svg+=text(12,y+23,'Slot '+i,19,C.ink,'start',600)+rect(x(0),y,522,46,C.faint);
    }
    for(const [i,start,mul] of [[0,0,300],[1,300,800],[2,800,1300]]){
      const y=54+59*(i%2);
      svg+=block(x(start)+1,y,85,46,'Load '+i,C.sky,C.blue,19)
        +block(x(mul)+1,y,143,46,'Multiply '+i,C.mint,C.teal,19);
      if(i) svg+=block(x(start+300)+1,y,56,46,'Held',C.sand,C.orange,17);
    }
    // Keep the cursor off the bar labels.
    for(const y of [49,108,167])svg+=dot(x(t),y,4,C.red);
    svg+=line(x(t),38,x(t),49,C.red,2)+line(x(t),167,x(t),185,C.red,2);
    const producer=t<300?'Loading tile 0':t<600?'Loading tile 1':t<800?'Waiting for slot 0':t<1100?'Loading tile 2':'Three tiles loaded';
    const consumer=t<300?'Waiting for tile 0':t<1800?'Multiplying tile '+Math.floor((t-300)/500):'Three tiles done';
    svg+=text(155,202,'Producer',18,C.muted)+text(155,231,producer,21,t>=600&&t<800?C.orange:C.blue,'middle',650)
      +text(485,202,'Consumer',18,C.muted)+text(485,231,consumer,21,C.teal,'middle',650);
    return {svg,note:'The dots mark time '+t+' in the first three steps. A tile marked “Held” has arrived and is waiting for the preceding multiply to finish.'};
  }
});

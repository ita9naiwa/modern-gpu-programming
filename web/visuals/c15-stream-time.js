GPUFigures.add({
  id: 'c15-stream-time',
  title: 'When does a second stream save time?',
  printCaption: 'In graph replay a second stream saves 14.2 µs at one token, costs 29.6 µs at 512 and saves 17.7 µs at 2,048. Each bar shows the one-stream time minus the two-stream time on B300.',
  controls:[{label:'Execution',options:['Eager','Graph replay'],initial:1}],
  height:329,
  render([graph],{text,rect,line,C}){
    const samples=[
      [1,1052.9,1097.4,105.6,91.4],
      [8,1072.9,1102.1,162.9,148.5],
      [32,1200.7,1239.1,199.3,192.7],
      [128,1234.6,1269.3,238.8,235.1],
      [512,1236.0,1272.6,287.9,317.5],
      [2048,1244.3,1277.8,565.2,547.5]
    ];
    const zero=411;
    let svg=text(16,21,graph?'Graph replay':'Eager execution',21,C.ink,'start',650)
      +text(624,21,'One stream − two streams (µs)',19,C.muted,'end')
      +text(16,63,'Tokens',18,C.ink,'start',600)
      +text(zero-18,63,'Slower with two',18,C.orange,'end',600)
      +text(zero+18,63,'Faster with two',18,C.teal,'start',600);
    samples.forEach(([n,e1,e2,g1,g2],i)=>{
      const y=98+i*40,d=graph?g1-g2:e1-e2,ink=d>0?C.teal:C.orange,x=zero+d*5;
      svg+=text(79,y,n.toLocaleString('en-US'),19,C.ink,'end')
        +rect(Math.min(x,zero),y-11,Math.abs(x-zero),22,ink,'none',2)
        +text(x+(d>0?9:-9),y,(d>0?'+':'−')+Math.abs(d).toFixed(1),18,ink,d>0?'start':'end',600);
    });
    svg+=line(zero,78,zero,318,C.ink,1.5);
    return {svg,note:graph?'At 512 tokens the two-stream graph took 317.5 µs versus 287.9 µs for one stream.':'In eager mode the extra stream cost time at every measured batch size.'};
  }
});

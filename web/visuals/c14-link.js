GPUFigures.add({
  id:'c14-link',
  title:'How long does the same payload occupy a link?',
  printCaption:'In the bandwidth-only model, moving two billion bytes takes 2.78 ms at 720 GB/s and 50 ms at 40 GB/s. Protocol and startup costs are omitted.',
  controls:[{label:'Payload',min:1,max:8,initial:2,suffix:' GB'}],height:215,
  render([n],{text,rect,block,C}){
    let svg=text(23,24,'One-way transfer  ·  decimal GB',18,C.ink,'start');
    [720,40].forEach((bw,i)=>{
      let y=54+60*i;
      svg+=text(22,y+18,bw+' GB/s',18,C.muted,'start')+rect(135,y,360,36,C.faint)
        +rect(135,y,360*40/bw,36,i?C.orange:C.blue)+text(615,y+18,(1000*n/bw).toFixed(2)+' ms',19,C.ink,'end');
    });
    svg+=block(23,167,590,37,n+' GB ÷ bandwidth = time  ·  18× difference',C.faint);
    return {svg,note:'The scale follows the slower transfer. Doubling the payload doubles both durations. The example assumes sustained bandwidth and zero startup delay.'};
  }
});

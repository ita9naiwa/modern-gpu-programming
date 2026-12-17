GPUFigures.add({
  id:'c01-copy-unroll',
  title:'When does more unrolling stop helping?',
  printCaption:'Increasing K from 4 to 8 adds 1,465 GB/s on the smaller CuTe Python grid and costs 492 GB/s on the larger one. Both copy the same array.',
  controls:[{label:'Kernel',options:['CuTe Python','C++'],initial:0}],
  height:322,
  render([lang],{text,line,rect,dot,C}){
    const data=[[[1265,2050,3232,4697,5655],[4029,5227,6257,5765,5846]],
      [[1273,2024,3260,3602,3995],[4101,5304,6446,6143,6040]]][lang];
    const x=i=>89+127*i,y=b=>252-b*0.03;
    let svg=text(14,17,'GB/s',19,C.ink,'start',600);
    for(let b=0;b<=6000;b+=2000){
      svg+=text(63,y(b),b,17,C.muted,'end')+line(72,y(b),616,y(b),C.rule);
    }
    for(let i=0;i<5;i++)svg+=text(x(i),273,'K = '+(1<<i),18,C.ink);
    data.forEach((series,j)=>{
      const ink=j?C.blue:C.teal;
      const legend=159+j*241;
      svg+=line(legend,17,legend+34,17,ink,3,j?'':'6 4')
        +text(legend+45,17,'148 × '+(j?8:2)+' CTAs',19,ink,'start',600);
      series.forEach((v,i)=>{
        if(i)svg+=line(x(i-1),y(series[i-1]),x(i),y(v),ink,3,j?'':'6 4');
        svg+=dot(x(i),y(v),5,ink,C.paper,1.5)
          +rect(x(i)-23,y(v)+(j?-30:7),46,22,C.paper)
          +text(x(i),y(v)+(j?-19:18),v,18,ink,'middle',600);
      });
    });
    svg+=text(320,305,'B300   ·   2 GiB of traffic counting reads and writes',18,C.muted);
    return {svg,note:'Each doubling of K exposes more independent loads. The smaller grid peaks at K = 16 and the larger one at K = 4 in this sweep.'};
  }
});

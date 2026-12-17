GPUFigures.add({
  id:'c14-prefill',
  title:'How long does a prompt delay the next token?',
  printCaption:'Splitting an 80 ms prefill into four chunks reduces the longest gap between output tokens from 90 to 30 ms. Both schedules take 120 ms.',
  controls:[{label:'Prefill chunks',min:2,max:4,initial:4}],
  height:304,
  render([n],{text,rect,dot,line,C}){
    const x=t=>35+t*4.75;
    let svg=rect(22,13,20,20,C.teal)+text(51,23,'D prefill',19,C.ink,'start')
      +rect(205,13,20,20,C.blue)+text(234,23,'B decode',19,C.ink,'start')
      +dot(412,23,7,C.orange)+text(429,23,'Token ready',19,C.ink,'start');
    for(const t of [0,30,60,90,120]){
      svg+=line(x(t),82,x(t),249,C.rule,1,'4 4')
        +text(x(t),267,t,18,C.muted);
    }
    for(const [count,y] of [[1,96],[n,202]]){
      const chunk=80/count;
      svg+=text(34,y-34,count===1?'One prefill':count+' chunks',20,C.ink,'start',650)
        +text(607,y-34,'Longest gap   '+Number((chunk+10).toFixed(1))+' ms',20,C.orange,'end',600);
      let t=0;
      for(let i=0;i<4;i++){
        if(i<count){
          svg+=rect(x(t),y-14,chunk*4.75-1,28,C.teal,'none',2);
          t+=chunk;
        }
        svg+=rect(x(t),y-14,46.5,28,C.blue,'none',2);
        t+=10;
        svg+=line(x(t),y+14,x(t),y+24,C.orange,2)+dot(x(t),y+27,5,C.orange);
      }
    }
    svg+=text(320,291,'Time since the previous token (ms)',18,C.muted);
    return {svg,note:'Each decode step takes 10 ms. Splitting the prefill into '+n+' equal pieces puts the end of prefill at '+(80+10*(n-1))+' ms, assuming no extra overhead.'};
  }
});

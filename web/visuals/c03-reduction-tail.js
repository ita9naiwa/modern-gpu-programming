GPUFigures.add({
  id:'c03-reduction-tail',
  title:'Which warps can supply a partial sum?',
  printCaption:'At 1,000 inputs only eight lanes enter the branch in warp 7. Its first shuffle needs a missing source. At one million inputs six entire warps skip the branch and leave six slots unwritten.',
  controls:[{label:'Out-of-range lanes',options:['Skip branch','Contribute zero'],initial:0}],
  height:338,
  render([fixed],{text,rect,line,C}){
    let svg=text(15,18,'Warp',19,C.muted,'start',600);
    for(let w=0;w<8;w++) svg+=text(135+w*65,18,w,19,C.ink,'middle',600);
    [1000,1000000].forEach((n,r)=>{
      const last=Math.floor((n-1)/256),valid=n-last*256;
      const fmt=v=>v.toLocaleString('en-US');
      const y=56+140*r;
      svg+=text(15,y,fmt(n)+' inputs',20,C.ink,'start',650)
        +text(621,y,'Block '+fmt(last)+'   ·   '+valid+' valid threads',19,C.ink,'end',550)
        +text(15,y+45,'Inputs',18,C.muted,'start')
        +text(15,y+88,'Partial',18,C.muted,'start');
      for(let w=0;w<8;w++){
        const count=Math.min(32,Math.max(0,valid-32*w)),x=105+65*w;
        const missing=count<32&&!fixed;
        svg+=rect(x,y+26,60,38,fixed?C.mint:C.faint,C.rule,2);
        if(count) svg+=rect(x,y+26,60*count/32,38,C.blue,'none',2);
        svg+=text(x+30,y+45,count,19,count===32?C.paper:C.ink,'middle',650);
        const label=missing?(count?'?':'—'):count?'sum':'0';
        svg+=rect(x,y+72,60,32,missing?C.rose:count?C.sky:C.mint)
          +text(x+30,y+88,label,18,missing?C.red:count?C.blue:C.teal,'middle',650);
      }
    });
    svg+=line(15,173,621,173)
      +text(320,318,fixed?'Green lanes contribute zero and join the barrier.':'?   Undefined shuffle       —   No writer',19,fixed?C.teal:C.red,'middle',600);
    return {svg,note:fixed?'All 256 threads reach the barrier. Warp 0 can read every slot in warp_part.':'The blue part of each bar counts lanes with data. Both blocks also risk hanging because only those lanes reach the barrier.'};
  }
});

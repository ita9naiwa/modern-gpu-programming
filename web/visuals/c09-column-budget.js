GPUFigures.add({
  id:'c09-column-budget',
  title:'When do the scales double the TMEM allocation?',
  printCaption:'Both candidates store 224 columns of sums. At width 224 the second group of B scales pushes the request past 256 columns. Two stages of width 112 fit exactly.',
  controls:[{label:'Width × stages',options:['256 × 1','192 × 2','224 × 1','112 × 2','256 × 2'],initial:2}],
  height:332,
  render([choice],{rect,text,line,C}){
    let svg='';
    const compare=choice===3?2:3;
    for(const [id,y] of [[choice,20],[compare,164]]){
      const [n,s]=[[256,1],[192,2],[224,1],[112,2],[256,2]][id];
      const sb=16*Math.ceil(n/128),used=n*s+16+sb;
      const allocated=used>512?null:used>256?512:256;
      const color=allocated===null?C.red:allocated===512?C.orange:C.teal;
      svg+=text(18,y,'N = '+n+'   ·   '+s+(s===1?' stage':' stages'),20,C.ink,'start',650)
        +text(618,y,allocated?'Reserve '+allocated+' columns':'Exceeds 512 columns',20,color,'end',650);
      const x=40,top=y+39;
      svg+=rect(x,top,512,36,C.faint,C.rule,1);
      if(allocated)svg+=rect(x,top,allocated,36,C.sand,'none',1);
      for(let j=0;j<s;j++){
        svg+=rect(x+n*j,top,n-1,36,C.blue,'none',1)
          +text(x+n*j+n/2,top+18,n,18,C.paper,'middle',650);
      }
      svg+=rect(x+n*s,top,16,36,C.purple,'none',0)
        +rect(x+n*s+16,top,sb,36,C.teal,'none',0);
      for(const v of [0,256,512])svg+=line(x+v,top-6,x+v,top+41,C.ink,1.5)
        +text(x+v,top-17,v,16,C.muted);
      svg+=text(18,y+106,n*s+' for C',18,C.blue,'start',650)
        +text(142,y+106,'+ 16 SFA',18,C.purple,'start',650)
        +text(269,y+106,'+ '+sb+' SFB',18,C.teal,'start',650)
        +text(618,y+106,'= '+used+' columns',19,color,'end',650);
    }
    svg+=line(18,144,621,144,C.rule)
      +text(320,308,'The SM has 512 columns. Tan marks unused reserved space.',17,C.muted);
    return {svg,note:'The accumulator stages share one set of scales. At K tile depth 256, each group of up to 128 output columns adds 16 SFB columns. Non-exclusive allocations round up to a power of two.'};
  }
});

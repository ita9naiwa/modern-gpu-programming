GPUFigures.add({
  id: 'c05-last-wave',
  title: 'How much of the second wave is busy?',
  printCaption: 'The 149th CTA adds a second 1,000-cycle wave with 147 SMs idle. Elapsed throughput falls to 40.3% even though active throughput remains at 80%.',
  controls:[{label:'CTAs',min:111,max:296,initial:149}],
  height:272,
  render([n],{text,rect,line,C}){
    const waves=Math.ceil(n/148),slots=148*waves;
    let svg=text(16,21,n+' CTAs on 148 SMs',21,C.ink,'start',650)
      +text(624,21,'One CTA per SM per wave',18,C.muted,'end');
    for(let w=0;w<2;w++){
      const x=14+w*310,active=Math.min(148,Math.max(0,n-148*w)),color=w?C.teal:C.blue;
      svg+=text(x+150,59,active?'Cycles '+w*1000+'–'+(w*1000+999):'No second wave',19,color,'middle',650);
      if(!active)continue;
      for(let i=0;i<148;i++)
        svg+=rect(x+3+8*(i%37),81+19*Math.floor(i/37),6,16,i<active?color:C.faint,i<active?'none':C.rule,1);
      svg+=text(x+150,180,active+' busy   ·   '+(148-active)+' idle',19,color,'middle',600);
    }
    svg+=line(16,204,624,204)+text(320,238,'Elapsed throughput   80% × '+n+' / '+slots+' = '+(80*n/slots).toFixed(1)+'%',21,C.ink,'middle',650);
    return {svg,note:'Each box is one SM for 1,000 cycles. '+(n===148?'One more CTA would double the duration.':(slots-n)+' of '+slots+' available slots go unused.')};
  }
});

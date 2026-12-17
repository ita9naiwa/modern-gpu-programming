GPUFigures.add({
  id:'c03-fp32-steps',
  title:'Why can adding 0.1 increase a sum by 0.125?',
  printCaption:'At a sum of 524,288 the FP32 spacing is 0.0625. An increment of 0.1 lands closer to the second tick than the first, so the stored sum advances by 0.125.',
  controls:[{label:'Starting sum',options:['2¹⁸','2¹⁹','2²⁰','2²¹'],initial:1}],
  height:266,
  render([k],{text,line,rect,dot,arrow,C}){
    const base=2**(18+k),step=2**(k-5),input=Math.fround(0.1);
    const inc=Math.fround(base+input)-base;
    const x=v=>60+2080*v;
    let svg=text(16,20,'Sum   '+base.toLocaleString('en-US'),21,C.ink,'start',600)
      +text(624,20,'FP32 spacing   '+step,20,C.muted,'end',600)
      +text(x(input),65,'+0.1',21,C.orange,'middle',700)
      +line(x(0),127,x(0.25),127,C.muted,2);
    for(let j=0;j<=0.25/step;j++){
      const pos=x(j*step);
      svg+=line(pos,117,pos,137,C.muted,2);
      if(j%2===0||step>=0.0625)
        svg+=text(pos,163,j*step,18,C.ink);
    }
    svg+=line(x(input),82,x(input),127,C.orange,2,'4 3')
      +dot(x(input),127,6,C.orange)
      +arrow(x(input),99,x(inc),99,C.blue,2.6)
      +line(x(inc),99,x(inc),127,C.blue,2)
      +dot(x(inc),127,7,C.blue)
      +text(320,195,'Increment above the starting sum',18,C.muted)
      +rect(16,218,608,42,C.sky)
      +text(320,239,'Stored increment   '+inc+'     ·     '+(inc/step)+' FP32 step'+(inc===step?'':'s'),20,C.blue,'middle',600);
    return {svg,note:'The orange mark is the stored input. Blue marks the nearest representable sum. The input spans about '+(input/step).toFixed(1)+' steps, so the sum '+(inc?'increases by '+inc:'stays unchanged')+'.'};
  }
});

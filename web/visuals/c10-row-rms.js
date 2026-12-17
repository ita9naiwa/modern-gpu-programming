GPUFigures.add({
  id: 'c10-row-rms',
  title: 'Why does the last column change the first output?',
  printCaption: 'All five columns share a divisor. Changing the last sum from 0 to 5 raises the mean square from 5 to 10 and reduces the first output from 1.342 to 0.949.',
  controls: [{label:'Last entry of x',min:0,max:5,initial:0}],
  height: 325,
  render([last], {rect, text, arrow, line, dot, C}) {
    const x = [1,4,2,-1,last], r = [2,0,-2,1,0], h = x.map((v,i)=>v+r[i]);
    const total = 25 + last*last, mean = total/5;
    let svg = text(26,22,'Column',19,C.muted,'start',600);
    for (const [j,label] of ['x','r','h = x + r','h²'].entries())
      svg += text(26,62+38*j,label,20,C.ink,'start',600);
    for (let i=0; i<5; i++) {
      const cx = 175+100*i, color = i===0 ? C.blue : i===4 ? C.orange : C.ink;
      svg += text(cx,22,i,19,color,'middle',650)
        +rect(cx-47,43,94,151,i===0 ? C.sky : i===4 ? C.sand : C.faint)
        +line(cx-41,119,cx+41,119,C.rule)
        +line(cx,194,cx,211,C.teal,2);
      for(const [j,v] of [x[i],r[i],h[i],h[i]*h[i]].entries())
        svg += text(cx,62+38*j,v,21,color,'middle',j>=2 ? 700 : 500);
    }
    svg += line(175,211,575,211,C.teal,2)+dot(375,211,3,C.teal)
      +arrow(375,211,375,231,C.teal)
      +rect(129,232,492,37,C.mint)
      +text(375,251,'Mean square  =  '+total+' / 5  =  '+mean,21,C.teal,'middle',650)
      +text(24,299,'First output',20,C.blue,'start',600)
      +text(375,299,'3 / √'+mean+'  ≈  '+(3/Math.sqrt(mean)).toFixed(3),23,C.blue,'middle',700);
    return {svg,note:'With unit weights and ε omitted, the numerator in column 0 stays at 3. Column 4 contributes '+last*last+' to the sum of squares.'};
  }
});

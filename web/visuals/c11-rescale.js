GPUFigures.add({
  id:'c11-rescale',full:'ch09-fig02',
  title:'What changes when a larger score arrives?',
  printCaption:'Raising the maximum from 3 to 5 multiplies both old sums by exp(−2). The final weighted sum divided by the weight sum is about 0.49894.',
  controls:[{label:'Last score',min:1,max:7,initial:5}],
  steps:['First tile','Rescale','Add tile','Divide'],printStep:3,height:270,
  render([last],{text,block,rect,line,C},step){
    const scores=[1,3,2,last], values=[2,-1,4,0.5];
    const m=step?Math.max(3,last):3, a=Math.exp(3-m);
    let sum=0, out=0;
    let svg=text(18,29,'Score',17,C.muted,'start')+text(18,88,'Weight',17,C.muted,'start')
      +text(18,170,'Value',17,C.muted,'start')+line(352,10,352,189,C.rule,2,'5 4');
    scores.forEach((score,i)=>{
      const x=147+136*i, active=i<2||step>1, old=i<2;
      let w=Math.exp(score-m);
      if(active){sum+=w;out+=w*values[i];}
      svg+=block(x-45,10,90,38,score,old?C.sky:!step?C.faint:C.mint,old?C.blue:C.teal,20)
        +rect(x-25,59,50,58,C.faint)
        +(active?rect(x-25,117-58*w,50,58*w,old?C.blue:C.teal,'none',0):'')
        +text(x,135,active?w.toFixed(4):'–',18,active?C.ink:C.muted)
        +text(x,170,values[i],19,active?C.ink:C.muted);
    });
    svg+=block(14,202,612,54,step===1?'Old sums × '+a.toFixed(5)+'     ·     new maximum = '+m:
      step===3?out.toFixed(5)+' ÷ '+sum.toFixed(5)+' = '+(out/sum).toFixed(5):
      'Weight sum = '+sum.toFixed(5)+'     ·     Weighted sum = '+out.toFixed(5),C.lilac,C.purple,19);
    return {svg,note:['Subtract the first maximum, 3, before exponentiating. Only the two blue scores contribute so far.',m===3?'The maximum stays at 3. The old weights keep their scale.':'The maximum rises to '+m+'. Shrink both blue weights by exp(3 − '+m+') before adding the new tile.','Use the same maximum for all four weights. Add each green weight to the denominator and its product with the value to the numerator.','Divide once at the end. The bars reconstruct individual weights for clarity. The kernel only needs the running sums and maximum.'][step]};
  }
});

GPUFigures.add({
  id: 'c11-causal-tail',
  title: 'Why does the last CTA still visit 128 tiles?',
  printCaption: 'With 128 query CTAs and no second wave, skipping future tiles cuts total visits from 16,384 to 8,256. The last CTA still processes all 128 key tiles.',
  controls: [
    {label:'Query CTA',min:0,max:127,initial:15},
    {label:'Schedule',options:['Skip future tiles','Visit every tile'],initial:0}
  ],
  height: 325,
  render([cta,all],{rect,text,line,dot,C}){
    const count=all?128:cta+1, dx=3.5, x=83+dx*(cta+0.5);
    let svg=text(320,19,'Key tiles visited per CTA   ·   64 queries per CTA',20,C.ink,'middle',650);
    const base=233;
    for(const n of [0,32,64,96,128]){
      const y=base-n*1.4;
      svg+=line(80,y,533,y,C.rule)+text(65,y,n,18,C.muted,'end');
    }
    for(let i=0;i<128;i++){
      const h=(all?128:i+1)*1.4;
      svg+=rect(83+dx*i,base-h,dx,h,i===cta?C.orange:i===127?C.blue:C.mint,'none',0);
    }
    for(const n of [0,32,64,96,127])
      svg+=text(83+(n+0.5)*dx,252,n,17,C.muted);
    svg+=dot(x,base-count*1.4,5,C.orange)
      +text(584,55,'128',19,C.blue,'middle',650)
      +text(584,80,'tiles',18,C.blue)
      +line(535,55,559,55,C.blue,2)
      +text(320,284,'CTA '+cta+'   ·   queries '+(cta*64)+'–'+(cta*64+63)+'   ·   '+count+(count===1?' visit':' visits'),20,C.orange,'middle',650)
      +text(320,311,(all?'16,384':'8,256')+' visits in total   ·   longest CTA still needs 128',19,C.ink,'middle',600);
    return {svg,note:'This is a count of tile visits for one head of length 8,192. Actual time also depends on the cost of masking, the order of launches and the work available to idle SMs.'};
  }
});

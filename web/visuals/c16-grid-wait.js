GPUFigures.add({
  id:'c16-grid-wait',
  title:'Can the last CTA reach the grid barrier?',
  printCaption:'With one resident slot on each of 148 SMs, the 148th arrival takes the last free slot. The 149th CTA cannot start while the others wait for it.',
  controls:[{label:'Participants',options:['148','149','296'],initial:1}],
  height:306,
  render([choice],{grid,rect,line,text,block,C}){
    const n=[148,149,296][choice], stuck=n>148;
    let svg=text(16,18,'148 resident slots',20,C.ink,'start',700)
      +text(620,18,'Target    '+n+' arrivals',20,C.ink,'end',700);
    for(let step=0;step<2;step++){
      const y=46+99*step, count=147+step, done=count===n;
      const color=done?C.teal:step?C.red:C.blue;
      svg+=text(16,y+12,count+' arrivals',19,color,'start',700)
        +text(287,y+12,(148-count)+' free '+(step?'slots':'slot'),19,C.muted)
        +text(621,y+12,(n-count)+' yet to start',19,C.muted,'end');
      svg+=grid(16,y+33,37,4,16.5,13,(r,c,x,top)=>{
        const used=r*37+c<count;
        return rect(x,top,13,10,used?color:C.paper,used?'none':C.orange,1,2);
      });
    }
    svg+=block(16,248,608,46,stuck?'All 148 wait. No slot can open.':'All 148 arrive. The barrier can release.',stuck?C.rose:C.mint,stuck?C.red:C.teal,20);
    return {svg,note:'Each square represents one SM slot. '+(stuck?'The '+(n-148)+' queued CTA'+(n-148===1?' needs':'s need')+' a slot held by a waiting block.':'This grid fits. A cooperative launch is still required to guarantee that the blocks can run together.')};
  }
});

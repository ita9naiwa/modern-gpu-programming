GPUFigures.add({
  id:'c16-wave',full:'ch16-fig03',
  title:'How much work fits in the last wave?',
  printCaption:'For 160 whole tiles on 148 SMs at one tile per SM per wave, the second wave uses 12 slots and leaves 136 idle. The two-wave utilization bound is 54.05 percent.',
  controls:[{label:'Tiles',min:148,max:296,initial:160}],height:218,
  render([t],{text,block,rect,grid,C}){
    let svg='';
    for(let i=0;i<2;i++){
      let filled=i?t-148:148;
      svg+=text(18,45+i*76,'Wave '+(i+1),17,C.muted,'start')
        +grid(99,16+i*76,37,4,12,15,(r,c,x,y)=>rect(x,y,10,13,r*37+c<filled?i?C.teal:C.blue:C.faint,'none',2))
        +text(615,45+i*76,filled,20,C.ink,'end');
    }
    let waves=Math.ceil(t/148);
    svg+=block(18,165,598,43,t+' / '+waves*148+' slots = '+(100*t/(waves*148)).toFixed(2)+'% utilization',C.sky,C.blue,19);
    return {svg,note:t===148?'One wave fills every SM. Add one tile to force a second wave.':'The final wave leaves '+(296-t)+' idle slots if whole tiles cost the same. A split-K schedule can distribute smaller pieces but must combine partial results.'};
  }
});

GPUFigures.add({
  id: 'c11-tile-workers',
  title: 'Which thread loads the key for query 997?',
  printCaption: 'In the final CuTe tile, thread 5 loads key and value 997. Thread 37 uses both to update query 997. Thread 45 has no valid query but must still reach both barriers.',
  controls: [
    {label:'Key tile',options:['First','Penultimate','Last'],initial:2},
    {label:'Loader thread',min:0,max:31,initial:5}
  ],
  height: 347,
  render([tile,t], {text,line,rect,block,arrow,C}) {
    const start=[0,960,992][tile], key=start+t, valid=key<1000;
    const first=valid?'K, V row '+key:'Zero fill';
    let svg=text(320,20,'CTA 15   ·   N = 1,000   ·   K/V starts at '+start,21,C.ink,'middle',650);
    const x=[112,320,528];
    [t,37,45].forEach((id,i)=>{
      const color=[C.blue,C.teal,C.muted][i], cx=x[i];
      svg+=text(cx,61,'Thread '+id,20,color,'middle',650)
        +block(cx-93,83,186,39,i===0?first:'No K/V load',i===0?C.sky:C.faint,color,19)
        +line(cx,122,cx,135,color,2)
        +line(cx,160,cx,179,color,2)
        +block(cx-93,180,186,40,i===2?'No query':'Query '+(960+id),i===2?C.faint:C.mint,i===2?C.muted:C.teal,20)
        +line(cx,220,cx,234,color,2);
    });
    for (const [y,label] of [[135,'Barrier 1    ·    Shared K and V are ready'],[234,'Barrier 2    ·    Shared storage can be reused']])
      svg+=block(12,y,616,26,label,C.ink,C.paper,18);
    svg+=text(320,286,'Thread 37   ·   '+(valid?'rS['+t+'] uses sK['+t+', :]':'key '+key+' is out of range'),20,C.blue,'middle',600)
      +text(320,320,valid?'The weight multiplies sV['+t+', 2] in rO[2].':'The update skips position '+t+' in this tile.',20,C.teal,'middle',600);
    return {svg,note:'Only threads 0–31 load shared rows. All 64 threads reach both barriers, including the 24 with query indices beyond 999.'};
  }
});

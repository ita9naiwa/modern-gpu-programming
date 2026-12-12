GPUFigures.add({
  id: 'c01-ownership',
  full: 'ch01-fig01',
  title: 'Where does a single thread run?',
  steps: ['Grid', 'One CTA', 'One warp'],
  printStep: 1,
  printCaption: 'Each of the six example CTAs has 128 threads. One SM hosts all four warps of a CTA. Thread 77 is lane 13 of warp 2 in its CTA.',
  controls: [{label:'Thread in CTA',min:0,max:127,initial:77}],
  height: 238,
  render([t], {block,rect,text,grid,arrow,C}, step) {
    const w = t >> 5, lane = t % 32;
    let svg = text(16,22,'6 CTAs  ×  128 threads',19,C.ink,'start',600);
    svg += text(624,22,'Thread ' + t + ' in CTA 5',19,C.blue,'end',600);
    if (step === 0) {
      svg += grid(16,64,3,2,100,60,(r,c,x,y) => {
        const b = r*3+c;
        return block(x,y,94,54,'CTA '+b,b===5?C.blue:C.faint,b===5?C.paper:C.ink);
      });
      svg += arrow(312,153,390,153,C.blue,3);
      svg += block(395,64,224,54,'SM 0',C.faint,C.muted);
      svg += block(395,124,224,54,'SM 1',C.sky,C.blue);
      svg += text(165,208,'Grid',17,C.muted) + text(507,208,'Example placement',17,C.muted);
      return {svg,note:'A grid launches CTAs. Each CTA is assigned to one SM, and one SM may host several CTAs at once.'};
    }
    svg += grid(16,55,32,4,13,39,(r,c,x,y) =>
      rect(x,y,11,34,r !== w ? C.faint : c===lane ? C.orange : C.blue,'none',2));
    for (let i=0;i<4;i++) {
      svg += text(451,72+39*i,'Warp '+i+'   ·   '+32*i+'–'+(32*i+31),18,i===w?C.blue:C.muted,'start',i===w?700:500);
    }
    if (step===1) return {svg,note:'Four rows of 32 threads make this CTA. Thread '+t+' belongs to warp '+w+'. Change the thread number across a multiple of 32.'};
    svg += text(16,227,t+' = '+w+' × 32 + '+lane,18,C.orange,'start',700);
    svg += text(624,227,'Lane '+lane,18,C.orange,'end',700);
    return {svg,note:'Warp '+w+' starts at thread '+w*32+'. Count from zero within its row to find the orange lane.'};
  }
});

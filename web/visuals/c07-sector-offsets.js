GPUFigures.add({
  id: 'c07-sector-offsets',
  title: 'How many sectors carry the three neighboring loads?',
  printCaption: 'At k = 3, three neighboring lanes in the first kernel read A from three separate sectors. In the second kernel the three B values fit in one sector. Offsets count FP32 values from the start of each matrix.',
  controls: [{label:'k', min:0, max:7, initial:3}],
  height: 368,
  render([k], {rect,text,line,C}) {
    let svg = text(12,19,'Step 1   ·   A at k = '+k,21,C.blue,'start',700)
      + text(627,19,'Each box holds 8 floats (32 B)',18,C.muted,'end')
      + text(627,205,'Offsets in floats',18,C.muted,'end');
    const colors = [C.blue,C.orange,C.teal];
    // Three different sectors above, three distinct words in the same sector below.
    for(let i=0;i<3;i++) {
      const lane=16+i, x=110+210*i, color=colors[i];
      svg += text(x,56,'Lane '+lane+'   C['+lane+', 2]',18,C.ink,'middle',600)
        + text(x,86,'A['+lane+', '+k+']',19,color,'middle',700)
        + rect(x-93,105,186,36,C.paper,C.muted,3,1.5)
        + text(x,162,lane*4096+k,20,color,'middle',650)
        + text(x,238,'Lane '+(1+i)+'   C[17, '+(1+i)+']',18,C.ink,'middle',600)
        + text(x,267,'B['+k+', '+(i+1)+']',19,color,'middle',700);
      for(let j=0;j<8;j++) {
        svg += rect(x-87+22*j,110,20,26,j===k?color:C.faint,'none',1);
      }
    }
    svg += line(12,184,628,184)
      + text(12,205,'Step 2   ·   B at k = '+k,21,C.teal,'start',700)
      + rect(16,286,608,36,C.paper,C.muted,3,1.5);
    for(let j=0;j<8;j++) {
      const color=colors[j-1];
      svg += rect(21+75*j,291,73,26,color||C.faint,'none',1);
      svg += text(57.5+75*j,304,k*4096+j,18,color?C.paper:C.muted,'middle',color?650:400);
    }
    svg += text(320,346,'The other five words serve lanes 0 and 4–7.',18,C.muted);
    return {svg,note:'Orange marks the load for C[17, 2]. The A offsets differ by 4,096 floats, or 512 sectors. The B offsets differ by one float. Both matrices start on sector boundaries.'};
  }
});

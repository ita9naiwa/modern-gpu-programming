GPUFigures.add({
  id: 'c07-rectangular-store',
  title: 'Where does the output mapping wrap to the next row?',
  printCaption: 'Each small rectangle covers eight rows and four columns of C. With a divisor of eight, thread 8 starts a new row of tiles too early. A divisor of 32 places its first store at row 0, column 32.',
  controls: [{label:'Thread ID',min:0,max:255,initial:8}],
  height: 312,
  render([tid], {rect,text,line,arrow,C}) {
    let svg=text(320,16,'Thread '+tid+'   ·   64 × 128 output',21,C.ink,'middle',650);
    // Show the same 8-by-32 rectangle of in-bounds tiles for both mappings.
    for (const [x0,divisor,color,fill] of [[16,8,C.red,C.sky],[336,32,C.teal,C.mint]]) {
      const cx=x0+144, tr=Math.floor(tid/divisor),tc=tid%divisor;
      const valid=tr<8;
      svg+=text(cx,52,divisor+' thread tiles per row',19,color,'middle',650)
        +text(cx,84,'C['+(tr*8)+', '+(tc*4)+']',21,valid?C.orange:C.red,'middle',700);
      for(let i=0;i<8;i++) {
        for(let j=0;j<32;j++) {
          const hit=i===tr && j===tc;
          const cell=hit?C.orange:j>=divisor?C.rose:fill;
          svg+=rect(x0+9*j,107+i*18,8,17,cell,'none',1);
        }
      }
      if(valid) svg+=rect(x0+9*tc-1,106+18*tr,10,19,'none',C.orange,1,1.5);
      else svg+=arrow(x0+9*tc+4,253,x0+9*tc+4,267,C.red,2);
      if(divisor===8) {
        svg+=line(x0+72,106,x0+72,251,C.red,1.5)
          +text(x0+180,166,'Columns 32–127',19,C.red,'middle',650)
          +text(x0+180,194,'never written',19,C.red);
      }
      svg+=text(cx,285,valid ? (divisor===8 ? 'Only 64 threads fit' : 'All 256 threads fit') : 'All 32 stores out of bounds',19,color,'middle',650);
    }
    return {svg, note:'Orange marks the selected tile. Thread '+tid+' starts at row '+(8*Math.floor(tid/8))+' with the old divisor and row '+(8*Math.floor(tid/32))+' with the corrected one. The last valid row is 63.'};
  }
});

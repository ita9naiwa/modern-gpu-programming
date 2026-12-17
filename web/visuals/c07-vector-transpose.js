GPUFigures.add({
  id: 'c07-vector-transpose',
  title: 'How does transposing A change the reads by thread 32?',
  printCaption: 'Thread 32 reads eight values from rows 16 through 23 of A. At dot = 3 their offsets in shared memory are eight floats apart in step 5. In step 6 the same values occupy two aligned groups of four floats.',
  controls: [{label:'dot', min:0, max:7, initial:3}],
  height: 398,
  render([k], {text,rect,line,C}) {
    let svg='';
    const left=24, right=341;
    for (const [x0,label,pitch] of [[left,'Step 5   ·   sA[row, '+k+']',8],[right,'Step 6   ·   sA['+k+', row]',128]]) {
      const tr=pitch===128, xmid=x0+137;
      svg+=text(xmid,20,label,21,C.ink,'middle',650)
        +text(xmid,51,tr?'Rows 16–23 of A':'Columns 0–7 of A',18,C.muted);
      for(let i=0;i<8;i++) {
        const y=98+i*24;
        svg+=text(x0+29+i*31,76,tr?i+16:i,16,C.muted)
          +text(x0,y+11,tr?i:i+16,16,C.muted);
        for (let j=0;j<8;j++) {
          const row=tr?j:i, dot=tr?i:j, selected=dot===k;
          const color=row===1?C.orange:row<4?C.blue:C.teal;
          svg+=rect(x0+15+j*31,y,29,22,selected?color:C.faint,'none',2);
        }
      }
      svg+=text(xmid,311,tr?'Stride 1   ·   two vectors':'Stride 8   ·   eight words',19,tr?C.teal:C.blue,'middle',600);
    }
    // Each entry in the lower strip corresponds to the same A row above.
    for(let i=0;i<8;i++) {
      const x=111+64*i+(i>=4?9:0), color=i===1?C.orange:i<4?C.blue:C.teal;
      for(const [y,v] of [[347,(i+16)*8+k],[378,k*128+16+i]]) {
        svg+=rect(x,y-14,60,28,color)
          +text(x+30,y,v,19,C.paper,'middle',600);
      }
    }
    svg+=text(17,347,'Step 5',18,C.ink,'start',600)
      +text(17,378,'Step 6',18,C.ink,'start',600)
      +line(321,10,321,321,C.rule);
    const old=17*8+k, now=k*128+17;
    return {svg,note:'The grids show a window into each tile. The strips list float offsets in order of A row. Orange marks A[17, '+k+'], which moves from offset '+old+' to '+now+'.'};
  }
});

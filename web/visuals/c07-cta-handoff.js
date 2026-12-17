GPUFigures.add({
  id: 'c07-cta-handoff',
  title: 'Which threads copy the two operands for thread (2, 17)?',
  printCaption: 'Thread (3, 17) copies the 6 and thread (2, 3) copies the 5. After the block barrier, thread (2, 17) reads both values from shared memory for its update at k = 3.',
  controls: [{label:'k in the first slice', min:0, max:31, initial:3}],
  height: 243,
  render([k], {text,block,line,arrow,rect,C}) {
    let svg=text(97,22,'Copying thread',19,C.ink,'middle',650)
      +text(302,22,'Shared memory',19,C.ink,'middle',650)
      +text(528,22,'Thread (2, 17)',19,C.ink,'middle',650);
    for (const [y,thread,src,self,color,fill] of [
      [78,'('+k+', 17)','A[17, '+k+']', k===2,C.blue,C.sky],
      [174,'(2, '+k+')','B['+k+', 2]', k===17,C.teal,C.mint]
    ]) {
      const v = k===3 ? (y===78 ? ' = 6' : ' = 5') : '';
      svg+=rect(8,y-36,178,72,fill,self?C.orange:'none',5,2)
        +text(97,y-15,thread,20,color,'middle',700)
        +text(97,y+15,src+v,19,color)
        +arrow(190,y,221,y,color,2.5)
        +block(225,y-24,154,48,'s'+src,fill,color,20)
        +arrow(383,y,448,y+(y===78?24:-24),color,2.5);
    }
    svg+=line(408,43,408,209,C.muted,2,'5 4')
      +text(408,226,'Block barrier',17,C.muted,'middle',600)
      +rect(451,72,177,108,C.sand)
      +text(540,98,'C[17, 2]',22,C.orange,'middle',700)
      +text(540,128,'k = '+k,19,C.ink)
      +text(540,158,k===3?'Add 6 × 5':'Add A × B',21,C.orange,'middle',600);
    const own=k===2?'A[17, 2]':k===17?'B[17, 2]':'';
    return {svg,note:own ? 'The outlined thread copies '+own+' itself. The other operand still comes from a neighbor.' :
      'Both operands come from neighbors. At k = 2 the thread uses its own copy of A, and at k = 17 its own copy of B.'};
  }
});

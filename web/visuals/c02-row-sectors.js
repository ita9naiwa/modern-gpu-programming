GPUFigures.add({
  id:'c02-row-sectors',
  title:"Which rows cross a 32-byte boundary?",
  printCaption:"At a pitch of 4,100 FP16 elements, rows 3 and 7 each start 24 bytes into a sector. The 16 bytes in each of these rows span two sectors.",
  controls:[{"label":"Pitch","options":["4096","4100"],"initial":1}],
  height:345,
  render([p],{text,rect,line,C}){
    let svg=text(16,20,'Row',18,C.muted,'start')+text(102,20,'First byte',18,C.muted)
      +text(269,20,'First sector',18,C.muted)+text(481,20,'Next sector',18,C.muted)+text(606,20,'Count',16,C.muted);
    for(let r=0;r<8;r++){
      const start=p*8*r%32,y=44+31*r;
      svg+=text(34,y+13,r,18,C.ink)+text(103,y+13,start,18,C.ink);
      for(let i=0;i<8;i++){
        const used=i*8>=start&&i*8<start+16;
        svg+=rect(163+54*i,y,51,26,used?(i>=4?C.orange:C.blue):C.faint,'none',3);
      }
      svg+=text(615,y+13,start===24?2:1,18,start===24?C.orange:C.blue,'middle',650);
    }
    svg+=line(377.5,37,377.5,291,C.ink,2)
      +text(320,319,'8 B per box    ·    128 B written    ·    '+(p?'10 sectors    ·    40%':'8 sectors    ·    50%'),19,C.ink,'middle',600);
    return {svg,note:'Each line starts at the sector containing the first byte of that row. The count on the right includes every sector the row touches.'};
  }
});

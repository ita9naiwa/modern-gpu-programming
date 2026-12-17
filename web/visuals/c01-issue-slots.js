GPUFigures.add({
  id:'c01-issue-slots',
  title:'What can issue while warp A waits?',
  printCaption:'Warp A issues in cycles 0 and 1, waits four cycles and resumes in cycle 6. Warps B and C fill the four idle slots.',
  controls:[{label:'Warps available',options:['A','A, B','A, B, C'],initial:2}],
  height:218,
  render([extra], {block,text,line,C}){
    const rows=['AA....AA',['AA....AA','AABB..AA','AABBCCAA'][extra]];
    let svg=text(16,20,'Cycle',19,C.muted,'start');
    for(let i=0;i<8;i++) svg+=text(158+62*i,20,i,20,C.muted);
    rows.forEach((schedule,j)=>{
      const y=43+59*j;
      svg+=text(16,y+23,j===0?'A alone':['A alone','A, B','A, B, C'][extra],20,C.ink,'start',600);
      [...schedule].forEach((warp,i)=>{
        const idle=warp==='.';
        svg+=block(129+i*62,y,58,46,idle?'–':warp,
          {A:C.blue,B:C.teal,C:C.purple,'.':C.faint}[warp],idle?C.muted:C.paper,22);
      });
    });
    svg+=line(253,157,253,170,C.orange,2)+line(253,170,497,170,C.orange,2)
      +line(497,170,497,157,C.orange,2)+text(375,194,'A waits for its load',20,C.orange,'middle',600);
    const count=4+2*extra;
    return {svg,note:'The second schedule uses '+count+' of 8 issue slots. Warp A resumes in cycle 6.'};
  }
});

GPUFigures.add({
  id:'c02-tile-indices',
  title:"Logical divide with a noncontiguous input",
  printCaption:"The first thread selects indices 0, 2, 4 and 6. Applying A sends them to offsets 0, 4, 1 and 5.",
  controls:[{"label":"Thread","min":0,"max":5,"initial":0}],
  height:233,
  render([t],{text,block,arrow,C}){
    const base=8*Math.floor(t/2),j0=base+t%2;
    const x=i=>146+65*i;
    let svg=text(320,19,'Thread '+t+'     ·     starting index '+j0,21,C.ink,'middle',650);
    svg+=text(16,64,'Index',19,C.blue,'start',600)+text(16,161,'Offset',19,C.teal,'start',600);
    const values=[];
    for(let k=0;k<2;k++)for(let j=0;j<8;j++){
      const o=2*(j%4)+Math.floor(j/4),picked=j%2===t%2;
      if(picked!==Boolean(k))continue;
      svg+=block(x(j)-29,44,58,40,base+j,picked?C.blue:C.faint,picked?C.paper:C.muted,20)
        +block(x(o)-29,141,58,40,base+o,picked?C.teal:C.faint,picked?C.paper:C.muted,20);
      svg+=arrow(x(j),88,x(o),137,picked?C.teal:C.rule,picked?2.8:1.4);
      if(picked)values.push(base+o);
    }
    svg+=text(320,212,'Offsets in read order     ·     '+values.join('   →   '),20,C.ink);
    return {svg,note:'In each group of eight, A maps the first four indices to even offsets and the next four to odd offsets.'};
  }
});

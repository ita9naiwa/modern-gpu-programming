GPUFigures.add({
  id: 'c11-warp-split',
  title: 'Which warp owns the output for query 997?',
  printCaption: 'Splitting a tile by keys leaves both warps with a partial answer for query 997. Splitting by queries gives one warp all the keys for that row.',
  controls: [{label:'Query row', min:994,max:1001,initial:997}],
  height: 339,
  render([q], {rect,text,line,arrow,C}) {
    const row=q-994;
    let svg=text(320,17,'Eight queries × eight keys in one CTA',20,C.ink,'middle',600);
    for(const [panel,left,title] of [[0,65,'Split keys'],[1,389,'Split queries']]){
      const cx=left+112;
      svg+=text(cx,52,title,21,C.ink,'middle',700);
      for(let i=0;i<8;i++){
        const y=75+23*i;
        svg+=text(left-9,y+10,994+i,16,i===row?C.ink:C.muted,'end',i===row?700:500);
        for(let j=0;j<8;j++){
          const a=panel===0?j<4:i<4;
          svg+=rect(left+28*j,y,26,21,i===row?(a?C.blue:C.teal):(a?C.sky:C.mint),'none',2);
        }
      }
      if(panel===0) {
        svg+=line(cx-1,72,cx-1,259,C.ink,1.3,'3 3')
          +arrow(cx-56,264,cx-15,295,C.blue,2.5)+arrow(cx+56,264,cx+15,295,C.teal,2.5)
          +text(cx,315,'Merge both partials',20,C.ink,'middle',650);
      } else {
        const color=row<4?C.blue:C.teal;
        svg+=line(left-1,166,left+224,166,C.ink,1.3,'3 3')
          +arrow(cx,264,cx,295,color,2.5)
          +text(cx,315,'Warp '+(row<4?0:1)+' finishes row '+q,19,color,'middle',650);
      }
    }
    return {svg,note:'Blue marks warp 0 and green marks warp 1. The darker cells are the scores for row '+q+'. Splitting the queries leaves the row intact.'};
  }
});

GPUFigures.add({
  id:'c01-copy-orders',
  title:'Where does 17 go in memory?',
  printCaption:'The source groups four entries per column and the destination groups three per row. The value 17 moves from offset 6 to offset 7 while staying in cell (2, 1).',
  controls:[{label:'Row of 17',min:0,max:3,initial:2},{label:'Column of 17',min:0,max:2,initial:1}],
  height:282,
  render([r,c],{text,rect,arrow,C}){
    const src=4*c+r,dst=3*r+c;
    let svg=text(320,17,'Cell ('+r+', '+c+')    ·    dst['+dst+'] = src['+src+']',21,C.ink,'middle',650,true);
    for(const [width,y,selected,ink,tint] of [[4,94,src,C.blue,C.sky],[3,180,dst,C.teal,C.mint]]){
      for(let i=0;i<12;i++){
        const x=20+i*50,active=i===selected;
        svg+=rect(x+2,y,46,39,active?ink:tint,'none',3);
        if(active)svg+=text(x+25,y+19.5,'17',22,C.paper,'middle',700);
        svg+=text(x+25,y===94?78:235,i,18,active?ink:C.muted,'middle',active?700:500);
        if(i%width===0){
          const Y=y===94?47:264;
          svg+=rect(x+2,Y-14,width*50-4,28,tint,'none',2)
            +text(x+25*width,Y,(width===4?'Column ':'Row ')+i/width,19,ink,'middle',600);
        }
      }
    }
    svg+=arrow(45+50*src,136,45+50*dst,177,C.orange,3);
    return {svg,note:'The numbers outside the boxes are offsets. In the input, '+c+' × 4 + '+r+' = '+src+'. In the output, '+r+' × 3 + '+c+' = '+dst+'.'};
  }
});

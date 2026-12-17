GPUFigures.add({
  id:'c17-tmem-fields',
  title:'Why does moving one TMEM lane add 65,536?',
  printCaption:'A step from lane 36 to 37 changes the high half of the TMEM address from 0024 to 0025 in hexadecimal. The low half still holds column 96, or 0060.',
  controls:[{label:'Move one position',options:['Down one lane','Across one column'],initial:0}],
  height:294,
  render([across],{text,rect,arrow,line,C}){
    const hex=x=>x.toString(16).padStart(4,'0');
    const before=[across?37:36,across?95:96],after=[37,96];
    const X=i=>17+(31-i)*19;
    let svg='';
    for(const [i,j,label,ink,tint] of [[31,23,'',C.muted,C.faint],[22,16,'Lane',C.blue,C.sky],[15,9,'',C.muted,C.faint],[8,0,'Column',C.teal,C.mint]]){
      const x=X(i),w=19*(i-j+1)-2;
      svg+=rect(x,5,w,33,tint,'none',3)
        +text(x+w/2,21,(label?label+'  ':'')+i+'–'+j,18,ink,'middle',600);
    }
    [before,after].forEach(([lane,col],row)=>{
      const y=46+104*row,addr=(lane<<16)|col;
      for(let i=31;i>=0;i--){
        const color=i>=16&&i<=22?C.blue:i<9?C.teal:C.muted;
        const bit=(addr>>>i)&1;
        svg+=rect(X(i),y,17,33,bit?color:C.faint,'none',2)
          +text(X(i)+8.5,y+16,bit,17,bit?C.paper:color);
      }
      svg+=text(159,y+56,'Lane '+lane+'    0x'+hex(lane),20,C.blue,'middle',600)
        +text(484,y+56,'Column '+col+'    0x'+hex(col),20,C.teal,'middle',600);
    });
    svg+=line(320,41,320,218,C.ink,2)
      +arrow(across?614.5:310.5,117,across?614.5:310.5,146,C.orange,3)
      +text(320,257,'0x00250060 − 0x'+hex(before[0])+hex(before[1])+' = '+(across?'0x00000001':'0x00010000'),21,C.orange,'middle',700,true);
    return {svg,note:across?'Column 95 advances to 96. The low half increases by one while lane 37 stays fixed.':'Bit 16 has weight 65,536. The column index occupies bits 8 through 0 and stays fixed.'};
  }
});

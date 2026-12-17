GPUFigures.add({
  id:'c16-clc-rank',
  title:'How does a peer recover its tile from the CLC response?',
  printCaption:'In this SM103 build the low bit of R6 is set. Rank 2 adds one to the y coordinate in the low half of R5, giving tile (28, 11, 3).',
  controls:[{label:'Cluster rank',options:['0','1','2','3'],initial:2},{label:'Bit 0 of R6',options:['Clear','Set'],initial:1}],
  height:319,
  render([rank,ok],{text,rect,block,line,grid,C}){
    const base=[0x1c,0x0003000a&0xffff,0x0003000a>>>16];
    let svg=text(16,19,'R6 bit 0 = '+ok,20,ok?C.teal:C.red,'start',700)
      +text(623,19,ok?'Coordinates valid':'Skip the coordinate query',20,ok?C.teal:C.red,'end',700);
    if(!ok){
      svg+=block(16,80,608,74,'No tile assigned to this cluster',C.rose,C.red,21)
        +text(320,196,'Stop issuing requests.',20,C.ink,'middle',650)
        +text(320,240,'Drain requests already in flight.',20,C.ink);
      return {svg,note:'An unsuccessful request has no usable coordinates. A request issued earlier can still return work.'};
    }
    svg+=text(165,56,'R4',18,C.muted,'middle',600)
      +text(471,56,'R5',18,C.muted,'middle',600)
      +block(16,73,299,41,'0x0000001c',C.sky,C.blue,20)
      +block(322,73,148,41,'0003',C.lilac,C.purple,20)
      +block(472,73,152,41,'000a',C.mint,C.teal,20)
      +text(165,135,'x = 28',19,C.blue,'middle',700)
      +text(396,135,'z = 3',19,C.purple,'middle',700)
      +text(548,135,'y = 10',19,C.teal,'middle',700)
      +line(16,157,624,157,C.rule);
    svg+=grid(16,174,2,2,155,67,(r,c,x,y)=>{
      const i=r*2+c;
      return rect(x,y,149,61,i===rank?C.blue:C.faint)
        +text(x+74.5,y+16,'Rank '+i,17,i===rank?C.paper:C.muted,'middle',600)
        +text(x+74.5,y+42,'('+(base[0]+c)+', '+(base[1]+r)+', 3)',19,i===rank?C.paper:C.ink,'middle',650);
    });
    svg+=text(474,191,'First CTA   (28, 10, 3)',19,C.ink,'middle',600)
      +text(474,239,'Rank '+rank+' adds ('+rank%2+', '+(rank>>1)+', 0)',20,C.blue,'middle',700)
      +text(474,285,'Tile ('+(base[0]+rank%2)+', '+(base[1]+(rank>>1))+', 3)',21,C.ink,'middle',700);
    return {svg,note:'In the 2 × 2 × 1 cluster, x varies fastest. Rank '+rank+' moves '+rank%2+' along x and '+(rank>>1)+' along y. The register layout is specific to this disassembly.'};
  }
});

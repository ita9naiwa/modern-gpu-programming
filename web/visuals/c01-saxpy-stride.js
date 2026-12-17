GPUFigures.add({
  id:'c01-saxpy-stride',
  title:'Which four elements belong to one SAXPY thread?',
  printCaption:'Thread 77 can request elements 77, 333, 589 and 845 independently. At every iteration thread 78 reads the next float.',
  controls:[{label:'First thread shown',min:0,max:252,initial:77}],
  height:298,
  render([t],{text,block,arrow,C}){
    let svg=text(16,25,'Block 0',19,C.muted,'start',600);
    for(let k=0;k<4;k++){
      const x=157+126*k;
      svg+=text(x+41,25,'k = '+k,20,C.ink,'middle',600);
      for(let r=0;r<4;r++){
        const y=52+49*r;
        if(!k)svg+=text(16,y+20,'Thread '+(t+r),19,!r?C.blue:C.ink,'start',r?500:700);
        svg+=block(x,y,82,40,t+r+256*k,r===0?C.blue:r===1?C.mint:C.faint,r===0?C.paper:r===1?C.teal:C.ink,21);
      }
      if(k<3)svg+=arrow(x+86,72,x+122,72,C.blue,2.5);
    }
    svg+=arrow(139,75,139,118,C.teal,2.5)
      +text(17,273,'Next thread   +1',20,C.teal,'start',600)
      +text(620,273,'Next iteration   +256',20,C.blue,'end',600);
    return {svg,note:'The offsets count elements. Thread '+t+' advances by one block of 256 floats between loads. Its neighbor starts just four bytes later.'};
  }
});

GPUFigures.add({
  id:'c12-k1-sectors',
  title:'Which words does one K1 load request?',
  printCaption:'Each sector contains two lanes’ four-word runs. One scalar instruction reads two words per sector. A vector instruction reads all eight.',
  controls:[{label:'Scalar load in each run',options:['First','Second','Third','Fourth'],initial:0}],
  height:274,
  render([v],{text,rect,line,C}) {
    let svg='';
    for(let sector=0;sector<2;sector++){
      const x=130+252*sector;
      svg+=text(x+120,19,'Sector '+sector+'   ·   32 B',20,C.ink,'middle',700)
        +line(x,40,x+240,40,C.muted,2);
      for(let lane=0;lane<2;lane++){
        const left=x+lane*120;
        svg+=text(left+60,63,'Lane '+(sector*2+lane),19,C.muted,'middle',600);
        for(let j=0;j<4;j++){
          const word=8*sector+4*lane+j;
          for(const [y,active,color] of [[86,j===v,C.blue],[153,true,C.teal]]){
            const xx=left+j*30;
            svg+=rect(xx,y,27,48,active?color:C.faint,active?color:C.rule,3)
              +text(xx+13.5,y+24,word,18,active?C.paper:C.muted,'middle',600);
          }
        }
      }
      svg+=line(x+118.5,82,x+118.5,206,C.ink,1.5);
    }
    for(const [y,col,name,width] of [[110,C.blue,'Scalar',4],[177,C.teal,'Vector',16]]){
      svg+=text(12,y-11,name,20,col,'start',700)+text(12,y+13,width+' B / lane',18,col,'start');
    }
    svg+=line(12,220,622,220,C.rule)
      +text(12,246,'Full warp',19,C.ink,'start',700)
      +text(248,246,'128 B in 16 sectors',19,C.blue,'middle',600)
      +text(515,246,'512 B in 16 sectors',19,C.teal,'middle',600);
    return {svg,note:'The numbers are FP32 word offsets. The scalar instruction reads word '+v+' of each four-word run, at byte offset +'+4*v+'. Both instructions touch the same 16 sectors across the warp.'};
  }
});

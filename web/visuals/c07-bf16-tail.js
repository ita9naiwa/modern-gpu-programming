GPUFigures.add({
  id: 'c07-bf16-tail',
  title: 'Does an aligned row have room for the last tile?',
  printCaption: 'At K = 4,100 the last tile contains four data values. Padding to 4,104 completes one 16 B vector. Padding to 4,128 makes all four vectors safe to read from the row.',
  controls: [{label:'K', min:4097, max:4128, initial:4100}],
  height: 308,
  render([k], {text,rect,C}) {
    const tail=k-4096, padded=Math.ceil(tail/8)*8;
    let svg=text(12,20,'Tile for columns 4096–4127',21,C.ink,'start',650)
      +text(627,20,'One square = one BF16 value',18,C.muted,'end');
    for(let g=0;g<4;g++) {
      svg+=text(207+119*g,58,'16 B',18,C.ink,'middle',650);
    }
    for(const [y,label,n] of [[91,'Packed',tail],[162,'Vector',padded],[233,'Tile',32]]) {
      svg+=text(12,y-7,label,19,C.ink,'start',650)
        +text(12,y+16,'Stride '+(4096+n),17,C.muted,'start');
      for(let g=0;g<4;g++) {
        const x=152+119*g;
        const fits=(g+1)*8<=n;
        svg+=rect(x-3,y-15,117,30,C.paper,fits?C.rule:C.red,3,1.4);
        for(let j=0;j<8;j++) {
          const i=g*8+j;
          svg+=rect(x+14*j,y-6,12,12,i<tail?C.blue:i<n?C.teal:C.rose,'none',1);
        }
      }
      svg+=text(385,y+32,(n-tail)+' padded with zero    ·    '+(32-n)+' outside the row',17,C.muted);
    }
    for(const [x,fill,label] of [[50,C.blue,'Data'],[198,C.teal,'Stored zeros'],[404,C.rose,'Needs a guard']]) {
      svg+=rect(x,282,20,18,fill,fill===C.rose?C.red:'none',2)
        +text(x+31,291,label,18,C.ink,'start');
    }
    const mis=k%8;
    return {svg,note:'Columns 4096–4127 form the last tile. '+(mis?'At the packed stride, row 1 starts '+(2*mis)+' bytes past a 16 B boundary.':'The packed stride preserves 16 B alignment.')+' Any position outside the row needs a guard and zero fill.'};
  }
});

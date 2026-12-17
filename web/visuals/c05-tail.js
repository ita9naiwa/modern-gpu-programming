GPUFigures.add({
  id: 'c05-tail',
  title: 'Where does the first invalid access occur?',
  printCaption: 'In block 3, the last warp starts at thread 224. For 1,000 elements the first eight lanes are valid and the remaining 24 need a guard.',
  controls:[{label:'Elements',min:993,max:1024,initial:1000}],
  height:224,
  render([n],{text,rect,line,C}){
    const valid=n-992;
    let svg=text(16,21,'Block 3  ·  Warp 7',21,C.ink,'start',650)
      +text(624,21,valid+' valid   ·   '+(32-valid)+' out of bounds',20,C.red,'end',600);
    for(let i=0;i<32;i++){
      const x=16+19*i;
      svg+=rect(x,68,17,47,i<valid?C.teal:C.rose,i<valid?C.teal:C.red,2);
      if([0,8,16,24,31].includes(i))svg+=text(x+8.5,51,i,17,C.muted);
    }
    const split=15+19*valid;
    svg+=line(split,63,split,124,C.ink,2)
      +text(16,142,'Lane 0 reads 992',18,C.teal,'start',600)
      +text(624,142,'Lane 31 reads 1,023',18,valid===32?C.teal:C.red,'end',600)
      +text(320,189,valid===32?'All indices fit the allocation':'First invalid index   3 × 256 + '+(224+valid)+' = '+n.toLocaleString('en-US'),21,C.ink,'middle',650);
    return {svg,note:valid===32?'All four blocks are full.':'Thread '+(224+valid)+' in block 3 is lane '+valid+' of the last warp. Its first read is already outside the array.'};
  }
});

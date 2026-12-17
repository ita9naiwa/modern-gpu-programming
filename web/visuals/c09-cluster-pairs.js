GPUFigures.add({
  id:'c09-cluster-pairs',
  title:'Which CTA issues the multiply for a cluster rank?',
  printCaption:'Each box encloses one CTA pair in a 4 × 4 cluster. Rank 5 shares a multiply with rank 4, the even-ranked leader in the same row.',
  controls:[{label:'Cluster rank',min:0,max:15,initial:5}],
  height:303,
  render([r],{rect,text,C}){
    const x=r%4,y=r>>2, leader=r&~1;
    let svg='';
    for(let i=0;i<4;i++){
      svg+=text(106+75*i,24,'x='+i,18,i===x?C.blue:C.muted,'middle',600)
        +text(34,78+55*i,'y='+i,18,i===y?C.blue:C.muted,'middle',600);
      for(let j=0;j<2;j++){
        const rank=4*i+2*j,focus=rank===leader;
        const left=74+150*j,top=55+55*i;
        svg+=rect(left,top,140,46,focus?C.sky:C.faint,focus?C.blue:C.rule,7,focus?2:1);
        for(let k=0;k<2;k++){
          const cx=left+32+75*k;
          if(rank+k===r)svg+=rect(cx-25,top+5,50,36,C.blue);
          svg+=text(cx,top+23,rank+k,21,rank+k===r?C.paper:C.ink,'middle',650);
        }
      }
    }
    svg+=text(505,51,'Selected rank',19,C.muted)
      +text(505,87,r+' = '+x+' + 4 × '+y,22,C.blue,'middle',700)
      +text(505,136,'Partner',19,C.muted)
      +text(505,171,r+' ⊕ 1 = '+(r^1),22,C.ink,'middle',650)
      +rect(393,207,224,58,C.mint)
      +text(505,236,'CTA '+leader+' issues the MMA',19,C.teal,'middle',650)
      +text(320,286,'The even rank on the left issues one MMA for the pair.',18,C.muted);
    return {svg,note:'Ranks '+leader+' and '+(leader+1)+' share y = '+y+'. Flipping the low bit changes x by one and leaves y unchanged.'};
  }
});

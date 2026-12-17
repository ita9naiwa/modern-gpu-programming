GPUFigures.add({
  id:'c03-word-owners',
  title:'How often does a warp request the same sector?',
  printCaption:'Lanes 0 and 1 each own four consecutive words in sector 0. Each scalar instruction reads one word per lane and requests the sector again. One vector instruction reads all eight words.',
  controls:[{label:'Sector in the row',min:0,max:15,initial:0}],
  height:330,
  render([s],{text,block,rect,line,C}){
    const x=w=>148+60*w;
    let svg=text(14,22,'Sector '+s,21,C.ink,'start',650);
    for(let pair=0;pair<2;pair++)
      svg+=block(x(pair*4),4,236,36,'Lane '+(2*s+pair),pair?C.mint:C.sky,pair?C.teal:C.blue,21);
    svg+=text(14,65,'Word',19,C.muted,'start');
    for(let w=0;w<8;w++) svg+=text(x(w)+28,65,8*s+w,20,C.ink);
    for(let k=0;k<5;k++){
      const y=k===4?269:86+40*k;
      svg+=text(14,y+16,k===4?'Vector':'Scalar '+(k+1),20,C.ink,'start',600);
      for(let w=0;w<8;w++){
        const used=k===4||w%4===k;
        svg+=rect(x(w),y,56,32,used?(w<4?C.blue:C.teal):C.faint,used?'none':C.rule,3);
      }
    }
    svg+=line(14,253,624,253)+text(386,318,'Each filled cell is a 4 B read',17,C.muted);
    return {svg,note:'Sector '+s+' spans bytes '+(32*s)+' through '+(32*s+31)+'. Across all 16 sectors, four scalar loads request 64 sectors in total. The vector load requests 16.'};
  }
});

GPUFigures.add({
  id: 'c15-scale-strip',
  title: 'Where does each scale byte go?',
  printCaption: 'A lane holds four groups of four bytes. Row 33 uses the second group in lane 1, so its scale in column 2 has offset 16 + 4 + 2 = 22.',
  controls:[{label:'Row',min:0,max:127,initial:33},{label:'Scale column',min:0,max:3,initial:2}],
  height:342,
  render([m,k],{text,block,C}){
    const lane=m%32,g=Math.floor(m/32),offset=16*lane+4*g+k;
    let svg=text(16,21,'One 512-byte atom',21,C.ink,'start',650)
      +text(624,21,'Bytes in each 16-byte strip',19,C.muted,'end');
    const lanes=[...new Set([0,1,lane,31])].sort((a,b)=>a-b);
    if(lanes.length===3)lanes.splice(2,0,2);
    const top=56,step=39;
    for(let j=0;j<4;j++){
      const x=122+126*j;
      svg+=text(x+61,54,4*j+'–'+(4*j+3),18,C.muted,'middle',600);
      lanes.forEach((v,i)=>{
        const y=top+17+i*step,active=v===lane;
        if(!j)svg+=text(16,y+17,'Lane '+v,18,active?C.blue:C.muted,'start',600);
        svg+=block(x,y,122,34,'Row '+(v+32*j),active?(j===g?C.blue:C.sky):C.faint,active?(j===g?C.paper:C.blue):C.muted,18);
      });
    }
    svg+=text(16,259,'Lane '+lane,19,C.blue,'start',650);
    for(let b=0;b<16;b++){
      const active=b===4*g+k;
      svg+=block(122+31.5*b,242,29,33,b,active?C.orange:Math.floor(b/4)===g?C.sky:C.faint,active?C.paper:C.blue,17);
    }
    svg+=text(320,311,'Offset = 16 × '+lane+' + 4 × '+g+' + '+k+' = '+offset,22,C.ink,'middle',650);
    return {svg,note:'Row '+m+' = '+lane+' + 32 × '+g+'. This places column '+k+' at byte '+(4*g+k)+' of lane '+lane+' and byte '+offset+' of the atom.'};
  }
});

GPUFigures.add({
  id:'c02-transpose-read',
  title:'Which bank serves each lane?',
  printCaption:'Lane 2 reads the same cell in both layouts. Padding moves it from offset 64 in bank 0 to offset 66 in bank 2.',
  controls:[{label:'Lane',min:0,max:31,initial:2}],
  height:326,
  render([t],{text,rect,C}){
    let svg=text(320,21,'Lane '+t+' reads tile['+t+', 0]',23,C.ink,'middle',650);
    for(const [pitch,y,color] of [[32,52,C.blue],[33,190,C.teal]]){
      const addr=pitch*t,bank=addr%32;
      svg+=text(20,y+9,'Stride '+pitch,20,color,'start',700)
        +text(615,y+9,'Offset '+t+' × '+pitch+' = '+addr+'    →    Bank '+bank,19,C.ink,'end',600);
      for(let k=0;k<32;k++){
        const x=16+19*k;
        const used=pitch===33||k===0;
        const focus=k===bank;
        svg+=rect(x,y+33,17,30,focus?C.orange:used?color:C.faint,focus?C.orange:C.rule,2);
        if(focus||([0,8,16,24,31].includes(k)&&Math.abs(bank-k)>1))
          svg+=text(x+8.5,y+79,k,16,focus?C.orange:C.muted,'middle',focus?700:500);
      }
      svg+=text(320,y+111,pitch===32?'32 different words in one bank':'One word in each of 32 banks',19,color,'middle',600);
    }
    return {svg,note:'Each box is a bank. Orange marks the bank serving lane '+t+'. The extra slot in each row shifts this lane’s word by '+t+' slots.'};
  }
});

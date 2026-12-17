GPUFigures.add({
  id:'c14-step-skew',
  title:'Why does a skipped batch cause a later timeout?',
  printCaption:'Rank 3 skips step 2. Call 9 pairs different batches even though all ranks send the same number of bytes. Call 17 has no partner on rank 3.',
  controls:[{label:'Step skipped by rank 3',min:0,max:4,initial:2}],
  height:304,
  render([skip],{text,rect,arrow,line,C}){
    const inks=[C.blue,C.teal,C.purple,C.orange,C.red],fills=[C.sky,C.mint,C.lilac,C.sand,C.rose];
    let svg=text(14,24,'Calls',18,C.muted,'start')
      +text(14,78,'Ranks 0–2',18,C.ink,'start',650)+text(14,177,'Rank 3',18,C.ink,'start',650);
    for(let i=0;i<5;i++){
      const x=162+103*i;
      svg+=text(x,24,(1+4*i)+'–'+(4+4*i),19,C.muted);
      for(let r=0;r<2;r++){
        const s=r&&i>=skip?i+1:i,y=78+99*r;
        svg+=rect(x-48,y-27,96,54,s<5?fills[s]:C.paper,s<5?inks[s]:C.red,6)
          +text(x,y,s<5?'Step '+s:'Missing',18,s<5?inks[s]:C.red,'middle',650);
      }
      for(let j=0;j<4;j++){
        const a=x-30+20*j;
        if(i<4)svg+=arrow(a,110,a,146,i<skip?C.teal:C.orange,2);
        else svg+=line(a,110,a,146,C.red,2,'4 3');
      }
    }
    svg+=text(320,238,skip===4?'All 16 paired calls use matching batches.':'Call '+(4*skip+1)+' combines steps '+skip+' and '+(skip+1)+'.',21,C.orange,'middle',650)
      +text(320,276,'Rank 3 makes 16 calls. The other ranks wait at call 17.',20,C.red,'middle',600);
    return {svg,note:'Each arrow pairs a 25 MB bucket by call order. Skipping a step shifts every subsequent call on rank 3 four places earlier.'};
  }
});

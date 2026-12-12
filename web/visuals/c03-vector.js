GPUFigures.add({
  id:'c03-vector',
  title:'One vector load or four scalar loads?',
  printCaption:'For 32 lanes, four scalar FP32 loads per lane and one aligned 128-bit vector load per lane both request 512 bytes. The instruction counts differ.',
  controls:[{label:'Warp instruction',options:['1','2','3','4'],initial:1}],
  height:260,
  render([k],{grid,text,block,line,rect,C}) {
    let svg=text(150,20,'4 B per lane',19,C.blue,'middle',700)+text(485,20,'16 B per lane',19,C.teal,'middle',700);
    svg+=line(320,8,320,246);
    for(let side=0;side<2;side++){
      const x0=side?349:14;
      svg+=grid(x0,51,4,4,70,35,(r,c,x,y)=>{
        const on=side||r<=k;
        return block(x,y,66,31,side?'w'+(4*r+c):'w'+(32*r+c),!on?C.faint:side?C.mint:r===k?C.blue:C.sky,!on?C.muted:side?C.teal:r===k?C.paper:C.blue,16);
      });
      svg+=text(x0+138,209,side?'Four words per lane':'Four lanes per row shown',16,C.muted);
      svg+=text(x0+138,241,side?'512 B in one load':128*(k+1)+' of 512 B',20,side?C.teal:C.blue,'middle',700);
    }
    return {svg,note:'Each scalar instruction covers 32 consecutive words across a warp. On the right each row is one lane, which gets four adjacent words at once.'};
  }
});

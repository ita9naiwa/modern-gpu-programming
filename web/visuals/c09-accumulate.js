GPUFigures.add({
  id:'c09-accumulate',
  title:'When does the running sum restart?',
  printCaption:'The first MMA writes 17. At the start of tile 1, kblk returns to zero but accumulation stays enabled. The MMA adds 53 to the previous 17, giving 70.',
  controls:[{label:'ACCUMULATE test',options:['Either index nonzero','kblk only','k_tile only'],initial:0}],
  height:316,
  render([mode],{text,rect,arrow,line,C}){
    const sums=[], flags=[];
    let total=0, svg='';
    for(let i=0;i<8;i++){
      const add=[i!==0,i%4!==0,i>=4][mode];
      total=(add?total:0)+(i===0?17:i===4?53:0);
      sums.push(total); flags.push(add);
    }
    for(const [label,y] of [['k_tile',23],['kblk',66],['Product sum',108],['Accumulate',151],['C[70, 5]',212]]){
      svg+=text(10,y,label,18,C.muted,'start',600);
    }
    for(let t=0;t<2;t++){
      const left=130+254*t;
      svg+=rect(left,5,242,36,t?C.mint:C.sky)
        +text(left+121,23,t+'   ·   K '+64*t+'–'+(64*t+63),19,t?C.teal:C.blue,'middle',650);
      for(let k=0;k<4;k++){
        const i=t*4+k,x=left+31+60*k,reset=!flags[i],bad=reset&&i>0;
        const ink=bad?C.red:reset?C.blue:C.teal;
        svg+=text(x,66,k,20,C.ink)+text(x,108,k?0:(t?53:17),20,k?C.muted:C.ink,'middle',600)
          +rect(x-25,133,50,36,bad?C.rose:reset?C.sky:C.mint)+text(x,151,reset?'F':'T',20,ink,'middle',700)
          +rect(x-20,192,40,40,bad?C.red:reset?C.blue:C.teal)
          +text(x,212,sums[i],20,C.paper,'middle',700);
        if(!reset)svg+=arrow(x-(k?39:53),212,x-22,212,C.teal,2);
      }
    }
    svg+=line(10,249,630,249,C.rule)
      +text(320,276,['Tile 1 adds to the saved sum   ·   17 + 53 = 70','Tile 1 overwrites 17 with 53','Tile 0 overwrites 17 with zero'][mode],21,mode?C.red:C.teal,'middle',650)
      +text(320,301,'Each arrow carries the previous sum into the next MMA.',17,C.muted);
    return {svg,note:['Only the first instruction of the output tile starts a new sum.','The first instruction of every K tile starts a new sum.','All four instructions of tile 0 start a new sum. Its last three slices contribute zero.'][mode]};
  }
});

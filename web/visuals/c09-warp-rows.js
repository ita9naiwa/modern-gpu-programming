GPUFigures.add({
  id:'c09-warp-rows',
  title:'Which epilogue warp can load a given row?',
  printCaption:'Warps 2 and 6 can both read TMEM row 70. With the epilogue assigned to warps 2–5, warp 2 reads it in lane 6.',
  controls:[{label:'TMEM row',min:0,max:127,initial:70},{label:'Epilogue warps',options:['0–3','2–5','4–7'],initial:1}],
  height:303,
  render([row,group],{rect,text,line,C}){
    const quadrant=Math.floor(row/32), first=group*2;
    let reader,svg=text(15,26,'Warp ID',18,C.muted,'start',600);
    for(let q=0;q<4;q++){
      svg+=text(15,80+q*42,q*32+'–'+(q*32+31),19,q===quadrant?C.teal:C.muted,'start',600);
    }
    for(let w=0;w<8;w++){
      const x=140+64*w,active=w>=first&&w<first+4;
      svg+=rect(x-28,7,56,38,active?C.sky:C.faint)
        +text(x,26,w,20,active?C.blue:C.muted,'middle',650);
      for(let q=0;q<4;q++){
        const y=80+q*42, owns=w%4===q,focus=q===quadrant;
        if(focus&&owns&&active)reader=w;
        svg+=rect(x-28,y-18,56,36,owns?(focus?C.teal:C.blue):focus?C.mint:C.faint);
        if(owns)svg+=text(x,y,'Q'+q,18,C.paper,'middle',650);
      }
    }
    svg+=rect(109+64*first,4,254,223,'none',C.blue,6,2)
      +text(320,248,'Epilogue warps '+first+'–'+(first+3)+' outlined in blue',17,C.blue)
      +text(320,280,'Row '+row+'    →    warp '+reader+'    ·    lane '+row%32,22,C.teal,'middle',700);
    return {svg,note:'Each warp reads one 32-row quadrant with tcgen05.ld.32x32b. Warps '+quadrant+' and '+(quadrant+4)+' have the same remainder modulo 4. Only warp '+reader+' is in this epilogue.'};
  }
});

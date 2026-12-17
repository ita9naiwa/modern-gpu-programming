GPUFigures.add({
  id:'c01-lane-cycles',
  title:'How many lanes work on each path?',
  printCaption:'Warp 2 covers elements 64 through 95. The even lanes run exp for 20 cycles and the odd lanes run sqrt for 10. Colored cells cover half the available lane-cycles.',
  controls:[{label:'Branch',options:['Even and odd','Two halves','All exp','One slow lane'],initial:0}],
  height:294,
  render([mode],{rect,text,line,C}){
    const paths=mode===3?[['Short',10],['Long',40]]:mode===2?[['exp',20]]:[['exp',20],['sqrt',10]];
    const total=paths.reduce((sum,p)=>sum+p[1],0);
    const choice=i=>[i%2,Number(i>=16),0,Number(i===31)][mode];
    let svg=text(14,16,'Lane',18,C.muted,'start')+text(14,45,'Index',18,C.muted,'start');
    for(const i of [0,3,6,9,12,15,18,21,24,27,31]){
      const x=123+16*i;
      svg+=text(x,16,i,17,C.muted)+text(x,45,64+i,17,C.ink);
      svg+=line(x,56,x,65,C.rule);
    }
    let y=67,useful=0;
    paths.forEach(([name,cycles],p)=>{
      const height=150*cycles/total, ink=p===0?C.blue:C.teal;
      svg+=text(14,y+height/2,name,19,ink,'start',700)+text(104,y+height/2,cycles,19,ink,'end',600);
      for(let i=0;i<32;i++){
        const active=choice(i)===p;
        svg+=rect(116+16*i,y,14,height-3,active?ink:C.faint,'none',2);
        if(active) useful+=cycles;
      }
      y+=height;
    });
    svg+=text(14,237,'Cycles',17,C.muted,'start')+text(620,237,'Time runs downward',17,C.muted,'end')
      +text(320,270,useful+' of '+32*total+' lane-cycles used   ·   '+Number((100*useful/(32*total)).toFixed(1))+'%',21,C.ink,'middle',700);
    return {svg,note:['Lane 12 works on element 76 while lane 13 waits. Lane 13 then takes the square root of element 77.',
      'Grouping lanes into two halves changes which inputs receive each operation. Both paths still use 16 lanes.',
      'All 32 lanes take the same path, so the warp issues only the exponential.',
      'Lane 31 takes 40 cycles on its own. The other 31 lanes finish their path in 10 cycles.'][mode]};
  }
});

GPUFigures.add({
  id: 'c15-expert-rows',
  title: 'Which two rows belong to the same token?',
  printCaption: 'The router sends token 3 to experts 1 and 4. Grouping the inputs by expert puts its two copies in rows 2 and 7 before padding.',
  controls:[{label:'Token',min:0,max:3,initial:3}],
  height:344,
  render([t],{text,rect,block,path,arrow,C}){
    const routes=[[1,4],[1,2],[4,2],[1,4]];
    let svg=text(20,19,'Router',20,C.ink,'start',650)+text(620,19,'Grouped input',20,C.ink,'end',650);
    for(let i=0;i<4;i++)
      svg+=block(18,56+i*60,203,40,'Token '+i+'   →   '+routes[i].join(', '),i===t?C.blue:C.sky,i===t?C.paper:C.blue,20);
    let row=0;
    const found=[];
    for(let e=0;e<5;e++){
      const tokens=routes.map((r,i)=>r.includes(e)?i:-1).filter(i=>i>=0);
      if(!tokens.length)continue;
      svg+=rect(351,40+32*row,273,32*tokens.length-4,C.faint)
        +text(562,38+32*row+16*tokens.length,'Expert '+e,19,C.ink,'middle',600);
      for(const i of tokens){
        const y=54+32*row;
        if(i===t){
          found.push(row);
          svg+=arrow(222,76+t*60,348,y,C.blue,2.3);
        }
        svg+=text(374,y,row,18,C.muted)+block(395,y-14,100,28,'Token '+i,i===t?C.blue:C.sky,i===t?C.paper:C.blue,18);
        row++;
      }
    }
    svg+=text(320,321,'Experts 0 and 3 have no input rows',19,C.muted);
    return {svg,note:'Token '+t+' occupies rows '+found.join(' and ')+'. Its copies share the same input values but use different weights.'};
  }
});

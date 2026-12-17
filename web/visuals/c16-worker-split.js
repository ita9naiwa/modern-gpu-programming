GPUFigures.add({
  id:'c16-worker-split',
  title:'Which worker contributes to two output tiles?',
  printCaption:'Worker 11 gets eleven consecutive steps. Seven finish tile 148 and four start tile 149, so the worker has two partial sums.',
  controls:[{label:'Worker',options:['10','11','12'],initial:1}],
  height:265,
  render([i],{text,rect,line,block,C}) {
    // The window starts at step 110 of tile 148, 18 steps before the boundary.
    const x=23,w=18,split=x+18*w;
    let svg=text(180,20,'Tile 148',21,C.blue,'middle',700)
      +text(482,20,'Tile 149',21,C.teal,'middle',700)
      +line(x,43,split-3,43,C.blue,3)+line(split+3,43,x+33*w,43,C.teal,3);
    for(const [j,t] of [[0,110],[10,120],[11,121],[17,127],[18,0],[21,3],[22,4],[32,14]]){
      const anchor=[10,17,21].includes(j)?'end':[11,18,22].includes(j)?'start':'middle';
      const pos=x+j*w+(anchor==='end'?w-4:anchor==='start'?4:w/2);
      svg+=text(pos,65,t,17,j<18?C.blue:C.teal,anchor,600);
    }
    for(let j=0;j<33;j++){
      const color=j<18?C.blue:C.teal;
      const active=Math.floor(j/11)===i;
      svg+=rect(x+j*w+1,83,w-2,40,active?color:j<18?C.sky:C.mint,color,2);
    }
    svg+=line(split,37,split,129,C.ink,2);
    for(let a=0;a<3;a++) {
      const left=x+11*w*a;
      svg+=block(left+2,135,11*w-4,39,'Worker '+(10+a),a===i?C.ink:C.faint,a===i?C.paper:C.muted,19);
    }
    const leftCount=[11,7,0][i],rightCount=11-leftCount;
    svg+=text(320,199,'Worker '+(10+i)+'   ·   11 steps along K',20,C.ink,'middle',650);
    if(leftCount)svg+=block(25,219,590*leftCount/11-2,37,leftCount+' in tile 148',C.sky,C.blue,19);
    if(rightCount)svg+=block(27+590*leftCount/11,219,590*rightCount/11-2,37,rightCount+' in tile 149',C.mint,C.teal,19);
    return {svg,note:['Worker 10 contributes steps 110 through 120 of tile 148. It sends its partial to worker 11.','Worker 11 publishes its partial for steps 0 through 3 of tile 149 before waiting for the other contributions to tile 148.','Worker 12 contributes steps 4 through 14 of tile 149. This tile also needs the first four steps from worker 11.'][i]};
  }
});

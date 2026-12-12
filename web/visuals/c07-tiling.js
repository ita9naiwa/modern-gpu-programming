GPUFigures.add({
  id:'c07-tiling',full:'ch04-fig04',
  title:'From a CTA tile to a single lane',
  steps:['CTA','Warp','Lane'],
  controls:[{label:'Warp',options:['0','1','2','3'],initial:0}],
  printStep:2,
  printCaption:'One 128 by 128 output tile contains four 64 by 64 warp tiles. Within a warp each of the 32 lanes updates four subtiles of 8 by 4 outputs each.',
  height:266,
  render([w],{block,text,grid,rect,arrow,C},step){
    let svg=text(117,18,'128 × 128',19,C.ink,'middle',700);
    svg+=grid(13,44,2,2,106,106,(r,c,x,y)=>{
      const i=r*2+c;
      return block(x,y,101,101,'Warp '+i,i===w?C.blue:C.sky,i===w?C.paper:C.blue,18);
    });
    if(!step) {
      svg+=text(422,103,'4 warps × 4,096 outputs',21,C.blue,'middle',600);
      svg+=text(422,150,'16,384 outputs per CTA',20,C.ink);
    } else {
      svg+=arrow(230,147,275,147,C.blue,3);
      svg+=text(448,18,'Warp '+w+'   ·   64 × 64',19,C.blue,'middle',600);
      svg+=grid(291,44,16,8,20,26,(r,c,x,y)=>{
        const on=step===2&&r===0&&c%4===0;
        return rect(x,y,18,24,on?C.orange:step===1&&c<4?C.teal:Math.floor(c/4)%2?C.sky:C.faint,'none',2);
      });
    }
    return {svg,note:['One CTA covers four equal quadrants. Each warp owns an entire quadrant of the output tile.',
      'Each small box represents 8 rows by 4 columns of output. The first 32 boxes form one iteration across the warp.',
      'Orange marks one lane in this example. Four iterations give it 4 × 8 × 4 = 128 outputs. All 32 lanes together cover the warp tile.'][step]};
  }
});

GPUFigures.add({
  id:'c07-register-tile',full:'ch04-fig03',
  title:'How do sixteen reads feed sixty-four FMAs?',
  steps:['A column','B row','Outer product'],printStep:2,
  controls:[{label:'Row',min:0,max:7,initial:3},{label:'Column',min:0,max:7,initial:2}],
  printCaption:'For a single K position, eight values from A and eight from B feed 64 multiply-adds. Accumulator (3, 2) uses A[3] and B[2].',
  height:314,
  render([r,c],{text,rect,block,grid,C},step){
    let svg=text(16,25,'A',18,C.blue,'start',700)+text(203,13,'B',18,C.teal,'middle',700);
    for(let i=0;i<8;i++){
      svg+=block(12,60+31*i,43,28,i,i===r?C.blue:C.sky,i===r?C.paper:C.blue,16);
      if(step>0)svg+=block(69+i*34,24,31,28,i,i===c?C.teal:C.mint,i===c?C.paper:C.teal,16);
    }
    svg+=grid(69,60,8,8,34,31,(i,j,x,y)=>{
      let color=i===r?C.sky:step>0&&j===c?C.mint:step===2?C.lilac:C.faint;
      if(i===r&&j===c&&step>0)color=C.orange;
      return rect(x,y,31,28,color,'none',3);
    });
    svg+=text(371,81,'One K position',20,C.ink,'start',600);
    svg+=text(371,126,'A['+r+'] feeds 8 columns',18,C.blue,'start',600);
    if(step>0)svg+=text(371,160,'B['+c+'] feeds 8 rows',18,C.teal,'start',600);
    if(step===2) {
      svg+=text(371,211,'C['+r+', '+c+'] += A['+r+'] × B['+c+']',18,C.orange,'start',700);
      svg+=text(371,264,'8 × 8 = 64 FMAs',19,C.purple,'start',600);
    }
    return {svg,note:['Pick one entry of A. The same number contributes to every accumulator in its highlighted row.',
      'The selected entry of B contributes to one column. The two operands meet at the orange square.',
      'Repeat at every intersection. Each input serves eight updates before the next K position is loaded.'][step]};
  }
});

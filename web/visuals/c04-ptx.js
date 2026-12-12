GPUFigures.add({
  id:'c04-ptx',full:'ch03-fig02',
  title:'How do you read one PTX load?',
  printCaption:'For a lane with a true predicate, ld.global.nc.v4.f32 loads four 32-bit values into four destination registers from the address in %rd1.',
  steps:['Guard','Address','Width','Result'],
  controls:[{label:'%p1',options:['False','True'],initial:1}],printStep:3,
  height:236,
  render([enabled],{block,text,arrow,rect,C},step){
    const parts=['@%p1','ld.global.nc','.v4.f32','{%f0, %f1, %f2, %f3},','[%rd1]'];
    const widths=[63,136,87,242,80], which=[0,4,2,3];
    let svg='',x=16;
    parts.forEach((p,i)=>{
      if(i===which[step])svg+=rect(x,12,widths[i],44,enabled?C.sky:C.sand);
      svg+=text(x+widths[i]/2,34,p,16,i===which[step]?(enabled?C.blue:C.orange):C.ink,'middle',i===which[step]?700:500,true);
      x+=widths[i];
    });
    if(!enabled){
      svg+=block(64,99,512,69,'This lane skips the instruction',C.sand,C.orange,21);
      return {svg,note:'The guard is false. This lane issues no load and keeps its old destination values.'};
    }
    if(step===0)svg+=block(64,99,512,69,'Predicate true   →   this lane loads',C.sky,C.blue,21);
    if(step===1){
      svg+=block(51,106,174,62,'%rd1',C.sky,C.blue,22);
      svg+=arrow(226,137,297,137,C.blue);
      svg+=block(300,106,280,62,'Global memory address',C.faint,C.ink);
    }
    if(step>=2){
      for(let j=0;j<4;j++){
        const xx=43+141*j;
        svg+=block(xx,83,131,44,4*j+'–'+(4*j+3)+' B',C.sky,C.blue);
        if(step===3)svg+=arrow(xx+66,128,xx+66,158,C.teal)+block(xx,161,131,44,'%f'+j,C.mint,C.teal);
      }
      if(step===2)svg+=text(320,175,'4 × 4 bytes = 16 bytes per lane',23,C.ink,'middle',600);
    }
    return {svg,note:['The guard is tested per lane. Set it to false to see what the lane skips.',
      'The brackets dereference the address in %rd1. The .global modifier identifies the address space.',
      'The .v4 modifier selects four values. The .f32 suffix gives each value a width of four bytes.',
      'Read from the address on the right into the four virtual registers on the left. The byte ranges are relative to %rd1.'][step]};
  }
});

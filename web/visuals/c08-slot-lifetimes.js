GPUFigures.add({
  id:'c08-slot-lifetimes',
  title:'Why do four overlapping loads need five slots?',
  printCaption:'Even if each load starts at the last possible moment, five tiles occupy slots from time 8 to 10. Tile 5 can take slot 0 as soon as the first multiply ends.',
  controls:[{label:'Time',min:0,max:20,initial:9}],
  height:355,
  render([t],{text,line,rect,block,dot,C}){
    const x=u=>108+25*u;
    let svg=text(16,21,'Time',18,C.muted,'start');
    for(let u=0;u<=20;u+=2){
      svg+=text(x(u),21,u,18,C.ink)+line(x(u),40,x(u),282,C.rule,1,'3 3');
    }
    let loads=0, muls=0;
    for(let i=0;i<6;i++){
      const issue=2*i, start=issue+8, end=start+2, y=44+i*40;
      const busy=t>=issue&&t<end;
      if(busy) {
        if(t<start) loads++;
        else muls++;
      }
      svg+=text(76,y+16,'Tile '+i,19,busy?C.ink:C.muted,'end',busy?700:500)
        +rect(x(issue),y,200,32,C.sky,'none',3)
        +rect(x(start),y,50,32,C.mint,'none',3);
      if(busy)svg+=dot(90,y+16,6,t<start?C.blue:C.teal);
    }
    svg+=line(x(t),38,x(t),283,C.orange,3)+dot(x(t),38,5,C.orange)+dot(x(t),283,5,C.orange);
    const count=loads+muls;
    svg+=block(26,303,169,39,loads+' load'+(loads===1?'':'s'),C.sky,C.blue,20)
      +text(214,322,'+',23,C.muted)
      +block(234,303,163,39,muls+' multipl'+(muls?'y':'ies'),C.mint,C.teal,20)
      +text(417,322,'=',23,C.muted)
      +block(437,303,179,39,count+' slot'+(count===1?'':'s')+' in use',C.sand,C.orange,20);
    return {svg,note:'Each bar starts at the latest issue time that keeps the multiplies back to back. At time '+t+', '+(count===5?'four loads and one multiply overlap.':count?'the dots mark every tile that still needs storage.':'the last multiply has finished.')};
  }
});

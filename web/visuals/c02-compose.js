GPUFigures.add({
  id:'c02-compose',
  title:'Where does every third element land?',
  printCaption:'The same four cells are marked in both grids. Logical indices 0, 3, 6 and 9 occupy slots 0, 3, 8 and 11 when each column has two padding slots.',
  controls:[
    {label:'Input i',options:['0','1','2','3'],initial:2},
    {label:'Padding per column',options:['0','2'],initial:1}
  ],
  height:362,
  render([i,p],{grid,rect,text,arrow,C}){
    const pitch=6+2*p, j=3*i, r=j%6, c=Math.floor(j/6), offset=r+pitch*c;
    const label=(x,y,t,color)=>text(x,y,t,21,color,'middle',650);
    let svg=label(149,22,'Logical index j',C.blue)+label(491,22,'Offset A(j)',C.teal);
    for(const [x,stride,ink,tint] of [[15,6,C.blue,C.sky],[357,pitch,C.teal,C.mint]]){
      svg+=grid(x,47,4,6,68,39,(row,col,X,Y)=>{
        const k=row+6*col, active=k===j, picked=k%3===0 && k<=9;
        return rect(X,Y,63,34,active?ink:picked?tint:C.faint,picked?ink:'none',5,1.6)
          +text(X+31.5,Y+17,row+stride*col,22,active?C.paper:picked?ink:C.muted,'middle',picked?700:400);
      });
    }
    svg+=arrow(293,64+39*r,345,64+39*r,C.ink,2.5)
      +label(149,312,'B('+i+') = '+j,C.blue)+label(491,312,'A('+j+') = '+offset,C.teal)
      +text(320,347,'Row '+r+', column '+c+'   →   '+r+' + '+pitch+' × '+c+' = '+offset,20,C.ink);
    const note=i===2 ? (p?'After index 3, the next pick is index 6. The two padding slots make this a jump of five slots, from 3 to 8.':'Without padding, index 6 is at offset 6. All three jumps are now the same size.')
      :'The four outlined cells stay in the same rows and columns. Their offsets in order are 0, 3, '+pitch+' and '+(pitch+3)+'.';
    return {svg,note};
  }
});

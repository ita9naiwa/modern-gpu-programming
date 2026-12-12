GPUFigures.add({
  id:'c07-orders',
  title:'Where does the same element sit in each buffer?',
  printCaption:'The coordinate (0, 1) of a compact 2 × 3 matrix occupies slot 1 in row-major order and slot 2 in column-major order.',
  controls:[{label:'Row',min:0,max:1,initial:0},{label:'Column',min:0,max:2,initial:1}],height:202,
  render([r,c],{text,block,C}){
    let svg='';
    for(let i=0;i<2;i++){
      const offset=i?2*c+r:3*r+c,y=15+91*i;
      svg+=text(21,y+23,i?'Column-major':'Row-major',18,C.ink,'start');
      for(let j=0;j<6;j++){
        let coord=i?[j%2,Math.floor(j/2)]:[Math.floor(j/3),j%3];
        svg+=block(155+j*77,y,72,44,'('+coord+')',j===offset?i?C.teal:C.blue:C.faint,j===offset?C.paper:C.muted);
      }
      svg+=text(155,y+67,(i?c+' × 2 + '+r:r+' × 3 + '+c)+' = slot '+offset,18,i?C.teal:C.blue,'start');
    }
    return {svg,note:'Both strips encode the same six coordinates. In the first the column changes fastest. In the second the row changes fastest.'};
  }
});

GPUFigures.add({
  id:'c02-value-owners',
  title:"Four loads from a shared tile",
  printCaption:"Thread 0 owns four cells of row 0. In block (1,2), their parent matrix offsets are 132, 140, 164 and 172.",
  controls:[{"label":"Thread","min":0,"max":7,"initial":0}],
  height:310,
  render([t],{grid,text,block,C}){
    const m=Math.floor(t/2),n=2*(t%2);
    let svg=text(13,20,'Owner',19,C.ink,'start',600);
    for(let c=0;c<8;c++)svg+=text(141+c*64,20,c,18,C.muted);
    for(let r=0;r<4;r++)svg+=text(13,58+r*39,'Row '+r,18,C.muted,'start');
    svg+=grid(112,41,8,4,64,39,(r,c,x,y)=>{
      const owner=2*r+Math.floor(c/2)%2;
      return block(x,y,58,34,owner,owner===t?C.blue:owner%2?C.mint:C.sky,owner===t?C.paper:owner%2?C.teal:C.blue,20);
    });
    svg+=text(13,224,'Local index',19,C.blue,'start',600)+text(13,274,'Parent offset',19,C.teal,'start',600);
    for(let v=0;v<4;v++){
      const c=n+v%2+4*Math.floor(v/2);
      svg+=block(173+114*v,205,105,39,m+4*c,C.sky,C.blue,20)
        +block(173+114*v,255,105,39,132+m+8*c,C.mint,C.teal,20);
    }
    return {svg,note:'Thread '+t+' starts at ('+m+', '+n+'). The local index increases by four per column, while the parent offset increases by eight.'};
  }
});

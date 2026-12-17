GPUFigures.add({
  id:'c14-feature',
  title:'Which row of B uses this activation?',
  printCaption:'Column 2 of A and row 2 of B belong to GPU 0. Their shared feature has activation 1 and adds 2 to the first output and 1 to the second.',
  controls:[{label:'Feature (counting from 1)',min:1,max:4,initial:2}],
  height:324,
  render([feature],{text,rect,block,arrow,line,C}){
    const a=[[1,1],[-1,1],[1,0],[2,1]],b=[[1,0],[2,1],[0,1],[1,-1]];
    const k=feature-1,r=Math.floor(k/2),[p,q]=a[k],[u,v]=b[k],h=Math.max(0,p+2*q);
    const ink=[C.blue,C.teal],fill=[C.sky,C.mint];
    let svg=text(134,22,'A',23,C.ink,'middle',700)+text(509,22,'B',23,C.ink,'middle',700);
    for(let i=0;i<4;i++){
      const x=24+i*56,y=44+i*42,d=i>>1;
      const cell=(x,y,n)=>block(x,y,52,38,n,i===k?ink[d]:fill[d],i===k?C.paper:ink[d],21);
      for(let j=0;j<2;j++)svg+=cell(x,85+42*j,a[i][j])+cell(455+j*56,y,b[i][j]);
      if(i%2===0)svg+=text(x+54,60,'GPU '+d,18,ink[d],'middle',650)+text(573,y+40,'GPU '+d,17,ink[d],'start',650);
    }
    svg+=line(134,79,134,171,C.ink,2)+line(449,126,566,126,C.ink,2)
      +arrow(255,126,294,126,ink[r],3)+block(298,103,103,46,'ReLU',fill[r],ink[r],20)
      +arrow(405,126,448,63+42*k,ink[r],3)
      +text(347,82,'Feature '+feature,20,ink[r],'middle',650)
      +text(134,193,'X = [1, 2]',20,C.ink)
      +rect(17,224,606,88,fill[r])
      +text(320,248,'ReLU(1 × '+(p<0?'(−1)':p)+' + 2 × '+q+') = '+h,21,ink[r],'middle',600)
      +text(320,286,'GPU '+r+' adds '+h+' × ['+u+', '+v+'] = ['+h*u+', '+h*v+']',22,ink[r],'middle',650);
    return {svg,note:'The dark cells hold column '+feature+' and its matching row. Both stay on GPU '+r+' until the partial outputs are ready to add.'};
  }
});

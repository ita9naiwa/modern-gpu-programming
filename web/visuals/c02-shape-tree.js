GPUFigures.add({
  id:'c02-shape-tree',
  title:'How do nested modes acquire their strides?',
  printCaption:'Read the shape tree from left to right. The product of all previous leaf sizes gives each compact stride. The five sizes multiply to 128.',
  controls:[{label:'Leaf',options:['1','2','3','4','5'],initial:3}],
  height:280,
  render([selected], {text,dot,line,block,C}) {
    const sizes=[4,2,2,2,4], x=[78,199,320,441,562];
    let svg=text(320,17,'((4, 2), (2, (2, 4)))',21,C.ink,'middle',600,true);
    for(const [a,b,c,d] of [[320,36,138,68],[320,36,410,68],[138,68,78,147],[138,68,199,147],[410,68,320,147],[410,68,501,102],[501,102,441,147],[501,102,562,147]])svg+=line(a,b,c,d,C.rule,2);
    for (const [cx,cy] of [[138,68],[410,68],[501,102]])svg+=dot(cx,cy,5,C.ink);
    let product=1;
    for(let i=0;i<5;i++){
      svg+=block(x[i]-37,133,74,40,sizes[i],i===selected?C.blue:i<selected?C.sky:C.faint,i===selected?C.paper:C.ink,21);
      svg+=text(x[i],201,product,21,i===selected?C.teal:C.muted,'middle',i===selected?700:500);
      product*=sizes[i];
    }
    const prev=sizes.slice(0,selected);
    svg+=text(320,251,'Stride = '+(prev.length?prev.join(' × ')+' = ':'')+prev.reduce((a,b)=>a*b,1),22,C.teal,'middle',700);
    return {svg,note:'The stride of leaf '+(selected+1)+' includes the sizes to its left, even across branches. The first leaf starts at stride 1.'};
  }
});

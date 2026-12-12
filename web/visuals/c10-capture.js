GPUFigures.add({
  id:'c10-capture',full:'ch10-fig03',
  title:'Where did compilation leave the fast path?',
  printCaption:'Dynamo captures a graph before AOTAutograd and Inductor run. Unsupported Python can split capture. An unmatched guard on a later call can trigger another compilation.',
  controls:[{label:'Path',options:['Capture','Graph break','Guard miss'],initial:0}],height:195,
  render([v],{block,text,arrow,C}){
    const labels=[['Dynamo','AOTAutograd','Inductor'],['Graph A','Eager Python','Graph B'],['New input','No cache match','Recompile']];
    let svg=text(320,29,['First trace','One trace in two pieces','A later call with different assumptions'][v],21,C.ink);
    labels[v].forEach((label,i)=>{
      const x=18+i*215;
      svg+=block(x,68,174,58,label,i===1&&v?C.sand:C.sky,i===1&&v?C.orange:C.blue);
      if(i) svg+=arrow(x-34,97,x-7,97,C.muted);
    });
    svg+=text(320,162,['Capture → differentiate for training → lower','Capture can resume after the unsupported operation','A previously compiled graph may still serve the old input'][v],18,C.muted);
    return {svg,note:['Follow one training graph from Python to generated kernels.','With graph breaks allowed, the unsupported operation executes eagerly between the captured regions.','If no cached variant passes its guards, Dynamo may compile a new variant. The graph itself need not split.'][v]};
  }
});

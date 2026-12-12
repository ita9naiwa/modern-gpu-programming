GPUFigures.add({
  id:'c12-launch',
  title:'Who can launch a CuTe kernel?',
  printCaption:'Plain Python calls a JIT host wrapper. Its launch places the kernel on a CUDA stream. A device call to a JIT helper is inlined during compilation.',
  controls:[{label:'Caller',options:['Python','@cute.jit','@cute.kernel'],initial:1},{label:'Callee',options:['@cute.jit','@cute.kernel'],initial:1}],
  height:190,
  render([i,j],{block,text,arrow,C}){
    const types=['Python','@cute.jit','@cute.kernel'], valid=!j||i===1;
    const name=j?(valid?'.launch(…)':'Invalid'):i?'Inline':'Host call';
    let svg=text(110,25,'Caller',17,C.muted)+text(530,25,'Callee',17,C.muted)
      +block(15,48,190,58,types[i],C.sky,C.blue,21)+block(435,48,190,58,types[j+1],C.lilac,C.purple,21)
      +text(320,57,name,20,valid?C.teal:C.red)+arrow(218,88,422,88,valid?C.teal:C.red,3);
    const note=j?['Insert a host wrapper between these two.','The wrapper supplies the grid, block and stream.','Move the second launch to the host wrapper.'][i]:
      ['The JIT wrapper is the entry point from ordinary Python.','The helper is folded into the caller at compile time.','A device helper runs as part of the same kernel.'][i];
    svg+=block(15,128,610,46,j?(valid?'GPU work is enqueued':'No launch'):i?'No new kernel launch':'Run the JIT wrapper',valid?C.mint:C.rose,valid?C.teal:C.red);
    return {svg,note};
  }
});

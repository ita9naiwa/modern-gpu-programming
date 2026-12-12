GPUFigures.add({
  id:'c13-stack',full:'ch14-fig02',
  title:'Which intermediate files should I look for?',
  printCaption:'In the cuTile example, Tile IR reaches a cubin via tileiras. Other paths can expose PTX along the way. The useful dump depends on the tool.',
  controls:[{label:'Tool',options:['CuTe','Triton','Helion','cuTile','TileLang','cuda.core'],initial:3}],height:186,
  render([i],{block,arrow,text,C}){
    const paths=[['CuTe DSL','MLIR','PTX'],['Triton','TTIR → TTGIR','PTX'],['Helion','Triton','TTIR → PTX'],['cuTile','Tile IR','tileiras'],['TileLang','CUDA C++','nvcc'],['CUDA C++','NVRTC','cubin']];
    let svg=text(23,22,'Source',17,C.muted,'start')+text(617,22,'GPU code',17,C.muted,'end');
    [...paths[i],'SASS'].forEach((label,n)=>{
      const x=13+159*n;
      if(n)svg+=arrow(x-24,92,x-3,92,C.muted);
      svg+=block(x,60,132,64,label,n===3?C.mint:n?C.sky:C.faint,n===3?C.teal:C.ink,17);
    });
    const notes=['Follow CuTe operations through MLIR to their PTX instructions.','Compare TTIR and TTGIR to see when a layout appears.','Read the generated Triton program before tracing its lowering.','Look for Tile IR and the cubin. This route has no PTX dump.','Start with the generated CUDA C++ source.','The source string contains the kernel. NVRTC compiles it at runtime.'];
    svg+=text(320,154,i===3?'Tile IR → cubin':'Selected stages on the path to machine code',18,C.muted);
    return {svg,note:notes[i]};
  }
});

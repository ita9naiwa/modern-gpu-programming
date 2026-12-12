GPUFigures.add({
  id:'c13-launch',
  title:'Which parts of cuda.core run once?',
  printCaption:'Compile the CUDA C++ program and keep the kernel handle. Subsequent launches supply the stream, geometry and arguments again.',
  steps:['Compile','Launch','Repeat'],printStep:2,controls:[],height:202,
  render([],{text,block,arrow,C},s){
    let svg=block(19,28,152,52,'CUDA C++',C.faint)+arrow(181,54,226,54,C.blue)
      +block(235,28,171,52,'NVRTC',C.sky,C.blue)+arrow(416,54,453,54,C.blue)
      +block(463,28,157,52,'Kernel',C.mint,C.teal);
    if(s)svg+=arrow(542,87,542,122,C.teal)+block(463,131,157,48,'Launch '+s,C.mint,C.teal)
      +block(19,131,387,48,'Stream  +  grid / block  +  pointers',C.sand,C.orange)
      +arrow(416,155,453,155,C.orange);
    else svg+=text(320,151,'Keep the compiled kernel handle.',20,C.teal);
    return {svg,note:['Build the source and resolve the kernel name before timing repeated launches.','The kernel handle identifies the code. Arguments identify this invocation’s data.','Use the same handle with new arguments. The launch path can skip compilation.'][s]};
  }
});

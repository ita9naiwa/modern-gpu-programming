GPUFigures.add({
  id: 'c01-data-path',
  full: 'ch01-fig02',
  title: 'How far does a load have to travel?',
  steps: ['L1 hit', 'L2 hit', 'Both miss'],
  controls: [],
  printStep: 2,
  printCaption: 'A cacheable load can hit in L1 or L2. A miss at both levels sends the request to HBM. The return path delivers the requested value to the thread.',
  height: 226,
  render(_, {block,rect,line,text,arrow,C}, step) {
    const source = step+1;
    let svg = rect(10,34,309,169,C.faint,'none',7);
    svg += text(164,18,'One SM',17,C.muted);
    svg += text(482,18,'Shared across SMs',17,C.muted);
    const nodes = ['Thread','L1','L2','HBM'];
    nodes.forEach((label,i)=>{
      const x = 24+i*160;
      svg += block(x,94,112,52,label,i===source?C.teal:i<source?C.sky:C.faint,i===source?C.paper:i<source?C.blue:C.muted,21);
      if (i < source) {
        svg += arrow(x+112,112,x+158,112,C.blue);
        svg += arrow(x+158,132,x+112,132,C.teal);
      }
      if (i<=source) {
        svg += text(x+56,70,i===0?'Request':i<source?'Miss':i===3?'Read':'Hit',17,i===source?C.teal:C.blue,'middle',600);
        svg += text(x+56,170,i===source?'Data here':i===0?'Register':'Return',16,C.teal);
      }
    });
    const note=['The SM finds the line in L1. The load can finish without an L2 request.',
      'L1 missed, but L2 already has the data. The GPU avoids an HBM read.',
      'Only the last case needs an HBM read. A kernel can issue many more load instructions than its HBM traffic suggests.'][step];
    return {svg,note};
  }
});

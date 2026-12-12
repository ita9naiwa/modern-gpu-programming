GPUFigures.add({
  id: 'c01-occupancy',
  title: 'Which resource stops another CTA from fitting?',
  printCaption: 'At 128 registers per thread, each 256-thread CTA takes 32,768 registers. Two fit, so only 16 of the 64 warp slots are occupied.',
  controls: [{label:'Case',options:['A · 128 regs','B · 64 regs','C · 48 KiB'],initial:0}],
  height: 264,
  render([k], {block,grid,rect,text,line,C}) {
    const [threads,registers,smem] = [[256,128,0],[256,64,0],[128,32,48]][k];
    const warps=threads/32;
    const limits=[Math.floor(65536/(registers*threads)),Math.floor(2048/threads),Math.floor(228/(smem+1)),32];
    const active=Math.min(...limits);
    let svg=text(12,18,threads+' threads × '+registers+' registers',18,C.ink,'start',600);
    svg+=text(625,18,smem+' KiB + 1 KiB per CTA',17,C.muted,'end');
    ['Registers','Threads','SMEM','CTA slots'].forEach((label,i)=>{
      const y=59+37*i, cap=limits[i], binding=cap===active;
      svg+=text(12,y,label,17,binding?C.orange:C.muted,'start',binding?700:500);
      for(let j=0;j<8;j++) svg+=rect(114+25*j,y-12,22,24,j>=cap?C.faint:binding?C.orange:C.sky,'none',3);
      svg+=text(328,y,cap>8?'8+':cap,17,binding?C.orange:C.muted,'start',600);
    });
    svg+=line(377,43,377,208);
    svg+=grid(410,46,8,8,25,20,(r,c,x,y)=>{
      const b=Math.floor((r*8+c)/warps);
      return rect(x,y,22,17,b>=active?C.faint:b%2?C.teal:C.blue,'none',2);
    });
    svg+=text(182,229,active+' CTAs fit',20,C.orange,'middle',700);
    svg+=text(508,229,active*warps+' / 64 warps',20,C.blue,'middle',700);
    return {svg,note:'The shortest orange row sets the limit. Each colored square on the right is one warp. This gives '+(active*warps/64*100)+'% theoretical occupancy.'};
  }
});

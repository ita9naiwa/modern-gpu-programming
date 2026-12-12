GPUFigures.add({
  id:'c05-triage',full:'ch11-fig02',
  title:'Two memory-bound kernels. Which change comes first?',
  controls:[{label:'Example',options:['A · copy','D · strided'],initial:1}],
  steps:['SM vs DRAM','Sectors','First test'],printStep:1,
  printCaption:'Both A and D have high DRAM throughput. For 32 lanes loading 4 B each, A requests four sectors. D requests sixteen sectors for the same useful bytes.',
  height:226,
  render([k],{rect,text,block,grid,line,C},step) {
    const sm=k?20:8,dram=k?78:91,n=k?16:4;
    let svg=text(12,18,'Kernel '+(k?'D':'A')+'  ·  '+(k?600:420)+' μs',18,C.ink,'start',600);
    ['SM','DRAM'].forEach((label,i)=>{
      const value=i?dram:sm,y=65+50*i;
      svg+=text(12,y,label,17,C.muted,'start')+rect(81,y-12,191,24,C.faint);
      svg+=rect(81,y-12,1.91*value,24,i?C.blue:C.muted);
      svg+=text(321,y,value+'%',17,C.ink,'end',600);
    });
    svg+=text(170,166,'Throughput / peak',16,C.muted);
    svg+=line(337,15,337,202);
    if(!step)svg+=block(356,65,267,82,'Memory candidate',C.sky,C.blue,20);
    else {
      svg+=text(492,25,n+' sectors per request',18,C.ink,'middle',600);
      svg+=grid(370,58,8,2,31,39,(r,c,x,y)=>rect(x,y,27,34,r*8+c<n?(k?C.orange:C.teal):C.faint));
      svg+=text(492,159,step===1?n+' × 32 B = '+32*n+' B':k?'Fix lane addresses':'Reduce transferred bytes',18,k?C.orange:C.teal,'middle',600);
    }
    return {svg,note:step===0?'Both kernels spend heavily on DRAM. A high bandwidth percentage alone cannot tell whether those bytes are useful.':
      step===1?'For one 128-byte payload, '+(k?'D requests four times as many sector bytes as necessary.':'A already uses every byte in its four sectors.'):
      k?'Map neighboring lanes to neighboring addresses. Check sectors per request again before measuring kernel time.':'Try eliminating an intermediate tensor. Check the byte count and remeasure without the profiler.'};
  }
});

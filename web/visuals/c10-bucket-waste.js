GPUFigures.add({
  id: 'c10-bucket-waste',
  title: 'How much padding does each bucket add?',
  printCaption: 'With lengths from 1 to 2,048, a step of 512 adds 24.9% padding. Six nearly equal ranges bring the overhead down to 16.6%. Short requests favor much narrower buckets at the lower end.',
  controls: [
    {label:'Request lengths',options:['Uniform','Short requests'],initial:0},
    {label:'Buckets',options:['Step 512','Powers of two from 64','Minimum padding'],initial:0}
  ],
  height: 352,
  render([short,plan], {text,rect,line,C}) {
    const bounds = [[512,1024,1536,2048],[64,128,256,512,1024,2048],
      short ? [2,10,40,146,512,2048] : [341,682,1023,1364,1706,2048]][plan];
    const buckets = bounds.map(size=>({size,real:0,padding:0,count:0}));
    let real=0, padding=0;
    for (let k=1;k<=2048;k++) {
      const n=short ? Math.floor(2048/k) : k;
      const b=buckets.find(b=>b.size>=n);
      b.count++;
      b.real+=n;
      b.padding+=b.size-n;
      real+=n;
      padding+=b.size-n;
    }
    const px=336/Math.max(...buckets.map(b=>b.real+b.padding));
    let svg=text(17,23,'Bucket',18,C.ink,'start',600)
      +text(156,23,'Calls',18,C.ink,'end',600)
      +text(193,23,'Useful tokens',18,C.teal,'start',600)
      +text(509,23,'Padding',18,C.orange,'end',600)
      +text(625,23,'Extra',18,C.orange,'end',600);
    buckets.forEach((b,i)=>{
      const y=53+39*i;
      svg+=text(79,y,b.size,19,C.ink,'end',600)
        +text(156,y,b.count,18,C.muted,'end')
        +rect(173,y-12,b.real*px,24,C.teal,'none',0)
        +rect(173+b.real*px,y-12,b.padding*px,24,C.orange,'none',0)
        +text(625,y,b.padding.toLocaleString('en-US'),18,C.orange,'end',600);
    });

    if(buckets.length===4) svg+=text(320,231,'Each bar counts all positions in one bucket.',19,C.muted);
    svg+=line(17,273,624,273,C.rule)
      +text(320,297,real.toLocaleString('en-US')+' useful tokens  +  '+padding.toLocaleString('en-US')+' padding tokens',20,C.ink,'middle',600)
      +text(320,331,'Overhead  =  '+(100*padding/real).toFixed(1)+'%',22,C.orange,'middle',700);
    return {svg,note:'Bar length is proportional to the number of requests times the bucket size. The longest bar sets the scale. Overhead divides total padding by the useful token count.'};
  }
});

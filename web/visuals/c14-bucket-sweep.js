GPUFigures.add({
  id:'c14-bucket-sweep',
  title:'When does the communication queue stop growing?',
  printCaption:'With 10 µs of startup per ring step, filling and sending a 1.96 MB bucket take the same time. Of the six sizes tested, 5 MB leaves the shortest tail at 0.53 ms. Both axes use logarithmic scales.',
  controls:[{label:'Startup per step (µs)',min:10,max:100,step:10,initial:10}],
  height:368,
  render([alpha],{text,dot,path,line,C}){
    const tail=b=>{const comm=30*alpha/1000+0.046875*b;
      return comm+Math.max(0,comm-0.2*b)*(2000/b-1);};
    const cross=30*alpha/1000/(0.2-0.046875);
    const x=b=>96+492*Math.log(b)/Math.log(2000),y=v=>255-47*Math.log10(v);
    let svg=text(14,18,'Exposed time (ms)',19,C.ink,'start',600)
      +text(627,18,alpha+' µs per step    ·    Equal times at '+cross.toFixed(2)+' MB',20,C.teal,'end',650);
    for(const ms of [1,10,100,1000,10000]){
      svg+=line(88,y(ms),616,y(ms),C.rule)+text(79,y(ms),ms.toLocaleString('en-US'),17,C.muted,'end');
    }
    const sizes=[1,5,25,100,500,2000],best=sizes.reduce((a,b)=>tail(a)<tail(b)?a:b);
    const points=Array.from({length:401},(_,i)=>2000**(i/400));
    points.push(cross);
    svg+=line(x(cross),45,x(cross),282,C.teal,2,'5 4')
      +path(points.sort((a,b)=>a-b).map((b,i)=>(i?'L':'M')+x(b)+' '+y(tail(b))).join(' '),C.blue,3)
      +dot(x(cross),y(tail(cross)),5,C.teal);
    for(const b of sizes){
      const c=b===best?C.orange:C.ink;
      svg+=dot(x(b),y(tail(b)),b===best?7:5,b===best?C.orange:C.blue,C.paper,1)
        +text(x(b),301,b===2000?'2,000':b,17,c,'middle',b===best?700:500);
    }
    svg+=text(13,301,'MB',18,C.muted,'start')
      +text(320,343,'Shortest of six    •    '+best+' MB    •    '+tail(best).toFixed(2)+' ms',21,C.orange,'middle',650);
    return {svg,note:'Both axes use logarithmic scales. The dots are the six exact bucket sizes. The curve treats the number of equal buckets as continuous. Left of the dashed line, transfers queue up.'};
  }
});

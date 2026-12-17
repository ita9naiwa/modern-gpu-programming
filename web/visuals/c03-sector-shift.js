GPUFigures.add({
  id:'c03-sector-shift',
  title:'When does the fifth sector disappear?',
  printCaption:'Shifting a warp load by one float moves one word into sector 4. After eight floats the warp leaves sector 0 entirely. Both shifted loads cross the cache line at byte 128.',
  controls:[{label:'Middle row offset',min:0,max:8,initial:1,suffix:' floats'}],
  height:262,
  render([shift],{text,rect,line,C}){
    let svg=text(14,18,'Start',18,C.muted,'start')+text(585,18,'Sectors',18,C.muted);
    for(let s=0;s<5;s++) svg+=text(125+s*90,18,'S'+s,20,C.ink,'middle',600);
    [0,shift,8].forEach((delta,row)=>{
      const y=60+row*62;
      svg+=text(14,y,4*delta+' B',20,C.ink,'start',600);
      let count=0;
      for(let s=0;s<5;s++){
        const x=81+90*s;
        let words=0;
        for(let w=0;w<8;w++){
          const used=8*s+w>=delta && 8*s+w<delta+32;
          words+=Number(used);
          svg+=rect(x+w*10.5,y-14,9.5,28,used?(s===4?C.orange:C.blue):C.faint,used?'none':C.rule,1);
        }
        if(words) count++;
        svg+=text(x+41,y+30,words,17,words?(s===4?C.orange:C.blue):C.muted);
      }
      svg+=text(585,y,count,24,count===5?C.orange:C.ink,'middle',700);
    });
    svg+=line(438,35,438,229,C.orange,2,'4 3')+text(438,245,'128 B',18,C.orange,'middle',600);
    return {svg,note:'Each strip is one FP32 word. The counts below each sector add up to 32. The middle request spans bytes '+(4*shift)+' through '+(4*shift+127)+'.'};
  }
});

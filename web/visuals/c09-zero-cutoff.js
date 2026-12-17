GPUFigures.add({
  id:'c09-zero-cutoff',
  title:'Which inputs round to zero?',
  printCaption:'MXFP4 rounds 35 of the 64 inputs to zero. With separate NVFP4 scales, all of groups 0 and 2 survive. Only the nine losses in the outlier’s group remain.',
  controls:[{label:'Input index',min:0,max:63,initial:32}],
  height:343,
  render([idx],{rect,text,C}){
    const base=i=>i===19?12:(2*(i%16)-15)*[100,100,1,50][i>>4]/2000;
    const g=idx>>4;
    let svg=text(12,21,'Group',19,C.ink,'start',600);
    for(let i=0;i<4;i++)svg+=text(163+i*133,21,i+'  ·  '+i*16+'–'+(16*i+15),17,C.muted,'middle',600);
    for(const [f,scales,y] of [['MXFP4',[2,2,1/16,1/16],48],['NVFP4',[1/8,2,1/512,1/16],144]]){
      const span=f==='MXFP4'?2:1;
      svg+=text(12,y+20,f,19,C.ink,'start',650);
      for(let j=0;j<4;j+=span){
        const x=98+j*133, w=133*span-4;
        svg+=rect(x,y,w,42,C.faint,C.rule,4)
          +text(x+w/2,y+63,scales[j]===1/512?'S = 2⁻⁹':'S = '+scales[j],17,C.muted,'middle',600);
      }
      for(let i=0;i<64;i++){
        const zero=Math.abs(base(i))<=scales[i>>4]/4, x=102+(i>>4)*133+7.5*(i%16);
        svg+=rect(x,y+6,6,30,zero?C.red:C.teal,'none',1);
        if(i===idx)svg+=rect(x-1,y+2,8,38,'none',C.ink,1,2);
      }
    }
    svg+=rect(97,235,14,14,C.red)+text(119,242,'Rounds to zero',17,C.red,'start',600)
      +rect(356,235,14,14,C.teal)+text(378,242,'Stays nonzero',17,C.teal,'start',600)
      +text(320,284,'Index '+idx+'   ·   magnitude '+Math.abs(base(idx)),21,C.ink,'middle',650)
      +text(320,320,'Zero cutoff     MXFP4 '+[0.5,0.5,0.015625,0.015625][g]+'     NVFP4 '+['0.03125','0.5','0.000488…','0.015625'][g],18,C.muted);
    return {svg,note:'The outline marks input '+idx+' in group '+g+'. Each scale applies to one outlined block. Magnitudes at or below one quarter of that scale round to zero.'};
  }
});

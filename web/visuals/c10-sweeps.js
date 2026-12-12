GPUFigures.add({
  id:'c10-sweeps',full:'ch10-fig01',
  title:'Which four tensor passes disappear?',
  printCaption:'For Add + RMSNorm, two rereads of h and the write and read of n disappear. Returning the residual h still costs a write. Counts omit row statistics and the weight vector.',
  steps:['Separate','Reuse h','Keep n local'], printStep:2,controls:[], height:222,
  render([],{block,text,line,C},s){
    let svg=text(25,23,'Read',18,C.blue,'start')+text(615,23,'Write',18,C.orange,'end');
    const passes=['x','r','h','h','n','h','n','y'];
    passes.forEach((v,i)=>{
      let x=24+i*74, gone=s>0&&(i===2||i===3)||s===2&&(i===4||i===6);
      svg+=block(x,48,70,72,v,gone?C.faint:i<5?C.sky:C.sand,gone?C.muted:i<5?C.blue:C.orange,26);
      if(gone) svg+=line(x+6,110,x+64,58,C.red,3);
    });
    svg+=line(391,26,391,133,C.ink,2)+block(24,153,588,52,(8-2*s)+' full tensors × 128 MiB = '+(8-2*s)*128+' MiB',C.mint,C.teal,22);
    return {svg,note:['Count one box per full M × D transfer. Here M = D = 8,192 and each element occupies two bytes.','The same CTA can keep h for both the reduction and normalization. The output copy of h stays.','Apply the scale before writing y. No other kernel needs n, so its round trip vanishes too.'][s]};
  }
});

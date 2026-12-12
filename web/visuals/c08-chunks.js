GPUFigures.add({
  id:'c08-chunks',
  title:'How much of the tile does one thread copy?',
  printCaption:'A 16 KiB input split into 16-byte copies requires 1,024 per-thread transfers. With 128 participating threads, each thread handles eight chunks.',
  controls:[{label:'Threads',options:['64','128','256'],initial:1}],height:229,
  render([k],{text,grid,rect,block,C}){
    const t=64*2**k,n=1024/t;
    let svg=text(20,24,'128 × 64 BF16  ·  16,384 bytes',20,C.ink,'start')
      +grid(20,52,64,16,9.35,7,(r,c,x,y)=>rect(x,y,8,5.5,r%(t/64)===0&&c===0?C.blue:C.sky,'none',0))
      +block(20,177,596,40,'1,024 chunks ÷ '+t+' threads = '+n+' chunks per thread',C.faint);
    return {svg,note:'Each rectangle stands for 16 bytes. In this cyclic assignment thread 0 copies chunks 0, '+t+', …, '+(1024-t)+'. These are per-thread operations, before warp grouping.'};
  }
});

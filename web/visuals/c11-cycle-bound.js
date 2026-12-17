GPUFigures.add({
  id: 'c11-cycle-bound',
  title: 'When does moving work off EX2 reduce the lower bound?',
  printCaption: 'For a 128 × 128 score tile at head width 64, moving a quarter of the exponentials off EX2 leaves 768 cycles at 16 results per cycle. At 32 results per cycle, EX2 takes 512 cycles against 561 for the multiplies at 7,482 FLOP per cycle.',
  controls: [
    {label:'Head width',options:['64','128','256'],initial:0},
    {label:'EX2 per cycle',options:['16','32'],initial:0},
    {label:'Matrix FLOP per cycle',options:['7,482','8,192'],initial:0}
  ],
  height: 306,
  render([d,r,m],{rect,text,line,C}) {
    const width=64*2**d, rate=16*2**r, mmaRate=m?8192:7482;
    const mma=4*128*128*width/mmaRate, smem=3*128*128*width/8192;
    const exp=128*128/rate, after=exp*.75;
    const beforeBound=Math.max(mma,smem,exp), finalBound=Math.max(mma,smem,after);
    const px=337/beforeBound;
    let svg=text(320,17,'Cycles per SM   ·   128 × 128 scores   ·   d = '+width,20,C.ink,'middle',650);
    const labels=['MMA','Shared reads','All on EX2','75% on EX2'];
    [mma,smem,exp,after].forEach((n,i)=>{
      const y=62+45*i, color=[C.blue,C.teal,C.orange,C.orange][i];
      svg+=text(157,y,labels[i],19,color,'end',600)
        +rect(174,y-14,n*px,28,color,'none',2)
        +text(610,y,Math.round(n).toLocaleString('en-US'),20,color,'end',650);
    });
    const x=174+mma*px;
    svg+=line(x,41,x,219,C.ink,1.8,'5 4')
      +text(320,249,'Lower bound   '+Math.round(beforeBound)+' → '+Math.round(finalBound)+' cycles',22,C.ink,'middle',700)
      +text(320,284,'Perfect overlap, ignoring the cost of the polynomial',19,C.muted);
    return {svg,note:'The dashed line marks the MMA time. The orange bars are alternatives. '+(finalBound<beforeBound?'Emulating a quarter of the exponentials lowers the bound.':'Reducing EX2 work alone leaves the bound unchanged.')};
  }
});

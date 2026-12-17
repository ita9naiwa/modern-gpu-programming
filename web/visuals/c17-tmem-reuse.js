GPUFigures.add({
  id:'c17-tmem-reuse',
  title:'Which TMEM columns can the probabilities reuse?',
  printCaption:'At step 4 both scores and probabilities are live, so the probabilities occupy columns 384 through 511. Starting them one step later frees 128 columns of live storage.',
  controls:[{label:'First use of P',options:['Step 4','Step 5'],initial:0}],
  height:342,
  render([delayed],{text,rect,line,C}){
    const x=t=>130+t*45;
    let svg=text(13,20,'Step',19,C.muted,'start',600);
    for(let t=0;t<=10;t++){
      svg+=text(x(t)+22,20,t,19,C.muted);
      svg+=line(x(t),38,x(t),260,C.rule,1,'3 4');
    }
    svg+=line(x(11),38,x(11),260,C.rule,1,'3 4');
    for(const [a,b,base,count,label,ink,tint] of [
      [0,10,0,256,'Output accumulator',C.blue,C.sky],
      [1,4,256,128,'Scores',C.teal,C.mint],
      [4+delayed,7,delayed?256:384,128,'Probabilities',C.orange,C.sand]
    ]){
      const y=40+base/128*55,width=x(b+1)-x(a)-4,height=55*count/128-5;
      svg+=rect(x(a)+2,y,width,height,tint,ink,4)
        +text(x(a)+2+width/2,y+height/2,label,19,ink,'middle',650);
    }
    for(const [y,label] of [[92,'0–255'],[176,'256–383'],[231,'384–511']]){
      svg+=text(113,y,label,18,C.ink,'end',600);
    }
    svg+=line(11,148,625,148,C.rule)+line(11,203,625,203,C.rule);
    svg+=text(12,285,'TMEM columns live at peak',20,C.ink,'start')
      +text(619,285,delayed?'384':'512',21,delayed?C.teal:C.orange,'end',700)
      +text(12,319,'Columns reserved after rounding',20,C.ink,'start')
      +text(619,319,512,21,C.ink,'end',700);
    return {svg,note:delayed?'At step 5 the scores are dead. The probabilities can use columns 256 through 383. The power-of-two allocation still reserves 512 columns.':'Lifetimes include both endpoints. The scores and probabilities need different columns during step 4.'};
  }
});

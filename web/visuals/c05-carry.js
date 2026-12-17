GPUFigures.add({
  id: 'c05-carry',
  title: 'How does the last one change the sum?',
  printCaption: 'The first pair rounds down to a = 16,777,216. The unpaired one survives four levels and rounds a + 14 up to a + 16 at level 5.',
  controls:[{label:'Ones after a',min:14,max:16,initial:16}],
  height:353,
  render([n],{text,rect,line,C}){
    const a=2**24;
    let row=[a,...Array(n).fill(1)];
    const xAt=(level,i)=>i===0?144:Math.min(594,162+54*i*2**(level-1));
    let svg=text(16,21,'FP32  ·  a = 16,777,216',20,C.ink,'start',650)
      +text(624,21,n+' ones after a',19,C.muted,'end');
    for(let level=1;row.length>1;level++){
      const y=66+(level-1)*54;
      const next=[];
      svg+=text(16,y,'Level '+level,18,C.muted,'start',600);
      for(let i=0;i<row.length;i+=2){
        const carry=i+1===row.length;
        const exact=row[i]+(carry?0:row[i+1]),v=Math.fround(exact);
        const x=xAt(level,i/2),fill=carry?C.sand:v!==exact?C.lilac:C.sky;
        if(level>1){
          for(let j=i;j<=i+1 && j<row.length;j++)
            svg+=line(xAt(level-1,j),y-37,x+(carry?0:j===i?-7:7),y-17,carry?C.orange:C.muted,1.5);
        }
        const w=i?42:82;
        svg+=rect(x-w/2,y-17,w,34,fill)
          +text(x,y,i?v:v===a?'a':'a + '+(v-a),19,carry?C.orange:v!==exact?C.purple:C.blue,'middle',650);
        next.push(v);
      }
      if(level===4)svg+=text(360,y,n===16?'Last one still unpaired':'Final pair combined',18,C.muted,'start');
      row=next;
    }
    svg+=line(16,309,624,309)+text(16,330,'Rounded',18,C.purple,'start',650)+text(147,330,'Carried',18,C.orange,'start',650)
      +text(624,330,'Sum = a + '+(row[0]-a),20,C.ink,'end',650);
    return {svg,note:'The exact sum is a + '+n+'. The final FP32 error is '+(row[0]-a-n)+'.'+(n===16?' The last rounding cancels the first.':'')};
  }
});

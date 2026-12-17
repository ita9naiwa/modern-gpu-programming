GPUFigures.add({
  id:'c09-scale-copy',
  title:'Why do 512 bytes of scales take four TMEM columns?',
  printCaption:'The same 512 bytes of A scales go to all four TMEM quadrants. Each copy spans 32 rows and four columns. The next 64 positions along K use the next four columns.',
  controls:[{label:'K positions',options:['0–63','64–127','128–191','192–255'],initial:0}],
  height:330,
  render([part],{rect,text,line,arrow,C}){
    let svg=text(102,20,'Shared memory',20,C.ink,'middle',650)
      +text(426,20,'TMEM   ·   16 SFA columns',20,C.ink,'middle',650)
      +rect(8,80,182,139,C.sky,C.blue,7)
      +text(99,105,'K '+part*64+'–'+(part*64+63),21,C.blue,'middle',650)
      +text(99,139,'128 rows of A',19,C.ink)
      +text(99,166,'× 4 scales',19,C.ink)
      +text(99,198,'512 bytes',22,C.blue,'middle',700);
    const center=280+78*part;
    for(let g=0;g<4;g++)svg+=text(280+g*78,52,g*4+'–'+(g*4+3),18,g===part?C.teal:C.muted,'middle',600);
    for(let q=0;q<4;q++){
      const y=89+48*q;
      svg+=line(215,149,215,y,C.blue,2)
        +text(627,y,q*32+'–'+(q*32+31),17,C.muted,'end',600);
      for(let c=0;c<16;c++){
        const left=245+Math.floor(c/4)*78+(c%4)*18;
        svg+=rect(left,y-20,16,40,Math.floor(c/4)===part?C.teal:C.faint,'none',1);
      }
      svg+=arrow(215,y,center-37,y,C.blue,2);
    }
    svg+=line(190,149,215,149,C.blue,2)+text(626,52,'Rows',17,C.muted,'end',600)
      +line(10,275,630,275,C.rule)
      +text(320,304,'512 B ÷ 32 rows = 16 B per row = 4 cells',21,C.teal,'middle',650);
    return {svg,note:'K positions '+part*64+'–'+(part*64+63)+' use SFA columns '+part*4+'–'+(part*4+3)+' relative to the scale buffer. Each quadrant receives every byte of this copy.'};
  }
});

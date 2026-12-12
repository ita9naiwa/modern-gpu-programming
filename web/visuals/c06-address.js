GPUFigures.add({
  id:'c06-address',full:'ch06-fig01',
  title:'Where does a shared-memory byte land?',
  printCaption:'Byte 300 is the first byte of word 75. After two full sets of 32 four-byte words, the remaining 11 words place it in bank 11.',
  steps:['Four-byte word','Bank index','Wraparound'],printStep:2,
  controls:[{label:'Byte address',min:0,max:383,initial:300}],
  height:250,
  render([a],{rect,block,text,grid,line,C},step){
    const word=a>>2,bank=word%32,row=Math.floor(word/32);
    let svg=text(12,21,'Word '+word,20,C.ink,'start',700)+text(625,21,'Byte '+(a%4)+' of 4',17,C.muted,'end');
    svg+=grid(90,47,4,1,116,47,(_,j,x,y)=>block(x,y,110,44,4*word+j,j===a%4?C.blue:C.sky,j===a%4?C.paper:C.blue,20));
    if(step===0) {
      svg+=text(320,142,'⌊'+a+' / 4⌋ = '+word,25,C.ink,'middle',600);
      svg+=text(320,188,'Four adjacent bytes share one word.',18,C.muted);
    } else {
      const y=step===1?158:120;
      svg+=grid(95,y,32,step===1?1:3,16,28,(r,c,x,y)=>{
        const chosen=c===bank;
        return rect(x,y,14,24,chosen?(step===1||r===row?C.teal:C.mint):C.faint,'none',2);
      });
      if(step===2)for(let r=0;r<3;r++)svg+=text(83,y+28*r+12,'Set '+r,16,r===row?C.teal:C.muted,'end');
      svg+=text(320,226,'Word '+word+' mod 32  =  bank '+bank,21,C.teal,'middle',700);
    }
    return {svg,note:['Move the address one byte at a time. The word changes only when the low two bits wrap.',
      'The row has 32 banks, numbered from the left starting at zero. Bits 2 through 6 select the bank.',
      'Adding 128 bytes advances one row and returns to the same bank. Distinct words in that column compete in one access phase.'][step]};
  }
});

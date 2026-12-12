GPUFigures.add({
  id:'c12-index',
  title:'Why does index 37 land at word 161?',
  printCaption:'Index 37 expands in colexicographic order to (5, 1). The stride (32, 1) maps that coordinate to word 161, or 644 bytes from the FP32 base.',
  controls:[{label:'Index',min:0,max:1023,initial:37}],steps:['Decode','Apply stride','Convert to bytes'],printStep:2,height:235,
  render([i],{text,block,rect,line,C},s){
    const r=i%32,c=Math.floor(i/32),offset=32*r+c;
    let svg=rect(25,22,192,192,C.faint,C.rule,0)
      +rect(25+6*c,22,6,192,C.sky,'none',0)
      +rect(25,22+r*6,192,6,C.mint,'none',0)
      +rect(25+6*c,22+r*6,6,6,C.ink,C.ink,0);
    svg+=text(432,37,'32 rows × 32 columns',21,C.ink)
      +block(244,67,374,45,'('+r+', '+c+')  ←  '+i+' = '+r+' + 32 × '+c,C.sky,C.blue)
      +(s?block(244,120,374,45,'32 × '+r+' + '+c+' = '+offset+' words',C.mint,C.teal):'')
      +(s>1?block(244,173,374,45,offset+' × 4 = '+4*offset+' bytes',C.lilac,C.purple):'');
    return {svg,note:['The first coordinate changes fastest when decoding an integer. The crosshair marks row '+r+', column '+c+'.','Now use the storage strides. Moving one row skips 32 words, moving one column skips one.','The position stays fixed. Only the unit changes from FP32 elements to bytes.'][s]};
  }
});

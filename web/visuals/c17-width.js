GPUFigures.add({
  id:'c17-width',
  title:'How many BF16 values fit in a candidate load?',
  printCaption:'For the chapter’s contiguous BF16 model, divisibility by eight elements allows a 16-byte vector. Alignment alone does not guarantee the final instruction.',
  controls:[{label:'Divisibility',options:['1','2','4','8','16'],initial:3}],height:201,
  render([k],{text,block,C}){
    let n=Math.min(8,2**k);
    let svg=text(22,23,'Eight consecutive BF16 values',19,C.ink,'start');
    for(let j=0;j<8;j++){
      const even=Math.floor(j/n)%2===0;
      svg+=block(22+j*74,56,j%n===n-1?64:73,55,j,even?C.sky:C.mint,even?C.blue:C.teal,21);
    }
    svg+=block(22,138,589,46,'min(16, '+2**k+' × 2) = '+n*2+' bytes  ·  '+n*16+' bits',C.faint,C.ink,21);
    return {svg,note:'Under this width model, the eight values split into '+8/n+' group'+(n===8?'':'s')+'. Inspect SASS to see the width the compiler actually emitted.'};
  }
});

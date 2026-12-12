GPUFigures.add({
  id:'c11-quadratic',full:'ch09-fig01',
  title:'How expensive is one score matrix?',
  printCaption:'At N = 8192 and d = 128, writing then reading each FP16 score and probability matrix moves 512 MiB per head. The single-pass Q, K, V and O baseline is 8 MiB.',
  controls:[{label:'Tokens',options:['1024','2048','4096','8192','16384'],initial:3}],
  steps:['One matrix','Round trips','Stream tiles'],printStep:1,height:230,
  render([k],{text,block,rect,grid,C},step){
    const n=1024*2**k, size=2*4**k;
    let svg=grid(40,38,6,6,24,24,(r,c,x,y)=>rect(x,y,22,22,step!==2||r===2&&c===3?C.blue:C.sky))
      +text(112,19,'N = '+n,17)+text(112,204,step===2?'One tile':'N × N',18,C.blue)
      +text(422,34,['S · FP16','S and P · FP16','Q, K, V, O · FP16'][step],22);
    const labels=[['S'],['S write','S read','P write','P read'],['Q','K','V','O']][step];
    labels.forEach((label,i)=>svg+=block(234+i*96,65,step?92:380,55,label,i%2&&step===1?C.sky:C.mint,i%2&&step===1?C.blue:C.teal));
    svg+=text(422,151,[n+'² × 2 B', '4 × '+size+' MiB', '4 × '+n+' × 128 × 2 B'][step],20,C.muted)
      +text(422,195,[size,size*4,2**k][step]+' MiB',26,C.ink,'middle',700);
    return {svg,note:['Double the sequence length. Each of the two axes doubles, so S takes four times as much space.','Materializing both matrices costs two writes and two reads. Q, K, V and O are separate.','Keeping S and P tiles on chip removes their round trips. These are compulsory bytes only. A tiled implementation may reread K and V.'][step]};
  }
});

GPUFigures.add({
  id:'c09-accumulator', full:'ch08-fig01',
  title:'Where does the running sum live?',
  printCaption:'A Hopper 64 × 256 FP32 tile holds 128 accumulator registers per thread. Blackwell keeps this larger 128 × 256 example in 256 TMEM columns until readout.',
  steps:['Hopper','Blackwell','Readout'], printStep:1, controls:[], height:226,
  render([],{text,block,grid,arrow,C},s){
    let svg=text(118,24,s?'128 × 256 FP32':'64 × 256 FP32',20,C.ink)
      +grid(24,52,8,4,24,29,(r,c,x,y)=>block(x,y,21,26,'',s||r<2?C.blue:C.faint))
      +arrow(231,108,283,108,C.blue,3)
      +text(448,24,s?'TMEM · 512 columns':'Warpgroup · 128 threads',20)
      +grid(294,52,8,4,39,29,(r,c,x,y)=>block(x,y,36,26,!s?'R':s===2&&c===0?'↓':'',!s?C.lilac:c<4?s===2&&!c?C.sand:C.mint:C.faint,C.purple));
    svg+=block(24,181,580,37,['16,384 values ÷ 128 threads = 128 registers each','32,768 values × 4 B = 128 KiB in TMEM','Epilogue reads a slice into registers'][s],s===2?C.sand:s?C.mint:C.lilac);
    return {svg,note:['All four warps hold their share of the accumulator throughout the MMA loop.','Half of the columns hold the accumulator. No thread registers are pinned for these sums.','Only the values being processed need to move into epilogue registers. Each rectangle represents a group of values.'][s]};
  }
});

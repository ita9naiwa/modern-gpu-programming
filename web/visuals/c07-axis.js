GPUFigures.add({
  id:'c07-axis',
  title:'Which axis should adjacent lanes follow?',
  printCaption:'At fixed k in row-major GEMM, advancing the output column lets adjacent lanes read consecutive B values and share one A value.',
  controls:[{label:'Advance',options:['Row','Column'],initial:1}],height:242,
  render([k],{grid,rect,text,block,C}){
    let svg='';
    ['A[row, k]','B[k, col]','C[row, col]'].forEach((label,i)=>{
      const x0=38+212*i;
      svg+=text(x0+70,24,label,18)+grid(x0,48,8,8,18,17,(r,c,x,y)=>{
        const hit=i===0?c===3&&(!k||r===2):i===1?r===3&&(k||c===2):k?r===2:c===2;
        return rect(x,y,16,15,hit?(i===2?C.teal:C.blue):C.faint,'none',2);
      });
    });
    svg+=block(19,197,602,37,k?'A shared  ·  B contiguous  ·  C contiguous':'A strided  ·  B shared  ·  C strided',C.sky,C.blue);
    return {svg,note:'Eight lanes are shown at k = 3. Each lane owns one output. '+(k?'Neighbors vary the column, the unit-stride dimension.':'Neighbors vary the row, stepping by a full leading dimension.')};
  }
});
